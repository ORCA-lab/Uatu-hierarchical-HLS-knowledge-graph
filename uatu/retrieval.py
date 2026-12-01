from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import hashlib
import json
import math
import re
import shlex
import numpy as np
import joblib
from sklearn.feature_extraction.text import CountVectorizer


_HISTORICAL_ROLE_BY_FAMILY = {
    "pipeline": "schedule",
    "unroll": "parallelism",
    "array_partition": "banking",
    "array_reshape": "banking",
    "bind_storage": "banking",
    "resource": "banking",
    "interface": "interface",
    "loop_flatten": "structure",
    "dataflow": "task_parallelism",
    "inline": "structure",
    "stream": "streaming",
}


def parse_historical_mechanism_evidence(
    directives: List[str],
    resolved_source_lines: Optional[Dict[str, int]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Normalize historical directives while preserving their source identity.

    The returned records are evidence, not target fills.  In particular, the
    historical target and parameter values are retained so a later binder can
    decide whether that exact mechanism is structurally expressible on the
    current target instead of guessing from pragma family alone.

    ``resolved_source_lines`` maps a raw source-pragma directive to its insertion
    line in the clean baseline source, as aligned by the evidence graph from the
    real source diff.  Without it the line is estimated by subtracting the role
    pragmas listed before it, which is wrong whenever that list is incomplete
    (a continuation chunk) or the two sources differ by other pragma or blank
    lines.
    """
    resolved_source_lines = resolved_source_lines or {}
    actions: List[Dict[str, Any]] = []
    constraints: List[Dict[str, Any]] = []
    source_pragma_lines: Dict[str, List[int]] = {}
    for directive in directives:
        raw = str(directive or "")
        prefix = re.match(
            r"^(.+?):(\d+):\s*#\s*pragma\s+HLS\s+([A-Za-z_][A-Za-z0-9_]*)\b",
            raw,
            re.IGNORECASE,
        )
        if prefix and prefix.group(3).lower() in _HISTORICAL_ROLE_BY_FAMILY:
            source_pragma_lines.setdefault(prefix.group(1).strip(), []).append(int(prefix.group(2)))

    def directive_identity(text: str, family: str) -> Dict[str, Any]:
        identity: Dict[str, Any] = {}
        source_prefix = re.match(
            r"^(.+?):(\d+):\s*(#\s*pragma\s+HLS\b.*)$",
            text,
            re.IGNORECASE,
        )
        if source_prefix:
            source_file = source_prefix.group(1).strip()
            source_line = int(source_prefix.group(2))
            prior_pragmas = sum(
                line < source_line for line in source_pragma_lines.get(source_file, [])
            )
            identity.update({
                "directive_origin": "source_pragma",
                "source_file": source_file,
                "source_line": source_line,
                # The clean baseline has the historical pragma lines removed.
                "normalized_source_line": source_line - prior_pragmas,
            })
            if text in resolved_source_lines:
                identity["normalized_source_line"] = int(resolved_source_lines[text])
                identity["line_resolution"] = "graph_source_alignment"
            variable = re.search(
                r"\bvariable\s*=\s*([A-Za-z_][A-Za-z0-9_]*)\b",
                text,
                re.IGNORECASE,
            )
            if variable:
                identity.update({
                    "target_kind": "array",
                    "target_token": variable.group(1),
                })
            elif family == "interface" and (
                port := re.search(
                    r"\bport\s*=\s*([A-Za-z_][A-Za-z0-9_]*)\b",
                    text,
                    re.IGNORECASE,
                )
            ):
                identity.update({
                    "target_kind": "interface",
                    "target_token": port.group(1),
                })
            elif family in {"pipeline", "unroll", "loop_flatten"}:
                identity["target_kind"] = "loop"
            elif family in {"dataflow", "inline"}:
                identity["target_kind"] = "function"
            return identity

        try:
            tokens = shlex.split(text)
        except ValueError:
            tokens = text.split()
        if not tokens:
            return identity
        target = str(tokens[-1]).strip()
        if not target or target.startswith("-"):
            return identity
        identity["directive_origin"] = "tcl_directive"
        identity["target_token"] = target
        if family in {"pipeline", "unroll", "loop_flatten"}:
            identity["target_kind"] = "loop"
            if "/" in target:
                identity["scope_token"] = target.rsplit("/", 1)[0]
        elif family in {"array_partition", "array_reshape", "resource", "bind_storage", "stream"}:
            identity["target_kind"] = "array"
            positional = [
                token for token in tokens[1:]
                if token and not token.startswith("-") and token != target
            ]
            if positional:
                identity["scope_token"] = positional[-1]
        elif family in {"dataflow", "inline"}:
            identity["target_kind"] = "function"
            identity["scope_token"] = target
        elif family == "interface":
            identity["target_kind"] = "interface"
        return identity

    for index, directive in enumerate(directives):
        text = str(directive or "").strip()
        tcl = re.search(
            r"\bset_directive_([A-Za-z_][A-Za-z0-9_]*)\b",
            text,
            re.IGNORECASE,
        )
        source = re.search(
            r"#\s*pragma\s+HLS\s+([A-Za-z_][A-Za-z0-9_]*)\b",
            text,
            re.IGNORECASE,
        )
        family = str((tcl or source).group(1)).lower() if (tcl or source) else ""
        if family not in _HISTORICAL_ROLE_BY_FAMILY:
            continue
        disabled = bool(re.search(r"\bOFF\b", text, re.IGNORECASE))
        identity = directive_identity(text, family)
        if disabled:
            constraints.append({
                "constraint_id": f"HC{index:02d}",
                "family": family,
                "role": _HISTORICAL_ROLE_BY_FAMILY[family],
                "constraint": "explicit_disable",
                **identity,
            })
            continue
        parameters: Dict[str, Any] = {}
        for name, pattern in (
            ("ii", r"(?:^|\s)-?II(?:\s+|\s*=\s*)(\d+)\b"),
            ("factor", r"(?:^|\s)-?factor(?:\s+|\s*=\s*)(\d+)\b"),
            ("dim", r"(?:^|\s)-?dim(?:\s+|\s*=\s*)(\d+)\b"),
        ):
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                parameters[name] = int(match.group(1))
        type_match = re.search(
            r"(?:^|\s)-?type(?:\s+|\s*=\s*)([A-Za-z_][A-Za-z0-9_]*)\b",
            text,
            re.IGNORECASE,
        )
        if type_match:
            parameters["type"] = type_match.group(1).lower()
        action = {
            "action_id": f"HA{index:02d}",
            "family": family,
            "role": _HISTORICAL_ROLE_BY_FAMILY[family],
            "parameters": parameters,
            "observed_parameters": dict(parameters),
            **identity,
        }
        if int(parameters.get("factor") or 0) == 1 and family in {
            "unroll",
            "array_partition",
            "array_reshape",
        }:
            action["evidence_state"] = "neutral_configuration"
        actions.append(action)
    return actions, constraints

def load_index(index_dir: str):
    """Load exactly the retrieval representations declared by frozen metadata.

    A sparse-only or dense-only S2 index is a different experimental object,
    not a partially missing legacy dual index.  In particular, do not rebuild a
    sparse artifact at load time: doing so would silently change the frozen
    representation under evaluation.
    """
    p = Path(index_dir)
    chunks = []
    with (p / "chunks.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(json.loads(line))
    meta = json.loads((p / "meta.json").read_text(encoding="utf-8"))
    representation = dict(meta.get("index_representation") or {})
    # Old indexes predate representation declarations and are dual by design.
    has_dense = bool(meta.get("has_dense", representation.get("name") != "sparse_only"))
    has_sparse = bool(meta.get("has_sparse", representation.get("name") != "dense_only"))

    E = None
    if has_dense:
        dense_name = str(representation.get("dense_artifact") or "embeddings.npy")
        dense_path = p / dense_name
        if not dense_path.is_file():
            raise ValueError(f"frozen dense index artifact is missing: {dense_path}")
        E = normalize_matrix(np.load(dense_path))

    sparse_bundle = None
    if has_sparse:
        sparse_name = str(representation.get("sparse_artifact") or "bm25.joblib")
        sparse_path = p / sparse_name
        try:
            sparse_bundle = joblib.load(sparse_path)
            meta["sparse_backend"] = "bm25" if sparse_name == "bm25.joblib" else "tfidf_legacy"
        except Exception as sparse_error:
            # Compatibility only for legacy frozen TF-IDF artifacts.  New
            # representation-isolated indexes must materialize their declared
            # sparse artifact and are never rebuilt during an evaluation.
            legacy_path = p / "tfidf.joblib"
            if sparse_name != "bm25.joblib" or not legacy_path.is_file():
                raise ValueError(f"frozen sparse index artifact is unreadable: {sparse_path}") from sparse_error
            sparse_bundle = joblib.load(legacy_path)
            sparse_bundle["backend"] = "tfidf_legacy"
            meta["sparse_backend"] = "tfidf_legacy"
            meta["bm25_load_error"] = str(sparse_error)[:300]
    meta["has_dense"] = has_dense
    meta["has_sparse"] = has_sparse
    return chunks, E, sparse_bundle, meta


def load_parent_documents(index_dir: str) -> Dict[str, Dict[str, Any]]:
    """Load immutable parent DSE-point documents packaged with a frozen index.

    Ranking always occurs over chunks.  Generation must instead see one
    deduplicated parent with its compact factual summary plus the chunks that
    caused retrieval.  Keeping the parents beside the index makes that
    hydration reproducible and prevents a runtime corpus lookup from drifting.
    """
    path = Path(index_dir) / "parents.jsonl"
    if not path.is_file():
        return {}
    parents: Dict[str, Dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        doc = json.loads(line)
        parent_id = str(doc.get("parent_dsepoint_id") or doc.get("doc_id") or "")
        if not parent_id or parent_id in parents:
            raise ValueError(f"invalid or duplicate frozen parent document: {parent_id!r}")
        if str(doc.get("canonical_document_sha256") or "") == "":
            raise ValueError(f"{parent_id}: missing canonical document hash")
        parents[parent_id] = doc
    return parents


def aggregate_direct_chunks_to_parents(
    chunks: List[dict],
    ranked_chunk_indices: List[int],
    *,
    max_parents: int,
    chunks_per_parent: int = 2,
) -> List[Dict[str, Any]]:
    """Deduplicate ranked chunks without replacing them with parent text.

    Parent IDs are immutable corpus provenance.  Grouping prevents a DSE point
    with many chunks from monopolizing the context, while every retained text
    unit remains an originally ranked chunk from the selected view.
    """
    if max_parents <= 0 or chunks_per_parent <= 0:
        return []
    grouped: Dict[str, Dict[str, Any]] = {}
    for rank, index in enumerate(ranked_chunk_indices, start=1):
        if index < 0 or index >= len(chunks):
            continue
        chunk = chunks[index]
        parent_id = str(chunk.get("parent_dsepoint_id") or chunk.get("doc_id") or "")
        if not parent_id:
            continue
        group = grouped.setdefault(
            parent_id,
            {
                "parent_dsepoint_id": parent_id,
                "best_chunk_rank": rank,
                "best_chunk_index": index,
                "chunk_indices": [],
            },
        )
        if len(group["chunk_indices"]) < chunks_per_parent:
            group["chunk_indices"].append(index)
    parents = sorted(
        grouped.values(),
        key=lambda row: (
            int(row["best_chunk_rank"]),
            str(row["parent_dsepoint_id"]),
        ),
    )
    return parents[:max_parents]


def _directives_visible_in_chunk_text(text: str) -> List[str]:
    directives: List[str] = []
    for raw_line in str(text or "").splitlines():
        line = raw_line.strip()
        if line.startswith("-"):
            line = line[1:].strip()
        if re.search(r"\bset_directive_[A-Za-z_][A-Za-z0-9_]*\b", line) or re.search(
            r"#\s*pragma\s+HLS\s+[A-Za-z_][A-Za-z0-9_]*\b",
            line,
            re.IGNORECASE,
        ):
            if line not in directives:
                directives.append(line)
    return directives


def pack_direct_topk_chunk_evidence(
    chunks: List[dict],
    ranked_chunk_indices: List[int],
    *,
    max_chars: int,
    max_chunks: int,
    target_kernel_id: str = "",
    directive_alignment: Optional[Dict[str, Dict[str, int]]] = None,
    parent_qor: Optional[Dict[str, Dict[str, Any]]] = None,
    structural_alignment: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Render the ranked chunks directly, without parent-level processing.

    Direct top-k rendering: one ranked chunk becomes one evidence
    card. Parent identifiers are retained only as provenance. No parent
    deduplication, aggregation, hydration, or local-chunk supplementation is
    performed. Historical directives and QoR are extracted only from chunk text;
    canonical-parent validation belongs to the offline corpus audit.

    The two optional arguments are supplied only by the evidence-graph arm and
    leave the flat arms untouched.  ``directive_alignment`` (parent -> raw
    directive -> baseline insertion line) attaches the graph's source alignment
    to the directives visible in each chunk.  ``parent_qor`` lets a chunk that
    carries directives but no QoR block (the continuation of a long directive
    list) report the paired QoR of the design point it belongs to.
    ``structural_alignment`` (parent -> rows) says, for a configuration of
    another kernel, which target loop each treated historical loop resembles.
    """
    if max_chunks <= 0:
        return "", []

    parts: List[str] = []
    records: List[Dict[str, Any]] = []
    total = 0
    for rank, index in enumerate(ranked_chunk_indices[:max_chunks], start=1):
        if not 0 <= int(index) < len(chunks):
            raise ValueError(f"ranked chunk index is out of range: {index}")
        chunk = chunks[int(index)]
        visible_text = str(chunk.get("text") or "")
        parent_id = str(
            chunk.get("parent_dsepoint_id")
            or chunk.get("doc_id")
            or chunk.get("chunk_id")
            or ""
        )
        source_kernel_id = chunk_kernel_id(chunk)
        fields = chunk_fields(visible_text)
        historical_directives = _directives_visible_in_chunk_text(visible_text)
        aligned_lines = {
            directive: int(line)
            for directive, line in (({}).get(parent_id) or {}).items()
            if directive in historical_directives
        }
        historical_actions, historical_constraints = parse_historical_mechanism_evidence(
            historical_directives,
            aligned_lines,
        )
        paired_qor = {
            "baseline_latency_max": _parse_num(fields.get("BASELINE_LATENCY_MAX")),
            "dse_latency_max": _parse_num(
                fields.get("DSE_LATENCY_MAX") or fields.get("DESIGN_LATENCY_MAX")
            ),
            "speedup_vs_baseline": _parse_num(fields.get("SPEEDUP_VS_BASELINE")),
        }
        visible_qor = {
            key: value for key, value in paired_qor.items() if value is not None
        }
        qor_from_parent = False
        if not visible_qor and parent_id in ({}):
            graph_qor = parent_qor[parent_id]
            visible_qor = {
                key: graph_qor[key]
                for key in ("baseline_latency_max", "dse_latency_max", "speedup_vs_baseline")
                if graph_qor.get(key) is not None
            }
            qor_from_parent = bool(visible_qor)
        visible_speedup = visible_qor.get("speedup_vs_baseline")
        if visible_speedup is None:
            baseline = visible_qor.get("baseline_latency_max")
            design = visible_qor.get("dse_latency_max")
            if baseline is not None and design is not None and design > 0:
                visible_speedup = float(baseline) / float(design)
        visible_comparable = bool(
            visible_qor.get("baseline_latency_max") is not None
            and visible_qor.get("dse_latency_max") is not None
            and visible_speedup is not None
        )
        positive_visible_qor = bool(
            visible_comparable and float(visible_speedup) > 1.0
        )
        card = {
            "evidence_id": str(chunk.get("chunk_id") or f"chunk-{rank}"),
            "evidence_role": (
                "same_task_environment_matched_positive"
                if source_kernel_id == target_kernel_id and positive_visible_qor
                else "direct_retrieved_chunk_evidence"
            ),
            "source_rank": rank,
            "chunk_id": chunk.get("chunk_id"),
            "source": "direct_topk_chunks_v1",
            "doc_kind": fields.get("DOC_KIND"),
            "historical_parent_dsepoint_id": parent_id,
            "historical_kernel_id": source_kernel_id,
            "historical_directive_origin": fields.get("PRAGMA_LIST_ORIGIN"),
            "historical_directives": historical_directives,
            "historical_constraints": historical_constraints,
            "paired_qor": visible_qor,
            "speedup_vs_baseline": visible_speedup,
            "source_qor": {
                "polarity": "positive" if positive_visible_qor else "unknown",
                "speedup": visible_speedup,
                "comparable_within_source": visible_comparable,
                "pair_status": (
                    "graph_parent_dsepoint" if qor_from_parent
                    else "visible_complete" if visible_comparable
                    else "incomplete_chunk"
                ),
            },
            "qor_reliability": {
                "status": "visible_matched_positive" if positive_visible_qor else "insufficient_visible_qor",
                "eligible_positive_prior": positive_visible_qor,
                "derived_only_from_visible_chunk": not qor_from_parent,
            },
            "mechanism": {
                "families": sorted(
                    {str(action.get("family") or "") for action in historical_actions}
                ),
                "derived_only_from_visible_chunk": True,
            },
            "target_applicability": {
                "same_kernel": bool(
                    target_kernel_id and source_kernel_id == target_kernel_id
                ),
                "evidence_use": "historical_chunk_evidence_only",
            },
            "retrieval_supported_local_evidence": [
                {
                    "chunk_id": chunk.get("chunk_id"),
                    "section": chunk.get("section"),
                    "chunk_type": chunk.get("chunk_type"),
                    "text": visible_text,
                    **({"continuity": chunk["continuity"]} if chunk.get("continuity") else {}),
                }
            ],
            **(
                {"historical_directive_baseline_lines": aligned_lines} if aligned_lines else {}
            ),
            **(
                {"structural_alignment": structural_alignment[parent_id]}
                if (structural_alignment or {}).get(parent_id)
                else {}
            ),
            "support_provenance": {
                "context_mode": "direct_topk_chunks_v1",
                "parent_dsepoint_id": parent_id,
                "canonical_document_sha256": chunk.get(
                    "canonical_document_sha256"
                ),
                "selected_chunk_ids": [chunk.get("chunk_id")],
                "parent_used_for_selection": False,
            },
        }
        rendered = (
            f"[DSE CHUNK EVIDENCE {rank} | chunk={chunk.get('chunk_id')} | "
            f"parent_provenance={parent_id}]\n"
            "This is one directly retrieved historical chunk. Use it as evidence and "
            "choose final target pragmas independently from the current legal action graph.\n"
            f"HLS_EVIDENCE_CARD: {json.dumps(card, ensure_ascii=False, sort_keys=True)}"
        )
        projected_total = total + len(rendered) + (2 if parts else 0)
        if projected_total > max_chars:
            raise ValueError(
                "direct_topk_chunks_v1 context budget cannot hold the frozen top-k; "
                f"rank={rank} chunk_id={chunk.get('chunk_id')} "
                f"projected_chars={projected_total} max_chars={max_chars}"
            )
        parts.append(rendered)
        total = projected_total
        records.append(
            {
                "rank": rank,
                "chunk_id": chunk.get("chunk_id"),
                "chunk_index": int(index),
                "parent_dsepoint_id": parent_id,
                "parent_used_for_selection": False,
                "selected_chunk_text_sha256": hashlib.sha256(
                    visible_text.encode("utf-8")
                ).hexdigest(),
                "chunk_token_count_approx": chunk.get("token_count_approx"),
                "chunk_char_count": len(visible_text),
                "included_chars": len(rendered),
                "context_mode": "direct_topk_chunks_v1",
            }
        )

    context = "\n\n".join(parts)
    if len(records) != min(max_chunks, len(ranked_chunk_indices)):
        raise ValueError("direct_topk_chunks_v1 did not preserve the frozen ranked top-k")
    if records:
        records[0]["context_budget"] = {
            "max_chars": max_chars,
            "included_text_chars": len(context),
            "requested_chunk_count": max_chunks,
            "packed_chunk_count": len(records),
            "parent_deduplication": False,
            "parent_aggregation": False,
            "parent_hydration": False,
            "context_mode": "direct_topk_chunks_v1",
        }
    return context, records

def normalize_matrix(E: np.ndarray) -> np.ndarray:
    E = np.asarray(E, dtype=np.float32)
    norms = np.linalg.norm(E, axis=1, keepdims=True)
    return E / np.maximum(norms, 1e-12)

def normalize_vector(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float32)
    n = float(np.linalg.norm(q))
    if n <= 1e-12:
        return q
    return q / n

def topk_dot_scores(E: np.ndarray, q: np.ndarray, k: int) -> Tuple[List[int], np.ndarray]:
    scores = E @ q
    if k >= scores.shape[0]:
        idx = np.argsort(-scores)
    else:
        idx = np.argpartition(-scores, k)[:k]
        idx = idx[np.argsort(-scores[idx])]
    return idx.tolist(), scores

def topk_sparse_scores(tfidf_bundle, qtext: str, k: int) -> Tuple[List[int], np.ndarray]:
    if str(tfidf_bundle.get("backend") or "") == "bm25":
        scores = bm25_scores(tfidf_bundle, qtext)
    else:
        vec = tfidf_bundle["vectorizer"]
        tfidf = tfidf_bundle["tfidf"]
        q_tfidf = vec.transform([qtext])
        scores = (tfidf @ q_tfidf.T).toarray().reshape(-1)
    if k >= scores.shape[0]:
        idx = np.argsort(-scores)
    else:
        idx = np.argpartition(-scores, k)[:k]
        idx = idx[np.argsort(-scores[idx])]
    return idx.tolist(), scores


_SPARSE_TOKEN_PATTERN = r"(?u)[A-Za-z_][A-Za-z0-9_]*|\d+\.\d+|\d+"


def build_bm25_index(texts: List[str], *, k1: float = 1.2, b: float = 0.75) -> Dict[str, Any]:
    """Build a standard Okapi BM25 inverted index for frozen chunk texts."""
    vectorizer = CountVectorizer(token_pattern=_SPARSE_TOKEN_PATTERN, lowercase=True)
    term_frequency = vectorizer.fit_transform(texts).tocsc().astype(np.float32)
    document_lengths = np.asarray(term_frequency.sum(axis=1)).reshape(-1).astype(np.float32)
    document_frequency = np.diff(term_frequency.indptr).astype(np.float32)
    n_docs = int(term_frequency.shape[0])
    idf = np.log1p((n_docs - document_frequency + 0.5) / (document_frequency + 0.5)).astype(np.float32)
    return {
        "backend": "bm25",
        "vectorizer": vectorizer,
        "term_frequency_csc": term_frequency,
        "document_lengths": document_lengths,
        "average_document_length": float(document_lengths.mean()) if n_docs else 0.0,
        "idf": idf,
        "k1": float(k1),
        "b": float(b),
        "n_docs": n_docs,
    }


def bm25_scores(bundle: Dict[str, Any], query: str) -> np.ndarray:
    """Score one query against the frozen Okapi BM25 index."""
    vectorizer = bundle["vectorizer"]
    query_vector = vectorizer.transform([query])
    term_frequency = bundle["term_frequency_csc"]
    document_lengths = np.asarray(bundle["document_lengths"], dtype=np.float32)
    average_length = max(float(bundle["average_document_length"]), 1e-12)
    k1 = float(bundle["k1"])
    b = float(bundle["b"])
    idf = np.asarray(bundle["idf"], dtype=np.float32)
    scores = np.zeros(term_frequency.shape[0], dtype=np.float32)
    for term_index in query_vector.indices:
        column = term_frequency.getcol(int(term_index))
        if column.nnz == 0:
            continue
        rows = column.indices
        counts = column.data.astype(np.float32, copy=False)
        denominator = counts + k1 * (1.0 - b + b * document_lengths[rows] / average_length)
        scores[rows] += idf[int(term_index)] * counts * (k1 + 1.0) / denominator
    return scores

def topk_hybrid_scores(E: np.ndarray, qv: np.ndarray, tfidf_bundle, qtext: str, k: int, alpha: float) -> Tuple[List[int], Dict[str, np.ndarray]]:
    scores_vec = E @ qv
    scores_kw = bm25_scores(tfidf_bundle, qtext) if str(tfidf_bundle.get("backend") or "") == "bm25" else (
        tfidf_bundle["tfidf"] @ tfidf_bundle["vectorizer"].transform([qtext]).T
    ).toarray().reshape(-1)

    def norm(x):
        mn, mx = float(x.min()), float(x.max())
        return (x - mn) / (mx - mn + 1e-9)

    dense_norm = norm(scores_vec)
    sparse_norm = norm(scores_kw)
    mixed = alpha * dense_norm + (1 - alpha) * sparse_norm
    if k >= mixed.shape[0]:
        idx = np.argsort(-mixed)
    else:
        idx = np.argpartition(-mixed, k)[:k]
        idx = idx[np.argsort(-mixed[idx])]
    return idx.tolist(), {
        "dense": scores_vec,
        "sparse": scores_kw,
        "dense_norm": dense_norm,
        "sparse_norm": sparse_norm,
        "hybrid": mixed,
    }

def rrf_fuse_scores(rank_lists: List[List[int]], k: int, rrf_k: int=60) -> List[Tuple[int, float]]:
    score: Dict[int, float] = {}
    for ranks in rank_lists:
        for r, idx in enumerate(ranks):
            score[idx] = score.get(idx, 0.0) + 1.0 / (rrf_k + r + 1)
    items = sorted(score.items(), key=lambda x: x[1], reverse=True)
    return items[:k]

_FIELD_RE = re.compile(r"^([A-Z][A-Z0-9_]+):\s*(.*)$", re.M)
_NUM_RE = re.compile(r"^-?\d+(?:\.\d+)?$")

def _parse_num(text: Any) -> float | None:
    s = str(text or "").strip()
    if not s or s.upper() == "NA" or not _NUM_RE.match(s):
        return None
    try:
        return float(s)
    except Exception:
        return None

def chunk_fields(text: str) -> Dict[str, str]:
    return {m.group(1): m.group(2).strip() for m in _FIELD_RE.finditer(text or "")}

def quality_score(chunk: dict) -> float:
    """Domain prior for HLS design-point evidence quality.

    This is intentionally weak: retrieval still dominates, but successful,
    metric-rich DSE points and baseline-matched improvements get a small boost.
    """
    fields = chunk_fields(chunk.get("text", ""))
    hls = chunk.get("hls_metadata") or chunk.get("metadata", {}).get("hls_metadata") or {}
    outcome = hls.get("outcome") or {}
    source = fields.get("SOURCE", "")
    kind = str(hls.get("doc_kind") or fields.get("DOC_KIND", ""))
    qor_pair = hls.get("qor_pair") or chunk.get("qor_pair") or {}
    score = 0.0
    if (
        (source in {"dsepoint", "generate", "canonical_clean_paired_dsepoint"} or kind == "dsepoint")
        and kind in {"dsepoint", "design_point"}
    ):
        score += 0.20
    if "HAS_CSYNTH" in fields.get("HLS_TAGS", "") or "CSYNTH_RAW" in chunk.get("text", ""):
        score += 0.10
    dlat = _parse_num(fields.get("DELTA_LATENCY_MAX"))
    dii = _parse_num(fields.get("DELTA_II_MAX"))
    if dlat is not None:
        score += max(-0.20, min(0.25, -dlat / 100000.0))
    if dii is not None:
        score += max(-0.20, min(0.20, -dii / 100000.0))
    directive_types = fields.get("DIRECTIVE_TYPES", "")
    if directive_types:
        n_types = len([x for x in re.split(r"\s*,\s*", directive_types) if x])
        score += min(0.10, 0.02 * n_types)
    if outcome.get("latency_improved"):
        score += 0.18
    if outcome.get("ii_improved"):
        score += 0.08
    if outcome.get("latency_worsened"):
        score -= 0.12
    metrics = hls.get("metrics") or {}
    if metrics.get("design_latency_max") is not None or fields.get("DESIGN_LATENCY_MAX"):
        score += 0.05
    # Canonical paired DSE points intentionally store speedup rather than a
    # legacy DELTA_* field.  This affects only the explicit QoR-rerank
    # ablation; sparse/dense/RRF retrieval remains evidence-neutral.
    speedup = outcome.get("speedup_vs_baseline")
    if not isinstance(speedup, (int, float)):
        base = _parse_num(fields.get("BASELINE_LATENCY_MAX"))
        design = _parse_num(fields.get("DESIGN_LATENCY_MAX"))
        speedup = (base / design) if base and design and design > 0 else None
    if str(qor_pair.get("status") or "").lower() == "matched" and isinstance(speedup, (int, float)):
        if speedup > 1.0:
            score += min(0.25, 0.12 * math.log(float(speedup)))
        else:
            score -= 0.12
    return float(max(-0.25, min(0.65, score)))

def chunk_kernel_id(chunk: Dict[str, Any]) -> str:
    hls = chunk.get("hls_metadata") or chunk.get("metadata", {}).get("hls_metadata") or {}
    fields = chunk_fields(str(chunk.get("text") or ""))
    return str(
        hls.get("kernel_id")
        or chunk.get("kernel_id")
        or chunk.get("metadata", {}).get("kernel_id")
        or fields.get("KERNEL_ID")
        or ""
    ).strip()


def filter_corpus_indices(
    chunks: List[dict],
    idxs: List[int],
    *,
    target_kernel_id: str,
    corpus_split: str,
    excluded_kernel_ids: Optional[Set[str]] = None,
) -> Tuple[List[int], List[int]]:
    """Apply the frozen query-time corpus split without changing rank order."""
    if corpus_split == "all" or not target_kernel_id:
        return list(idxs), []
    if corpus_split not in {"leave_one_kernel_out", "pre_registered_eval_exclusion", "all_minus_variants"}:
        raise ValueError(f"unsupported retrieval corpus split: {corpus_split}")
    excluded_ids = {str(x) for x in (excluded_kernel_ids or set()) if str(x)}
    if corpus_split != "all_minus_variants":
        # all_minus_variants (kg_variant.py) keeps the target and drops only its same-origin variants.
        excluded_ids.add(str(target_kernel_id))
    kept: List[int] = []
    excluded: List[int] = []
    for idx in idxs:
        if chunk_kernel_id(chunks[idx]) in excluded_ids:
            excluded.append(idx)
        else:
            kept.append(idx)
    return kept, excluded


_BOTTLENECK_ROLES: Dict[str, Tuple[str, ...]] = {
    "memory_port": ("banking",),
    "interface_port": ("interface", "resource_or_structure"),
    "baseline_loop_ii_over_1": ("banking", "resource_or_structure"),
    "pipeline_ii_gap": ("banking", "resource_or_structure"),
    "schedule_ii_constraint": ("banking", "resource_or_structure", "schedule"),
    "carried_dependence": ("resource_or_structure",),
    "high_latency_unpipelined_loop": ("schedule", "parallelism", "banking"),
    "reported_material_loop": ("parallelism", "banking", "schedule"),
    "high_latency_function_instance": ("schedule", "task_parallelism", "resource_or_structure"),
    "pipeline_implied_complete_unroll_risk": ("schedule", "resource_or_structure"),
}

_ROLE_FAMILIES: Dict[str, Tuple[str, ...]] = {
    "schedule": ("pipeline", "loop_flatten"),
    "parallelism": ("unroll",),
    "banking": ("array_partition", "array_reshape", "bind_storage", "resource"),
    "task_parallelism": ("dataflow", "inline"),
    "interface": ("interface",),
    "resource_or_structure": ("dependence", "allocation", "bind_op"),
}

_EXPLICIT_CAUSAL_TYPES = {
    "memory_port",
    "interface_port",
    "baseline_loop_ii_over_1",
    "pipeline_ii_gap",
    "schedule_ii_constraint",
    "carried_dependence",
}

_REQUIRED_TRANSFER_ROLE: Dict[str, str] = {
    "memory_port": "banking",
    "interface_port": "interface",
}


_LEGAL_SLOT_FAMILIES = {
    family
    for families in _ROLE_FAMILIES.values()
    for family in families
} | {"dataflow", "inline"}


def _slot_action_families(slot: Dict[str, Any]) -> Set[str]:
    families: Set[str] = set()
    kind = str(slot.get("kind") or "").strip().lower().replace("-", "_")
    if kind in _LEGAL_SLOT_FAMILIES:
        families.add(kind)
    joined = "\n".join(str(item) for item in (slot.get("candidates") or []))
    upper = joined.upper()
    for family, token in (
        ("pipeline", "PIPELINE"),
        ("unroll", "UNROLL"),
        ("array_partition", "ARRAY_PARTITION"),
        ("array_reshape", "ARRAY_RESHAPE"),
        ("bind_storage", "BIND_STORAGE"),
        ("resource", "RESOURCE"),
        ("dataflow", "DATAFLOW"),
        ("inline", "INLINE"),
        ("loop_flatten", "LOOP_FLATTEN"),
        ("dependence", "DEPENDENCE"),
        ("allocation", "ALLOCATION"),
        ("bind_op", "BIND_OP"),
        ("interface", "INTERFACE"),
    ):
        if token in upper:
            families.add(family)
    return families


def _slot_parameter_envelopes(slots: List[Dict[str, Any]]) -> Dict[str, List[int]]:
    envelopes: Dict[str, Set[int]] = {}
    for slot in slots:
        families = _slot_action_families(slot)
        for candidate in (slot.get("candidates") or []):
            text = str(candidate)
            for name in ("factor", "dim", "ii"):
                match = re.search(rf"(?:-|\b){name}\s*[= ]\s*(\d+)", text, re.I)
                if match:
                    for family in families:
                        envelopes.setdefault(f"{family}.{name}", set()).add(int(match.group(1)))
    return {
        key: sorted(values)[:8]
        for key, values in sorted(envelopes.items())
        if values
    }


def _diagnostic_priority(item: Dict[str, Any]) -> Tuple[int, float, int, int]:
    criticality = item.get("top_latency_criticality") or {}
    status = str(criticality.get("status") or "UNKNOWN").upper()
    status_rank = 3 if status.startswith("MATERIAL") else (2 if item.get("type") in _EXPLICIT_CAUSAL_TYPES else 1)
    try:
        impact = float(
            criticality.get("impact_lower_bound_ratio")
            or criticality.get("impact_upper_bound_ratio")
            or 0.0
        )
    except (TypeError, ValueError):
        impact = 0.0
    ii = max([
        int(value)
        for value in (
            item.get("achieved_ii"),
            item.get("final_ii"),
            item.get("constraint_ii"),
            item.get("ii"),
        )
        if isinstance(value, int)
    ] or [0])
    try:
        latency = int(item.get("latency_max") or 0)
    except (TypeError, ValueError):
        latency = 0
    return status_rank, impact, ii, latency


def build_target_retrieval_profile(
    baseline_diagnostics: Optional[Dict[str, Any]],
    *,
    loop_candidate_count: int = 0,
    array_candidate_count: int = 0,
    legal_slots: Optional[List[Dict[str, Any]]] = None,
    target_kernel_id: str = "",
    target_environment: Optional[Dict[str, Any]] = None,
    target_source_fingerprint: str = "",
    target_hls_pragma_fingerprint: str = "",
    target_hls_pragma_count: int = 0,
) -> Dict[str, Any]:
    """Build a name-free target mechanism signature for retrieval and reranking."""

    diagnostics = baseline_diagnostics or {}
    rows: List[Dict[str, Any]] = []
    seen = set()
    for item in list(diagnostics.get("bottlenecks") or []) + list(diagnostics.get("causal_bottlenecks") or []):
        if not isinstance(item, dict):
            continue
        scope = item.get("scope") or {}
        identity = (
            str(item.get("type") or ""),
            str(scope.get("loop_uid") or item.get("loop") or ""),
            str(item.get("array") or item.get("variable") or ""),
        )
        if identity in seen:
            continue
        seen.add(identity)
        rows.append(item)
    rows.sort(key=_diagnostic_priority, reverse=True)

    role_order: List[str] = []
    required_roles: List[str] = []
    bottleneck_types: List[str] = []
    signatures: List[Dict[str, Any]] = []
    diagnostic_loop_keys: Set[str] = set()
    diagnostic_array_keys: Set[str] = set()
    for item in rows:
        bottleneck_type = str(item.get("type") or "unknown")
        roles = list(_BOTTLENECK_ROLES.get(bottleneck_type, ()))
        if not roles:
            continue
        if bottleneck_type not in bottleneck_types:
            bottleneck_types.append(bottleneck_type)
        for role in roles:
            if role not in role_order:
                role_order.append(role)
        criticality = item.get("top_latency_criticality") or {}
        criticality_status = str(criticality.get("status") or "UNKNOWN").upper()
        required_role = (
            _REQUIRED_TRANSFER_ROLE.get(bottleneck_type)
            if criticality_status.startswith("MATERIAL")
            else None
        )
        if required_role and required_role not in required_roles:
            required_roles.append(required_role)
        scope = item.get("scope") or {}
        loop_key = str(scope.get("loop_uid") or item.get("loop") or "").strip()
        array_key = str(item.get("array") or item.get("variable") or "").strip()
        if loop_key:
            diagnostic_loop_keys.add(loop_key)
        if array_key:
            diagnostic_array_keys.add(array_key)
        ii_values = [
            value
            for value in (
                item.get("achieved_ii"),
                item.get("final_ii"),
                item.get("constraint_ii"),
            )
            if isinstance(value, int)
        ]
        signatures.append({
            "type": bottleneck_type,
            "criticality": criticality_status,
            "max_ii": max(ii_values) if ii_values else None,
            "tripcount": item.get("tripcount") if isinstance(item.get("tripcount"), int) else None,
            "required_roles": roles,
        })

    if not role_order:
        if loop_candidate_count > 0:
            role_order.extend(["schedule", "parallelism"])
        if array_candidate_count > 0:
            role_order.append("banking")
    diagnostic_family_hints = [
        family
        for role in role_order
        for family in _ROLE_FAMILIES.get(role, ())
    ]
    slots = [slot for slot in (legal_slots or []) if isinstance(slot, dict)]
    slot_family_counts: Dict[str, int] = {}
    for slot in slots:
        for family in _slot_action_families(slot):
            slot_family_counts[family] = slot_family_counts.get(family, 0) + 1
    if slots:
        legal_family_hints = [
            family
            for family in diagnostic_family_hints
            if family in slot_family_counts
        ]
        actionable_roles = [
            role
            for role in role_order
            if set(_ROLE_FAMILIES.get(role, ())) & set(legal_family_hints)
        ]
        unresolved_required_roles = [
            role for role in required_roles if role not in actionable_roles
        ]
        required_roles = [
            role for role in required_roles if role in actionable_roles
        ]
        role_order = actionable_roles
    else:
        legal_family_hints = diagnostic_family_hints
        unresolved_required_roles = []
    return {
        "schema_version": "target_hls_mechanism_signature_v1",
        "target_kernel_id": str(target_kernel_id or ""),
        "target_environment": dict(target_environment or {}),
        "target_source_fingerprint": str(target_source_fingerprint or ""),
        "target_hls_pragma_fingerprint": str(target_hls_pragma_fingerprint or ""),
        "target_hls_pragma_count": max(0, int(target_hls_pragma_count)),
        "bottleneck_types": bottleneck_types,
        "bottleneck_signatures": signatures[:12],
        "role_priority": role_order,
        "required_roles": required_roles,
        "unresolved_required_roles": unresolved_required_roles,
        "legal_family_hints": list(dict.fromkeys(legal_family_hints)),
        "legal_action_surface": {
            "slot_count": len(slots),
            "family_counts": dict(sorted(slot_family_counts.items())),
            "parameter_envelopes": _slot_parameter_envelopes(slots),
        },
        "source_structure": {
            "loop_candidate_count": max(0, int(loop_candidate_count)),
            "array_candidate_count": max(0, int(array_candidate_count)),
            "diagnostic_loop_count": len(diagnostic_loop_keys),
            "diagnostic_array_count": len(diagnostic_array_keys),
        },
        "policy": "target diagnostics choose actions; retrieved evidence only transfers compatible mechanism and parameter priors",
    }


def target_conditioned_query(base_query: str, target_profile: Dict[str, Any]) -> str:
    signatures = target_profile.get("bottleneck_signatures") or []
    compact_signatures = [
        ":".join(
            str(value)
            for value in (
                row.get("type"),
                row.get("criticality"),
                row.get("max_ii"),
            )
            if value not in (None, "")
        )
        for row in signatures[:8]
    ]
    structure = target_profile.get("source_structure") or {}
    legal_surface = target_profile.get("legal_action_surface") or {}
    parameter_envelopes = legal_surface.get("parameter_envelopes") or {}
    parameter_text = ", ".join(
        f"{name}={values}"
        for name, values in list(parameter_envelopes.items())[:8]
    )
    return (
        f"{base_query} "
        f"Target kernel: {target_profile.get('target_kernel_id') or 'unknown'}. "
        f"Target bottleneck signature: {', '.join(compact_signatures) or 'unresolved'}. "
        f"Required mechanism roles: {', '.join(target_profile.get('required_roles') or []) or 'none'}. "
        f"Relevant mechanism roles: {', '.join(target_profile.get('role_priority') or []) or 'none'}. "
        f"Source structure: loop_candidates={structure.get('loop_candidate_count', 0)}, "
        f"array_candidates={structure.get('array_candidate_count', 0)}. "
        f"Retrieve transferable evidence for target-legal families: {', '.join(target_profile.get('legal_family_hints') or []) or 'none'}. "
        f"Legal parameter envelopes: {parameter_text or 'none'}."
    )


def build_runtime_retrieval_query(
    *,
    baseline_variant: str,
    baseline: Any,
    target_profile: Dict[str, Any],
) -> str:
    """Build the one runtime query shared by the runner and offline gates."""

    def metric(name: str) -> Any:
        if isinstance(baseline, dict):
            return baseline.get(name)
        return getattr(baseline, name)

    base_query = (
        "Optimize a Vitis HLS kernel using retrieved historical DSE-point evidence. "
        "Retrieve historical pragma lists, QoR, applicability, and risk for analysis; do not copy "
        "a design point's directive closure or target assignments into the current target. "
        f"Baseline variant: {baseline_variant}. "
        f"Baseline: latency_max={metric('latency_max')}, "
        f"transaction_interval_max={metric('ii_max')}, "
        f"dsp={metric('dsp')}, bram_18k={metric('bram_18k')}. "
        "Goal: reduce latency/II with modest resource increase."
    )
    return target_conditioned_query(base_query, target_profile)
