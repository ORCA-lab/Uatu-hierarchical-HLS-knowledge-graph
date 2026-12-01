from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List

import joblib
import numpy as np
from tqdm import tqdm

from .chunking import (
    add_hls_tags,
    approximate_token_count,
    chunk_code_aware_records,
    overlapping_chunk_spans)
from .ollama_client import OllamaClient
from .retrieval import build_bm25_index, normalize_matrix

_FIELD_RE = re.compile(r"^([A-Z][A-Z0-9_]+):\s*(.*)$", re.M)
_NUM_RE = re.compile(r"^-?\d+(?:\.\d+)?$")
_DIRECTIVE_RE = re.compile(r"\bset_directive_([A-Za-z_][A-Za-z0-9_]*)\b([^\n;]*)", re.I)
_PRAGMA_RE = re.compile(r"#\s*pragma\s+HLS\s+([A-Za-z_][A-Za-z0-9_]*)([^\n]*)", re.I)
_LOOP_LABEL_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(?:for|while)\b", re.M)
_ARRAY_DECL_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_\s\*]*\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]+\])+", re.M)


def iter_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _fields(text: str) -> Dict[str, str]:
    return {m.group(1).lower(): m.group(2).strip() for m in _FIELD_RE.finditer(text or "")}


def _split_header_body(text: str, header_lines: int = 20) -> tuple[str, str]:
    lines = (text or "").splitlines()
    split_at = None
    for i, line in enumerate(lines[: max(header_lines * 2, header_lines)]):
        if i >= 3 and not line.strip():
            split_at = i
            break
    if split_at is None:
        split_at = header_lines
    header = "\n".join(lines[:split_at]).strip()
    body = "\n".join(lines[split_at + 1 :]).strip() if split_at < len(lines) and not lines[split_at].strip() else "\n".join(lines[split_at:]).strip()
    return header, body


def _directive_families(text: str) -> List[str]:
    vals: List[str] = []
    for m in re.finditer(r"\bset_directive_([A-Za-z_][A-Za-z0-9_]*)\b", text or ""):
        vals.append(m.group(1).lower())
    for fam, pat in {
        "pipeline": r"#\s*pragma\s+HLS\s+PIPELINE\b",
        "unroll": r"#\s*pragma\s+HLS\s+UNROLL\b",
        "dataflow": r"#\s*pragma\s+HLS\s+DATAFLOW\b",
        "array_partition": r"#\s*pragma\s+HLS\s+ARRAY_PARTITION\b",
        "inline": r"#\s*pragma\s+HLS\s+INLINE\b",
    }.items():
        if re.search(pat, text or "", re.I):
            vals.append(fam)
    return sorted(set(vals))


def _parse_num(text: Any) -> float | None:
    s = str(text or "").strip()
    if not s or s.upper() == "NA" or not _NUM_RE.match(s):
        return None
    try:
        return float(s)
    except Exception:
        return None


def _split_csv(text: str) -> List[str]:
    return [x.strip() for x in re.split(r"\s*,\s*", text or "") if x.strip()]


def _directive_records(text: str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for m in _DIRECTIVE_RE.finditer(text or ""):
        family = m.group(1).strip().lower()
        rest = m.group(2).strip()
        target = ""
        args = rest
        parts = re.split(r"\s+", rest)
        for p in reversed(parts):
            if p and not p.startswith("-") and "=" not in p:
                target = p.strip()
                break
        records.append({
            "family": family,
            "target": target,
            "args": args[:240],
            "source": "tcl",
        })
    for m in _PRAGMA_RE.finditer(text or ""):
        family = m.group(1).strip().lower()
        records.append({
            "family": family,
            "target": "",
            "args": m.group(2).strip()[:240],
            "source": "pragma",
        })
    return records


def _metric_fields(merged: Dict[str, str]) -> Dict[str, float | None]:
    keys = [
        "baseline_latency_max",
        "design_latency_max",
        "delta_latency_max",
        "baseline_ii_max",
        "design_ii_max",
        "delta_ii_max",
        "baseline_lut",
        "design_lut",
        "delta_lut",
        "baseline_dsp",
        "design_dsp",
        "delta_dsp",
        "baseline_bram_18k",
        "design_bram_18k",
        "delta_bram_18k",
        "baseline_ff",
        "design_ff",
        "delta_ff",
        "baseline_uram",
        "design_uram",
        "delta_uram",
    ]
    return {k: _parse_num(merged.get(k)) for k in keys}


def _outcome_fields(metrics: Dict[str, float | None]) -> Dict[str, Any]:
    dlat = metrics.get("delta_latency_max")
    dii = metrics.get("delta_ii_max")
    improved_latency = dlat is not None and dlat < 0
    worsened_latency = dlat is not None and dlat > 0
    improved_ii = dii is not None and dii < 0
    speedup = None
    base_lat = metrics.get("baseline_latency_max")
    design_lat = metrics.get("design_latency_max")
    if base_lat and design_lat and design_lat > 0:
        speedup = float(base_lat) / float(design_lat)
    return {
        "latency_improved": improved_latency,
        "latency_worsened": worsened_latency,
        "ii_improved": improved_ii,
        "speedup_vs_baseline": speedup,
        "qor_label": "latency_improved" if improved_latency else ("latency_worsened" if worsened_latency else "unknown"),
    }


def _code_structure(text: str) -> Dict[str, Any]:
    loops = sorted(set(_LOOP_LABEL_RE.findall(text or "")))[:80]
    arrays = sorted(set(_ARRAY_DECL_RE.findall(text or "")))[:80]
    memory_terms = sorted(set(re.findall(r"\b(?:m_axi|s_axilite|axis|stream|ap_fifo|bram|uram|ram_[12]p)\b", text or "", re.I)))[:40]
    return {
        "loop_labels": loops,
        "arrays": arrays,
        "memory_terms": [x.lower() for x in memory_terms],
    }


def _code_tokens(text: str) -> List[str]:
    return re.findall(r"[A-Za-z_]\w*|\d+\.\d+|\d+|==|!=|<=|>=|->|::|[^\s]", text or "")


def _chunk_metadata(
    *,
    doc: Dict[str, Any],
    header: str,
    chunk_text: str,
    index_strategy: str,
    chunk_type: str,
    section: str,
    function: str,
    order: int,
    retrieval_role: str,
) -> Dict[str, Any]:
    header_fields = _fields(header)
    text_fields = _fields(chunk_text)
    merged = {**header_fields, **text_fields}
    directive_types = [x.lower() for x in _split_csv(merged.get("directive_types", ""))]
    directive_types = sorted(set(directive_types + _directive_families(chunk_text)))
    kernel_id = str(doc.get("kernel_id") or merged.get("kernel_id", ""))
    suite = kernel_id.split("/", 1)[0] if "/" in kernel_id else ""
    directives = _directive_records(chunk_text)
    directive_targets = sorted(set(_split_csv(merged.get("directive_targets", "")) + [d["target"] for d in directives if d.get("target")]))
    metrics = _metric_fields(merged)
    outcome = _outcome_fields(metrics)
    code_structure = _code_structure(chunk_text)
    qor_pair = dict(doc.get("qor_pair") or {})
    canonical_closure = dict(doc.get("canonical_action_closure") or {})
    causal_mechanism = dict(doc.get("causal_mechanism") or {})
    hls_metadata = {
        "parent_dsepoint_id": str(doc.get("parent_dsepoint_id") or doc.get("doc_id") or ""),
        "canonical_document_sha256": str(doc.get("canonical_document_sha256") or ""),
        "kernel_id": kernel_id,
        "suite": suite,
        "top_func": merged.get("top_func", ""),
        "doc_kind": str(doc.get("doc_kind") or merged.get("doc_kind", "")),
        "dsepoint_id": str(doc.get("dsepoint_id") or merged.get("dsepoint_id", "")),
        "source": merged.get("source", ""),
        "metrics": metrics,
        "outcome": outcome,
        "qor_pair": qor_pair,
        "causal_mechanism": causal_mechanism,
        "verification": dict(doc.get("verification") or {}),
        "code_structure": code_structure,
        "hardware_terms": sorted(set(code_structure.get("memory_terms", []) + [
            x for x in ("latency", "ii", "dsp", "bram", "lut", "ff", "uram")
            if re.search(rf"\b{x}\b", chunk_text or "", re.I)
        ])),
    }
    if not causal_mechanism:
        hls_metadata.update({
            "directive_records": directives[:80],
            "directive_families": directive_types,
            "directive_targets": directive_targets[:80],
        })
        if canonical_closure:
            hls_metadata["canonical_action_closure"] = canonical_closure

    metadata = {
        "parent_dsepoint_id": str(doc.get("parent_dsepoint_id") or doc.get("doc_id") or ""),
        "canonical_document_sha256": str(doc.get("canonical_document_sha256") or ""),
        "index_strategy": index_strategy,
        "chunk_type": chunk_type,
        "section": section,
        "function": function,
        "chunk_order": order,
        "retrieval_role": retrieval_role,
        "source": merged.get("source", ""),
        "kernel_id": kernel_id,
        "suite": suite,
        "top_func": merged.get("top_func", ""),
        "doc_kind": str(doc.get("doc_kind") or merged.get("doc_kind", "")),
        "dsepoint_id": str(doc.get("dsepoint_id") or merged.get("dsepoint_id", "")),
        "qor_pair": qor_pair,
        "causal_mechanism": causal_mechanism,
        "verification": dict(doc.get("verification") or {}),
        "hls_metadata": hls_metadata,
        "token_count_approx": len(_code_tokens(chunk_text)),
        "char_count": len(chunk_text),
    }
    if not causal_mechanism:
        metadata["directive_types"] = directive_types
        metadata["directive_targets"] = directive_targets
        if canonical_closure:
            metadata["canonical_action_closure"] = canonical_closure
    return metadata


def _make_chunk(
    *,
    doc: Dict[str, Any],
    doc_id: str,
    header: str,
    header_with_tags: str,
    chunk_body: str,
    index_strategy: str,
    chunk_type: str,
    section: str,
    function: str,
    order: int,
    retrieval_role: str = "primary_retrieval",
    prepend_header: bool = True,
) -> Dict[str, Any]:
    # C3 already exposes exact mechanism-family counts.  Repeating generic
    # HLS_TAGS would bias sparse retrieval without adding a new point fact.
    chunk_header = ""
    if prepend_header:
        chunk_header = (
            header_with_tags
        )
    text = chunk_header + chunk_body
    metadata = _chunk_metadata(
        doc=doc,
        header=header,
        chunk_text=text,
        index_strategy=index_strategy,
        chunk_type=chunk_type,
        section=section,
        function=function,
        order=order,
        retrieval_role=retrieval_role,
    )
    metadata["body_token_count_approx"] = approximate_token_count(chunk_body)
    metadata["body_char_count"] = len(chunk_body.rstrip("\n"))
    return {
        "chunk_id": f"{doc_id}::c{order}",
        "doc_id": doc_id,
        "text": text,
        **metadata,
        "metadata": metadata,
    }


def make_chunks_for_doc(
    doc: Dict[str, Any],
    *,
    index_strategy: str,
    schema: str,
    chunk_tokens: int,
    overlap_tokens: int,
    max_section_chars: int,
) -> List[Dict[str, Any]]:
    doc_id = str(doc["doc_id"])
    text = str(doc["text"])
    header, body = _split_header_body(text)
    header_with_tags = add_hls_tags(header, body)
    rows: List[Dict[str, Any]] = []

    def add(
        body_text: str,
        chunk_type: str,
        section: str,
        function: str = "",
        retrieval_role: str = "primary_retrieval",
        prepend_header: bool = True,
    ) -> None:
        rows.append(_make_chunk(
            doc=doc,
            doc_id=doc_id,
            header=header,
            header_with_tags=header_with_tags,
            chunk_body=body_text,
            index_strategy=index_strategy,
            chunk_type=chunk_type,
            section=section,
            function=function,
            order=len(rows),
            retrieval_role=retrieval_role,
            prepend_header=prepend_header,
        ))

    if overlap_tokens > 0 and True:
        view_text = text
        spans = overlapping_chunk_spans(
            view_text, chunk_tokens=chunk_tokens, overlap_tokens=overlap_tokens,
            max_chars=max_section_chars, code_aware=True,
        )
        view_hash = hashlib.sha256(view_text.encode()).hexdigest()
        sections = list(re.finditer(r"(?m)^##\s+([^\n]+)", view_text))
        for order, span in enumerate(spans):
            kind = index_strategy
            section = "DOCUMENT"
            current = [m.group(1) for m in sections if m.start() <= span["char_start"]]
            inside = [m.group(1) for m in sections if span["char_start"] < m.start() < span["char_end"]]
            section = "+".join(dict.fromkeys((current[-1:] or ["PREFACE"]) + inside))
            add(span["text"], kind, section, prepend_header=False)
            continuity = {
                "view_sha256": view_hash, "view_kind": index_strategy,
                "chunk_order": order, "chunk_count": len(spans),
                **{key: value for key, value in span.items() if key != "text"},
                "previous_chunk_id": f"{doc_id}::c{order - 1}" if order else None,
                "next_chunk_id": f"{doc_id}::c{order + 1}" if order + 1 < len(spans) else None,
            }
            rows[-1]["continuity"] = continuity
            rows[-1]["metadata"]["continuity"] = continuity
            rows[-1]["content_sha256"] = hashlib.sha256(span["text"].encode()).hexdigest()
        return rows

    for rec in chunk_code_aware_records(
        text,
        chunk_tokens=chunk_tokens,
        overlap_tokens=overlap_tokens,
        max_section_chars=max_section_chars,
    ):
        add(
            str(rec["text"]),
            str(rec.get("chunk_type", "text")),
            str(rec.get("section", "BODY")),
            str(rec.get("function", "")),
            prepend_header=False,
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build the retrieval index (code-aware chunks, BM25, dense embeddings) from the design-point corpus."
    )
    ap.add_argument("--corpus", required=True, help="Design-point corpus (jsonl), one document per historical design point.")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--embed_model", required=True)
    ap.add_argument("--ollama_host", default="http://localhost:11434")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max_docs", type=int, default=0)
    ap.add_argument("--chunk_tokens", type=int, default=500)
    ap.add_argument("--overlap_tokens", type=int, default=50)
    ap.add_argument("--max_section_chars", type=int, default=3000)
    args = ap.parse_args()

    index_strategy = "code_aware"
    schema = "hls"

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    client = OllamaClient(host=args.ollama_host)

    chunk_records: List[Dict[str, Any]] = []
    parent_documents: Dict[str, Dict[str, Any]] = {}
    n_docs = 0
    for i, doc in enumerate(iter_jsonl(args.corpus)):
        parent_id = str(doc.get("parent_dsepoint_id") or doc.get("doc_id") or "")
        digest = str(doc.get("canonical_document_sha256") or "")
        if not parent_id or not digest or parent_id in parent_documents:
            raise SystemExit("--corpus has an invalid parent identity or hash")
        parent_documents[parent_id] = doc
        if args.max_docs and i >= args.max_docs:
            continue
        n_docs += 1
        chunk_records.extend(make_chunks_for_doc(
            doc,
            index_strategy=index_strategy,
            schema=schema,
            chunk_tokens=args.chunk_tokens,
            overlap_tokens=args.overlap_tokens,
            max_section_chars=args.max_section_chars,
        ))

    with (outdir / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for r in chunk_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if parent_documents:
        selected_parent_ids = {str(record.get("parent_dsepoint_id") or "") for record in chunk_records}
        with (outdir / "parents.jsonl").open("w", encoding="utf-8") as f:
            for parent_id in sorted(selected_parent_ids):
                f.write(json.dumps(parent_documents[parent_id], ensure_ascii=False, sort_keys=True) + "\n")

    texts = [r["text"] for r in chunk_records]
    if not texts:
        raise SystemExit("No chunks produced")

    embs: List[List[float]] = []
    for s in tqdm(range(0, len(texts), args.batch), desc="Embedding"):
        embs.extend(client.embed(args.embed_model, texts[s : s + args.batch], timeout=None))
    E = normalize_matrix(np.asarray(embs, dtype=np.float32))
    np.save(outdir / "embeddings.npy", E)

    bm25 = build_bm25_index(texts, k1=1.2, b=0.75)
    joblib.dump(bm25, outdir / "bm25.joblib")

    meta = {
        "schema_version": "frozen_hls_rag_index_metadata_v2",
        "corpus": args.corpus,
        "chunks_corpus": "",
        "canonical_corpus": args.corpus,
        "chunk_input_frozen": False,
        "chunking_view": index_strategy,
        "index_representation": {
            "name": "dual_sparse_dense",
            "sparse_artifact": "bm25.joblib",
            "dense_artifact": "embeddings.npy",
        },
        "retrieval_policy": {"name": "runtime_selected", "choices": ["sparse", "dense", "hybrid_rrf"]},
        "downstream_evidence_composition": "runtime_selected_not_part_of_index",
        "chunk_role_contract": (
            "all_chunks_are_primary_retrieval_units"
        ),
        "schema": schema,
        "embed_model": args.embed_model,
        "ollama_host": args.ollama_host,
        "n_docs": n_docs,
        "n_parent_documents": len(parent_documents),
        "has_parent_hydration": bool(parent_documents),
        "n_chunks": len(chunk_records),
        "dim": int(E.shape[1]),
        "embedding_normalized": True,
        "similarity": "cosine_via_normalized_dot",
        "has_dense": True,
        "has_sparse": True,
        "has_graph": False,
        "chunk_tokens": args.chunk_tokens,
        "overlap_tokens": args.overlap_tokens,
        "max_section_chars": args.max_section_chars,
        "bm25": {
            "k1": 1.2,
            "b": 0.75,
            "token_pattern": r"(?u)[A-Za-z_][A-Za-z0-9_]*|\d+\.\d+|\d+",
        },
    }
    (outdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"OK. outdir={outdir} chunking_view={index_strategy} docs={n_docs} chunks={len(chunk_records)} dim={E.shape[1]}")


if __name__ == "__main__":
    main()
