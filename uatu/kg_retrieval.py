from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import joblib
import numpy as np

from .kg_align import load_jsonl
from .kg_structure import build_structure_index
from .retrieval import (
    build_bm25_index,
    normalize_matrix,
    normalize_vector,
    pack_direct_topk_chunk_evidence,
    rrf_fuse_scores,
    topk_dot_scores,
    topk_sparse_scores)


def _props(row: Dict[str, Any]) -> Dict[str, Any]:
    return dict(row.get("properties") or {})


def _run_to_parent_id(run_id: str) -> str:
    """Translate a KG Run node ID to the canonical DSE-point parent ID."""
    if not run_id.startswith("run::") or "::dsepoint::" not in run_id:
        return ""
    return "dsepoint::" + run_id.removeprefix("run::").replace("::dsepoint::", "::", 1)


def _card_parent_ids(card: Dict[str, Any]) -> List[str]:
    return sorted({
        parent_id
        for run_id in (card.get("supported_by_runs") or [])
        for parent_id in [_run_to_parent_id(str(run_id))]
        if parent_id
    })


def _parent_retrieval_card_text(card: Dict[str, Any]) -> str:
    """Index only typed graph evidence, never target actions or bound slots."""
    q = dict(card.get("qor_summary") or {})
    return "\n".join([
        f"KERNEL_ID: {card.get('kernel_id')}",
        f"TARGET_TYPE: {card.get('target_type')}",
        f"TARGET_NODE: {card.get('target_node')}",
        f"MECHANISM_FAMILIES: {' '.join(card.get('positive_mechanism_families') or [])}",
        f"HISTORICAL_PRAGMAS: {' '.join(card.get('candidate_pragmas') or [])}",
        f"RISK: {card.get('risk')}",
        f"QOR_EVIDENCE_AVAILABLE: {bool(q)}",
    ])


def _parent_retrieval_structural_scores(
    kg_dir: Path,
    cards: List[Dict[str, Any]],
    *,
    kernel_id: str,
) -> np.ndarray:
    """Score historical evidence reachable from the current L1 program graph.

    This is a typed, finite three-hop route: current Program nodes -> L3
    similarity edges -> historical evidence card -> DSE-point parent.  It is
    intentionally not PPR: heterogeneous directive/slot degree would otherwise
    favor DSE points with many historical pragmas rather than the best related
    parent evidence.
    """
    program_nodes = load_jsonl(kg_dir / "program_nodes.jsonl")
    current_nodes = {
        str(row.get("node_id") or "")
        for row in program_nodes
        if str(_props(row).get("kernel_id") or "") == kernel_id
    }
    current_slots = {
        str(card.get("slot_id") or "")
        for card in cards
        if str(card.get("kernel_id") or "") == kernel_id and str(card.get("slot_id") or "")
    }
    node_scores: Dict[str, float] = {node_id: 1.0 for node_id in current_nodes}
    slot_scores: Dict[str, float] = {slot_id: 1.0 for slot_id in current_slots}
    for edge in load_jsonl(kg_dir / "similarity_edges.jsonl"):
        edge_type = str(edge.get("type") or "")
        if edge_type not in {
            "CODE_DATAFLOW_SIMILAR_TO",
            "SIMILAR_SUBGRAPH_TO",
            "SLOT_CONTEXT_SIMILAR_TO",
        }:
            continue
        src = str(edge.get("src") or "")
        dst = str(edge.get("dst") or "")
        score = float((edge.get("properties") or {}).get("score") or 0.0)
        if score <= 0.0:
            continue
        if edge_type == "CODE_DATAFLOW_SIMILAR_TO":
            if src in current_nodes:
                node_scores[dst] = max(node_scores.get(dst, 0.0), score)
            if dst in current_nodes:
                node_scores[src] = max(node_scores.get(src, 0.0), score)
        else:
            if src in current_slots:
                slot_scores[dst] = max(slot_scores.get(dst, 0.0), score)
            if dst in current_slots:
                slot_scores[src] = max(slot_scores.get(src, 0.0), score)
    return np.asarray([
        max(
            node_scores.get(str(card.get("target_node") or ""), 0.0),
            slot_scores.get(str(card.get("slot_id") or ""), 0.0),
        )
        for card in cards
    ], dtype=np.float32)


def _leading_chunk_indices(index_chunks: List[Dict[str, Any]], parent_ids: List[str]) -> List[int]:
    """Index of each parent's first chunk (chunk_order 0) in the frozen chunk index."""
    wanted = set(parent_ids)
    leading: Dict[str, int] = {}
    for index, chunk in enumerate(index_chunks):
        parent_id = str(chunk.get("parent_dsepoint_id") or "")
        if parent_id in wanted and int(chunk.get("chunk_order") or 0) == 0:
            leading.setdefault(parent_id, index)
    missing = [parent_id for parent_id in parent_ids if parent_id not in leading]
    if missing:
        raise ValueError(f"no leading chunk in the frozen index for {missing[0]}")
    return [leading[parent_id] for parent_id in parent_ids]


def load_directive_alignment(kg_dir: str | Path) -> Dict[str, Dict[str, int]]:
    """Baseline insertion line of every source pragma the graph could align.

    Returns ``{parent_dsepoint_id: {raw directive: line}}`` where ``line`` is the
    position of the pragma in the clean baseline source: one past the last
    statement that precedes it in the design-point source (the
    ``baseline_previous_line`` stored on the ``APPLIES_TO`` edge).
    """
    kg_path = Path(kg_dir)
    cached = kg_path / "kg_directive_alignment.json"
    if cached.is_file():
        return json.loads(cached.read_text(encoding="utf-8"))
    directives = {
        str(row.get("node_id") or ""): _props(row)
        for row in load_jsonl(kg_path / "run_nodes.jsonl")
        if row.get("type") == "Directive"
    }
    alignment: Dict[str, Dict[str, int]] = defaultdict(dict)
    for edge in load_jsonl(kg_path / "run_edges.jsonl"):
        if edge.get("type") != "APPLIES_TO":
            continue
        previous = (edge.get("properties") or {}).get("baseline_previous_line")
        directive = directives.get(str(edge.get("src") or ""))
        if previous is None or not directive:
            continue
        parent_id = _run_to_parent_id(str(directive.get("run_id") or ""))
        if parent_id:
            alignment[parent_id][str(directive.get("raw") or "")] = int(previous) + 1
    return dict(alignment)
_STRUCTURE_INDEX_CACHE: Dict[str, Any] = {}


def load_nest_units(kg_dir: str | Path):
    """Loop-nest unit layer of a graph directory (analysis/build_nest_variant.py)."""
    key = "nest::" + str(Path(kg_dir).resolve())
    if key not in _STRUCTURE_INDEX_CACHE:
        path = Path(kg_dir) / "kg_nest_units.joblib"
        if not path.is_file():
            raise ValueError("missing loop-nest units; run analysis/build_nest_variant.py")
        _STRUCTURE_INDEX_CACHE[key] = joblib.load(path)
    return _STRUCTURE_INDEX_CACHE[key]


def load_structure_index(kg_dir: str | Path):
    """Structure index of a graph directory (built by build_kg_parent_retrieval_artifacts)."""
    key = str(Path(kg_dir).resolve())
    if key not in _STRUCTURE_INDEX_CACHE:
        path = Path(kg_dir) / "kg_structure_index.joblib"
        if not path.is_file():
            raise ValueError("missing structure index; rebuild the KG parent retrieval artifacts")
        _STRUCTURE_INDEX_CACHE[key] = joblib.load(path)
    return _STRUCTURE_INDEX_CACHE[key]


def _aggregate_ranked_cards_to_parents(
    ranked_card_indices: List[int],
    cards: List[Dict[str, Any]],
    *,
    parent_tiebreak: str = "card_rank_profile",
    parent_speedups: Dict[str, float] | None = None,
) -> List[Dict[str, Any]]:
    """Order parents by the rank of their best supporting card.

    All parents of one card share that card's rank.  ``card_rank_profile``
    separates them by the ranks of the other cards that support each parent
    (second-best card first, and so on); only parents with identical profiles
    fall back to the ID.  ``parent_id`` is the previous behaviour: ties broken
    by ID alone, so a card's first ``max_parents`` parents in alphabetical
    order always won.  Neither of these reads QoR or sums scores.

    ``paired_speedup`` (opt-in) orders the parents that share a best card by
    their paired speedup, highest first.  A card's parents all belong to one
    kernel and target the same slot, so QoR only chooses among configurations
    of one program; it never moves a parent ahead of a better-ranked card.
    This departs from the ``qor_used_for_ranking: False`` contract.
    """
    groups: Dict[str, Dict[str, Any]] = {}
    for rank, index in enumerate(ranked_card_indices, start=1):
        for parent_id in cards[index].get("parent_dsepoint_ids") or []:
            group = groups.setdefault(parent_id, {
                "parent_dsepoint_id": parent_id,
                "best_chunk_rank": rank,
                "best_chunk_index": index,
                "chunk_indices": [],
                "supporting_card_ranks": [],
            })
            group["supporting_card_ranks"].append(rank)
    # The trailing inf makes a parent with further supporting cards beat one
    # whose profile is a strict prefix of it.
    key = lambda group: (tuple(group["supporting_card_ranks"]) + (float("inf"),), group["parent_dsepoint_id"])
    return sorted(groups.values(), key=key)


def build_kg_parent_retrieval_artifacts(
    kg_dir: Path,
    *,
    embed_client: Any,
    embed_model: str,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """Materialize the frozen dual KG-card index for the S5 representation arm.

    The graph remains the retrieval representation: text only seeds a card;
    L1/L3 topology provides an independently ranked graph route.  The output
    contains parent IDs and canonical hashes solely for retrieval provenance;
    prompt rendering remains in ``hydrate_parent_evidence``.
    """
    out = Path(kg_dir)
    parent_rows = load_jsonl(out / "graph_parent_evidence.jsonl")
    parent_by_id = {str(row.get("parent_dsepoint_id") or ""): row for row in parent_rows}
    if not parent_by_id or len(parent_by_id) != len(parent_rows):
        raise ValueError("KG graph_parent_evidence has missing or duplicate parent IDs")
    source_cards = load_jsonl(out / "evidence_cards.jsonl")
    cards: List[Dict[str, Any]] = []
    for source in source_cards:
        parent_ids = _card_parent_ids(source)
        if not parent_ids or any(parent_id not in parent_by_id for parent_id in parent_ids):
            continue
        cards.append({
            "evidence_id": str(source.get("evidence_id") or ""),
            "kernel_id": str(source.get("kernel_id") or ""),
            "slot_id": str(source.get("slot_id") or ""),
            "target_node": str(source.get("target_node") or ""),
            "target_type": str(source.get("target_type") or ""),
            "positive_mechanism_families": list(source.get("positive_mechanism_families") or []),
            "candidate_pragmas": list(source.get("candidate_pragmas") or []),
            "risk": str(source.get("risk") or ""),
            "qor_summary": dict(source.get("qor_summary") or {}),
            "parent_dsepoint_ids": parent_ids,
            "canonical_document_sha256s": {
                parent_id: str(parent_by_id[parent_id].get("canonical_document_sha256") or "")
                for parent_id in parent_ids
            },
        })
    if not cards:
        raise ValueError("KG has no evidence cards linked to canonical parent documents")
    texts = [_parent_retrieval_card_text(card) for card in cards]
    embeddings: List[List[float]] = []
    for start in range(0, len(texts), batch_size):
        embeddings.extend(embed_client.embed(embed_model, texts[start : start + batch_size], timeout=None))
    dense = normalize_matrix(np.asarray(embeddings, dtype=np.float32))
    sparse = build_bm25_index(texts, k1=1.2, b=0.75)
    artifact = {
        "schema_version": "kg_parent_retrieval_dual_v1",
        "embed_model": embed_model,
        "cards": cards,
        "dense": dense,
        "sparse": sparse,
        "canonical_parent_count": len(parent_by_id),
        "canonical_parent_ids_sha256": hashlib.sha256(
            "\n".join(sorted(parent_by_id)).encode("utf-8")
        ).hexdigest(),
        "graph_files": {
            name: hashlib.sha256((out / name).read_bytes()).hexdigest()
            for name in (
                "program_nodes.jsonl",
                "similarity_edges.jsonl",
                "evidence_cards.jsonl",
                "graph_parent_evidence.jsonl",
            )
        },
    }
    joblib.dump(artifact, out / "kg_parent_retrieval_dual.joblib")
    joblib.dump(build_structure_index(out), out / "kg_structure_index.joblib")
    _STRUCTURE_INDEX_CACHE.pop(str(out.resolve()), None)
    (out / "kg_directive_alignment.json").unlink(missing_ok=True)
    (out / "kg_directive_alignment.json").write_text(
        json.dumps(load_directive_alignment(out), ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with (out / "kg_parent_retrieval_cards.jsonl").open("w", encoding="utf-8") as handle:
        for card in cards:
            handle.write(json.dumps(card, ensure_ascii=False, sort_keys=True) + "\n")
    stats = {
        "schema_version": artifact["schema_version"],
        "index_representation": "dual_sparse_dense",
        "retrieval_fusion": "rrf_sparse_dense_structural",
        "parent_aggregation": "best_graph_card_rank_no_score_sum",
        "parent_count": len(parent_by_id),
        "card_count": len(cards),
        "embedding_dim": int(dense.shape[1]),
        "embed_model": embed_model,
    }
    (out / "kg_parent_retrieval_stats.json").write_text(
        json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    meta_path = out / "kg_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["parent_retrieval_runtime_contract"] = {
        "graph_role": "parallel_representation_and_parent_retrieval_only",
        "historical_directives_visible_as_evidence": True,
        "parent_selection": "best_graph_card_rank_without_score_sum",
        "parent_hydration": "compact_v1",
        "direct_historical_directive_to_target_fill": "forbidden",
        "target_action_surface_source": "not_read_by_graph_retrieval",
        "target_slot_binding_or_projection": "forbidden",
    }
    meta_path.write_text(
        json.dumps(meta, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return stats


def retrieve_kg_parent_context(
    kg_dir: str | Path,
    *,
    query: str,
    kernel_id: str,
    embed_client: Any,
    embed_model: str,
    parent_documents: Dict[str, Dict[str, Any]],
    max_chars: int,
    max_parents: int = 3,
    parent_tiebreak: str = "card_rank_profile",
    use_structural_rank: bool = True,
    evidence_view: str = "compact_v1",
    index_chunks: List[Dict[str, Any]] | None = None,
    complete_configurations: bool = False,
    graph_directive_alignment: bool = False,
    parent_selection: str = "card_rank",
    candidate_cards: int = 12,
    excluded_kernel_ids: Iterable[str] = (),
    target_slots: List[Dict[str, Any]] | None = None,
    pinned_parent_ids: List[str] | None = None,
    max_chunks: int | None = None,
) -> Tuple[str, List[Dict[str, Any]], Dict[str, Any]]:
    """Retrieve graph-ranked canonical parents and hydrate with the S4 renderer.

    This does not receive target slots or an action graph.  It therefore cannot
    bind historical directives to the target, expand its action surface, or
    turn a historical pragma closure into a target directive.

    ``use_structural_rank=False`` ranks the same cards by sparse + dense only
    (the G1 arm of the structural-rank ablation; the default is G2).

    ``evidence_view="direct_topk_chunks_v1"`` keeps the graph's parent selection
    but renders each selected parent through its leading chunk (preface, paired
    QoR and directive summary) from ``index_chunks``, with the same renderer as
    the flat direct-chunk arms.  The prompt format then matches those arms and
    only the selected evidence differs.  Two graph-backed options apply to this
    view: ``complete_configurations`` follows a long directive list into the
    parent's next chunks before moving on to the next parent, and
    ``graph_directive_alignment`` attaches the graph's source alignment (and
    the parent's paired QoR for continuation chunks) to the evidence cards so
    that the prompt's evidence-to-slot binding uses it.
    """
    excluded_kernels = {str(k) for k in excluded_kernel_ids}
    kg_path = Path(kg_dir)
    artifact_path = kg_path / "kg_parent_retrieval_dual.joblib"
    if not artifact_path.is_file():
        raise ValueError("missing frozen KG parent retrieval artifact")
    artifact = joblib.load(artifact_path)
    if str(artifact.get("schema_version") or "") != "kg_parent_retrieval_dual_v1":
        raise ValueError("unsupported KG parent retrieval artifact schema")
    if str(artifact.get("embed_model") or "") != embed_model:
        raise ValueError("KG parent retrieval embedding model differs from frozen request")
    cards = list(artifact.get("cards") or [])
    dense = np.asarray(artifact.get("dense"), dtype=np.float32)
    sparse = artifact.get("sparse")
    if not cards or dense.shape[0] != len(cards) or not isinstance(sparse, dict):
        raise ValueError("invalid frozen KG parent retrieval artifact")
    parent_hashes = {
        parent_id: str((card.get("canonical_document_sha256s") or {}).get(parent_id) or "")
        for card in cards
        for parent_id in (card.get("parent_dsepoint_ids") or [])
    }
    for parent_id, kg_sha in parent_hashes.items():
        parent = parent_documents.get(parent_id)
        if parent is None or str(parent.get("canonical_document_sha256") or "") != kg_sha:
            raise ValueError(f"{parent_id}: KG parent provenance differs from frozen parent hydration")
    q_dense = normalize_vector(np.asarray(embed_client.embed(embed_model, [query], timeout=None)[0], dtype=np.float32))
    n_cards = len(cards)
    dense_rank, dense_scores = topk_dot_scores(dense, q_dense, n_cards)
    sparse_rank, sparse_scores = topk_sparse_scores(sparse, query, n_cards)
    structural_scores = _parent_retrieval_structural_scores(kg_path, cards, kernel_id=kernel_id)
    structural_rank = sorted(
        (index for index, score in enumerate(structural_scores) if score > 0.0),
        key=lambda index: (-float(structural_scores[index]), str(cards[index].get("evidence_id") or "")),
    )
    ranked = rrf_fuse_scores(
        [dense_rank, sparse_rank, structural_rank] if structural_rank else [dense_rank, sparse_rank],
        k=n_cards,
    )
    if excluded_kernels:
        # Held-out protocols: evidence of these kernels is not retrievable.
        ranked = [(index, score) for index, score in ranked if str(cards[index].get("kernel_id") or "") not in excluded_kernels]
    rrf_scores = {index: float(rrf_score) for index, rrf_score in ranked}
    parent_speedups = None
    all_groups = _aggregate_ranked_cards_to_parents(
        [index for index, _ in ranked],
        cards,
        parent_tiebreak=parent_tiebreak,
        parent_speedups=parent_speedups,
    )
    selected_groups = (
      all_groups[:max_parents]
    )
    for group in selected_groups:
        index = group["best_chunk_index"]
        group["graph_support"] = {
            "evidence_id": cards[index].get("evidence_id"),
            "rrf_score": rrf_scores[index],
            "dense_score": float(dense_scores[index]),
            "sparse_score": float(sparse_scores[index]),
            "structural_score": float(structural_scores[index]),
        }
    if not index_chunks:
        raise ValueError("direct_topk_chunks_v1 graph evidence needs the frozen index chunks")
    selected_parent_ids = [str(g["parent_dsepoint_id"]) for g in selected_groups]
    chunk_budget = int(max_parents)
    chunk_indices = (
        _leading_chunk_indices(index_chunks, selected_parent_ids)
    )
    context, records = pack_direct_topk_chunk_evidence(
        index_chunks,
        chunk_indices,
        max_chars=max_chars,
        max_chunks=chunk_budget,
        target_kernel_id=kernel_id,
        directive_alignment=None,
        parent_qor=None,
        structural_alignment={
            str(group["parent_dsepoint_id"]): group["structural_utility"]["alignment"]
            for group in selected_groups
            if (group.get("structural_utility") or {}).get("alignment")
        } or None,
    )
    support_by_parent = {
        str(group["parent_dsepoint_id"]): dict(group["graph_support"])
        for group in selected_groups
    }
    for record in records:
        record["graph_retrieval"] = support_by_parent.get(str(record.get("parent_dsepoint_id") or ""), {})
    meta = {
        "pipeline": "dual_index_card_ranking_plus_l1_l3_structural_routing_then_best_card_parent_aggregation_then_compact_hydration",
        "index_representation": "dual_sparse_dense",
        "rank_fusion": "rrf_sparse_dense_structural" if structural_rank else "rrf_sparse_dense",
        "structural_route": "current_L1_program_nodes_to_L3_similarity_to_historical_cards_to_parent",
        "candidate_card_count": n_cards,
        "structural_card_count": len(structural_rank),
        "selected_parent_count": len(records),
        "aggregation": "best_graph_card_rank_no_score_sum",
        "parent_tiebreak": parent_tiebreak,
        "hydration": (
            "leading_chunk_direct_topk_chunks_v1"
        ),
        "qor_used_for_ranking": False,
        "parent_selection": parent_selection,
        "selection_uses_target_action_surface": False,
        "pinned_parents": False,
        "structural_utility": None,
        "excluded_kernel_ids": sorted(excluded_kernels),
        "complete_configurations": bool(False),
        "graph_directive_alignment": bool(False),
        "target_binding_or_action_surface_mutation": False,
        "historical_directives": "visible_only_in_hydrated_parent_evidence",
        "context_records": records,
    }
    return context, records, meta
