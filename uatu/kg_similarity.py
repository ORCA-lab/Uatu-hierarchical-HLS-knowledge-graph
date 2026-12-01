from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from .kg_align import load_jsonl
from .kg_schema import KGEdge, write_jsonl


def _props(row: Dict[str, Any] | None) -> Dict[str, Any]:
    return dict((row or {}).get("properties") or {})


def _edge(src: str, dst: str, edge_type: str, props: Dict[str, Any] | None = None, provenance: Dict[str, Any] | None = None) -> Dict[str, Any]:
    return KGEdge(src=src, dst=dst, type=edge_type, properties=props or {}, provenance=provenance or {}).to_json()


def _tokens(value: Any) -> Set[str]:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str) if not isinstance(value, str) else value
    return {x.lower() for x in re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+", text or "")}


def _comment_tokens(text: str) -> Set[str]:
    """Extract lightweight natural-language/function-description tokens from C/C++ comments."""
    comments: List[str] = []
    in_block = False
    block_parts: List[str] = []
    for line in text.splitlines():
        s = line
        if in_block:
            end = s.find("*/")
            if end >= 0:
                block_parts.append(s[:end])
                comments.append(" ".join(block_parts))
                block_parts = []
                in_block = False
                s = s[end + 2:]
            else:
                block_parts.append(s)
                continue
        while "/*" in s:
            start = s.find("/*")
            end = s.find("*/", start + 2)
            if end >= 0:
                comments.append(s[start + 2:end])
                s = s[:start] + " " + s[end + 2:]
            else:
                block_parts = [s[start + 2:]]
                in_block = True
                s = s[:start]
                break
        if "//" in s:
            comments.append(s[s.find("//") + 2:])
    stop = {
        "the", "and", "for", "with", "this", "that", "from", "into", "are", "was",
        "were", "has", "have", "not", "todo", "fixme", "copyright", "license",
    }
    return {tok for tok in _tokens(" ".join(comments)) if tok not in stop and len(tok) > 2}


def _function_comment_tokens(program_nodes: Dict[str, Dict[str, Any]]) -> Dict[Tuple[str, str, str], Set[str]]:
    """Collect comments local to a function, never an entire source file.

    File-level comments made unrelated helper functions appear semantically
    similar.  Comments are only a weak disambiguator after AST/dataflow match,
    so their scope must be as local as the function role they describe.
    """
    source_paths = {
        (str(_props(row).get("kernel_id") or ""), str(_props(row).get("file_rel") or "")): Path(str(_props(row).get("path") or ""))
        for row in program_nodes.values()
        if row.get("type") == "SourceFile"
    }
    out: Dict[Tuple[str, str, str], Set[str]] = {}
    for row in program_nodes.values():
        if row.get("type") != "Function":
            continue
        props = _props(row)
        kernel_id = str(props.get("kernel_id") or "")
        file_rel = str(props.get("file_rel") or "")
        function = str(props.get("name") or "")
        path = source_paths.get((kernel_id, file_rel))
        if not kernel_id or not file_rel or not function or path is None or not path.is_file():
            continue
        try:
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
            start = max(1, int(props.get("line_start") or 1))
            end = min(len(lines), int(props.get("line_end") or start))
            out[(kernel_id, file_rel, function)] = _comment_tokens("\n".join(lines[start - 1:end]))
        except Exception:
            out[(kernel_id, file_rel, function)] = set()
    return out


def _jaccard(a: Iterable[Any], b: Iterable[Any]) -> Optional[float]:
    """Jaccard overlap, or None when both sides are empty.

    Two empty sets carry no evidence either way.  Counting them as a perfect
    match gave every pair of call-free loops full call-context credit.
    """
    aa = {str(x).lower() for x in a if str(x)}
    bb = {str(x).lower() for x in b if str(x)}
    if not aa and not bb:
        return None
    if not aa or not bb:
        return 0.0
    return len(aa & bb) / len(aa | bb)


def _weighted_mean(parts: Iterable[Tuple[float, Optional[float]]]) -> Optional[float]:
    """Weighted mean over the components that carry evidence (weights renormalized)."""
    kept = [(weight, value) for weight, value in parts if value is not None]
    total = sum(weight for weight, _ in kept)
    if total <= 0.0:
        return None
    return sum(weight * value for weight, value in kept) / total


def _num_sim(a: Any, b: Any, default: float = 0.5) -> float:
    try:
        x = float(a)
        y = float(b)
    except Exception:
        return default
    return 1.0 / (1.0 + abs(x - y))


def _name_from_node(row: Dict[str, Any] | None) -> str:
    p = _props(row)
    return str(p.get("name") or p.get("array_name") or p.get("loop_key") or p.get("label") or p.get("function") or "")


def _arrays_for_target(target_node: str, program_nodes: Dict[str, Dict[str, Any]], program_edges: List[Dict[str, Any]]) -> Tuple[Set[str], Set[str]]:
    reads: Set[str] = set()
    writes: Set[str] = set()
    for e in program_edges:
        if e.get("src") != target_node or e.get("type") not in {"READS", "WRITES"}:
            continue
        dst = program_nodes.get(str(e.get("dst") or ""))
        name = _name_from_node(dst)
        if not name:
            continue
        if e.get("type") == "READS":
            reads.add(name)
        else:
            writes.add(name)
    row = program_nodes.get(target_node)
    if row and row.get("type") == "Array":
        name = _name_from_node(row)
        if name:
            reads.add(name)
            writes.add(name)
    return reads, writes


def _loop_line_contains(loop_props: Dict[str, Any], node_props: Dict[str, Any]) -> bool:
    if loop_props.get("file_rel") != node_props.get("file_rel"):
        return False
    if loop_props.get("function") != node_props.get("function"):
        return False
    try:
        start = int(loop_props.get("line_start") or 0)
        end = int(loop_props.get("line_end") or start)
        line = int(node_props.get("line") or node_props.get("line_start") or 0)
    except Exception:
        return False
    return start <= line <= end


def _loop_dataflow_signatures(program_nodes: Dict[str, Dict[str, Any]], program_edges: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    loops = [row for row in program_nodes.values() if row.get("type") == "Loop"]
    accesses_by_scope: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    calls_by_scope: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in program_nodes.values():
        if row.get("type") == "ArrayAccess":
            p = _props(row)
            accesses_by_scope[(str(p.get("file_rel") or ""), str(p.get("function") or ""))].append(row)
        elif row.get("type") == "CallSite":
            p = _props(row)
            calls_by_scope[(str(p.get("file_rel") or ""), str(p.get("caller") or p.get("function") or ""))].append(row)
    child_counts: Dict[str, int] = defaultdict(int)
    comments_by_function = _function_comment_tokens(program_nodes)
    for e in program_edges:
        if e.get("type") == "LOOP_NESTED_IN":
            child_counts[str(e.get("src") or "")] += 1

    sigs: List[Dict[str, Any]] = []
    for loop in loops:
        lp = _props(loop)
        reads, writes = _arrays_for_target(loop["node_id"], program_nodes, program_edges)
        scope = (str(lp.get("file_rel") or ""), str(lp.get("function") or ""))
        contained_accesses = [a for a in accesses_by_scope.get(scope, []) if _loop_line_contains(lp, _props(a))]
        contained_calls = [c for c in calls_by_scope.get(scope, []) if _loop_line_contains(lp, _props(c))]
        access_expr_tokens: Set[str] = set()
        access_modes: Set[str] = set()
        for a in contained_accesses:
            ap = _props(a)
            access_expr_tokens |= _tokens(ap.get("expr") or "")
            mode = str(ap.get("access_mode") or "")
            if mode:
                access_modes.add(mode)
            arr = str(ap.get("array_name") or "")
            if arr and mode == "write":
                writes.add(arr)
            elif arr:
                reads.add(arr)
        call_tokens = {str(_props(c).get("callee") or "").lower() for c in contained_calls if str(_props(c).get("callee") or "")}
        reduction_like = bool(reads & writes)
        kernel_id = str(lp.get("kernel_id") or "")
        file_rel = str(lp.get("file_rel") or "")
        description_tokens = set(comments_by_function.get((kernel_id, file_rel, str(lp.get("function") or "")), set()))
        sigs.append({
            "node_id": loop["node_id"],
            "kernel_id": kernel_id,
            "function": str(lp.get("function") or ""),
            "label": str(lp.get("label") or lp.get("loop_key") or ""),
            "loop_kind": str(lp.get("kind") or ""),
            "loop_depth": lp.get("depth"),
            "nested_loop_count": int(child_counts.get(loop["node_id"], 0)),
            "tripcount_tokens": _tokens(lp.get("tripcount_expr") or ""),
            "read_arrays": reads,
            "write_arrays": writes,
            "access_expr_tokens": access_expr_tokens,
            "access_modes": access_modes,
            "call_tokens": call_tokens,
            "reduction_like": reduction_like,
            "description_tokens": description_tokens,
            "text_tokens": _tokens({
                "function": lp.get("function"),
                "label": lp.get("label") or lp.get("loop_key"),
                "kind": lp.get("kind"),
                "tripcount": lp.get("tripcount_expr"),
                "reads": sorted(reads),
                "writes": sorted(writes),
                "calls": sorted(call_tokens),
                "description": sorted(description_tokens),
            }),
        })
    return sigs


# Location and identity of the target node; they say which kernel a slot is in,
# not what the slot looks like.
_TEXT_EXCLUDED_PROPS = frozenset({
    "kernel_id",
    "file_rel",
    "path",
    "parser",
    "line",
    "line_start",
    "line_end",
    "brace_line",
    "body_begin_line",
})


def _signature(
    slot: Dict[str, Any],
    program_nodes: Dict[str, Dict[str, Any]],
    program_edges: List[Dict[str, Any]],
) -> Dict[str, Any]:
    p = _props(slot)
    target = str(p.get("target_node") or "")
    target_row = program_nodes.get(target)
    tp = _props(target_row)
    reads, writes = _arrays_for_target(target, program_nodes, program_edges)
    families = set(
        str(x).lower()
        for x in p.get("positive_mechanism_families", p.get("allowed_families", [])) or []
        if str(x)
    )
    q = p.get("qor_summary") or {}
    return {
        "slot_id": slot["node_id"],
        "kernel_id": str(p.get("kernel_id") or tp.get("kernel_id") or ""),
        "target_node": target,
        "target_type": str(p.get("target_type") or (target_row or {}).get("type") or ""),
        "slot_kind": str(p.get("slot_kind") or ""),
        "function": str(tp.get("function") or tp.get("name") or ""),
        "label": str(tp.get("label") or tp.get("loop_key") or ""),
        "loop_kind": str(tp.get("kind") or ""),
        "loop_depth": tp.get("depth"),
        "tripcount_tokens": _tokens(tp.get("tripcount_expr") or ""),
        "read_arrays": reads,
        "write_arrays": writes,
        "families": families,
        "best_speedup": q.get("best_speedup"),
        "mean_speedup": q.get("mean_speedup"),
        "improved_count": q.get("n_latency_improved"),
        "text_tokens": _tokens({
            "target_type": p.get("target_type"),
            "slot_kind": p.get("slot_kind"),
            "target": {k: v for k, v in tp.items() if k not in _TEXT_EXCLUDED_PROPS},
            "families": sorted(families),
        }),
    }


def _structural_similarity(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    parts = [
        1.0 if a["target_type"] == b["target_type"] else 0.0,
        1.0 if a["slot_kind"] == b["slot_kind"] else 0.0,
        1.0 if a["loop_kind"] and a["loop_kind"] == b["loop_kind"] else 0.5,
        _num_sim(a.get("loop_depth"), b.get("loop_depth")),
        _jaccard(a.get("tripcount_tokens", set()), b.get("tripcount_tokens", set())),
    ]
    return float(_weighted_mean((1.0, part) for part in parts))


def _access_similarity(a: Dict[str, Any], b: Dict[str, Any]) -> Optional[float]:
    read = _jaccard(a.get("read_arrays", set()), b.get("read_arrays", set()))
    write = _jaccard(a.get("write_arrays", set()), b.get("write_arrays", set()))
    if read is None and write is None:
        # Neither side touches an array: the read/write role agreement below
        # would otherwise report two access-free targets as identical.
        return None
    rw_role = 1.0 if bool(a.get("write_arrays")) == bool(b.get("write_arrays")) else 0.4
    return _weighted_mean([(0.45, read), (0.45, write), (0.10, rw_role)])


def _family_similarity(a: Dict[str, Any], b: Dict[str, Any]) -> Optional[float]:
    """Mechanism-family overlap is a weak compatibility feature, not closure copying."""
    return _jaccard(a.get("families", set()), b.get("families", set()))


def _text_similarity(a: Dict[str, Any], b: Dict[str, Any]) -> Optional[float]:
    return _jaccard(a.get("text_tokens", set()), b.get("text_tokens", set()))


def _slot_context_similarity(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Optional[float]]:
    """Component scores are None when neither side carries that kind of evidence."""
    structural = _structural_similarity(a, b)
    access = _access_similarity(a, b)
    family = _family_similarity(a, b)
    text = _text_similarity(a, b)
    weighted = [(0.50, structural), (0.35, access), (0.10, family), (0.05, text)]
    return {
        "score": float(_weighted_mean(weighted) or 0.0),
        "evidence_weight": float(sum(weight for weight, value in weighted if value is not None)),
        "structural_similarity": structural,
        "access_similarity": access,
        "family_similarity": family,
        "text_similarity": text,
    }


def _loop_nest_similarity(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    parts = [
        1.0 if a.get("loop_kind") and a.get("loop_kind") == b.get("loop_kind") else 0.5,
        _num_sim(a.get("loop_depth"), b.get("loop_depth")),
        _num_sim(a.get("nested_loop_count"), b.get("nested_loop_count")),
        _jaccard(a.get("tripcount_tokens", set()), b.get("tripcount_tokens", set())),
    ]
    return float(_weighted_mean((1.0, part) for part in parts))


def _code_dataflow_similarity(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Optional[float]]:
    """Component scores are None when neither side carries that kind of evidence."""
    loop_nest = _loop_nest_similarity(a, b)
    array_rw = _access_similarity(a, b)
    access_expr = _jaccard(a.get("access_expr_tokens", set()), b.get("access_expr_tokens", set()))
    call_context = _jaccard(a.get("call_tokens", set()), b.get("call_tokens", set()))
    reduction = 1.0 if bool(a.get("reduction_like")) == bool(b.get("reduction_like")) else 0.0
    functional_description = _jaccard(a.get("description_tokens", set()), b.get("description_tokens", set()))
    text = _text_similarity(a, b)
    weighted = [
        (0.24, loop_nest),
        (0.30, array_rw),
        (0.20, access_expr),
        (0.14, call_context),
        (0.08, reduction),
        (0.04, functional_description),
    ]
    return {
        "score": float(_weighted_mean(weighted) or 0.0),
        "evidence_weight": float(sum(weight for weight, value in weighted if value is not None)),
        "loop_nest_similarity": loop_nest,
        "array_rw_similarity": array_rw,
        "access_expr_similarity": access_expr,
        "call_context_similarity": call_context,
        "reduction_pattern_similarity": reduction,
        "functional_description_similarity": functional_description,
        "text_similarity": text,
    }


def _write_coverage_report(kg_dir: Path, program_nodes: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    by_kernel: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in program_nodes.values():
        p = _props(row)
        kid = str(p.get("kernel_id") or "")
        if kid:
            by_kernel[kid][str(row.get("type") or "")] += 1

    run_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    qor_counts: Dict[str, int] = defaultdict(int)
    for row in load_jsonl(kg_dir / "run_nodes.jsonl"):
        p = _props(row)
        kid = str(p.get("kernel_id") or "")
        if not kid:
            continue
        if row.get("type") == "Run":
            run_counts[kid][str(p.get("run_kind") or "")] += 1
        elif row.get("type") == "QoRDelta":
            qor_counts[kid] += 1

    rows: List[Dict[str, Any]] = []
    for kid in sorted(by_kernel):
        c = by_kernel[kid]
        rows.append({
            "kernel_id": kid,
            "has_ast_code_graph": bool(c.get("Function") and c.get("Loop") and c.get("AstNode")),
            "has_array_access_flow": bool(c.get("ArrayAccess")),
            "n_functions": int(c.get("Function", 0)),
            "n_loops": int(c.get("Loop", 0)),
            "n_array_accesses": int(c.get("ArrayAccess", 0)),
            "n_ast_nodes": int(c.get("AstNode", 0)),
            "n_baseline_runs": int(run_counts[kid].get("baseline", 0)),
            "n_dsepoint_runs": int(run_counts[kid].get("dsepoint", 0)),
            "n_qor_deltas": int(qor_counts.get(kid, 0)),
        })
    summary = {
        "n_kernels": len(rows),
        "n_with_ast_code_graph": sum(1 for r in rows if r["has_ast_code_graph"]),
        "n_with_array_access_flow": sum(1 for r in rows if r["has_array_access_flow"]),
        "n_with_baseline_run": sum(1 for r in rows if r["n_baseline_runs"] > 0),
        "n_with_dsepoint_runs": sum(1 for r in rows if r["n_dsepoint_runs"] > 0),
        "n_with_qor_deltas": sum(1 for r in rows if r["n_qor_deltas"] > 0),
        "kernels_without_array_access_flow": [r["kernel_id"] for r in rows if not r["has_array_access_flow"]],
        "kernels_without_qor": [r["kernel_id"] for r in rows if r["n_qor_deltas"] == 0],
    }
    report = {"summary": summary, "kernels": rows}
    (kg_dir / "kg_coverage_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    lines = [
        "HLS-KG coverage report",
        f"kernels: {summary['n_kernels']}",
        f"AST code graph: {summary['n_with_ast_code_graph']}/{summary['n_kernels']}",
        f"array access flow: {summary['n_with_array_access_flow']}/{summary['n_kernels']}",
        f"baseline runs: {summary['n_with_baseline_run']}/{summary['n_kernels']}",
        f"DSE/QoR evidence: {summary['n_with_qor_deltas']}/{summary['n_kernels']}",
        "",
        "Kernels without array access flow:",
        *[f"- {x}" for x in summary["kernels_without_array_access_flow"]],
        "",
        "Kernels without QoR evidence:",
        *[f"- {x}" for x in summary["kernels_without_qor"]],
    ]
    (kg_dir / "kg_coverage_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def _candidate_pairs(signatures: List[Dict[str, Any]]) -> Iterable[Tuple[int, int]]:
    by_type: Dict[str, List[int]] = defaultdict(list)
    by_family: Dict[str, List[int]] = defaultdict(list)
    for i, sig in enumerate(signatures):
        by_type[str(sig.get("target_type") or "")].append(i)
        for fam in sig.get("families", set()) or {"__none__"}:
            by_family[str(fam)].append(i)
    pairs: Set[Tuple[int, int]] = set()
    for bucket in list(by_type.values()) + list(by_family.values()):
        for pos, i in enumerate(bucket):
            for j in bucket[pos + 1:]:
                if i == j:
                    continue
                a, b = (i, j) if i < j else (j, i)
                pairs.add((a, b))
    return sorted(pairs)


def _loop_candidate_pairs(signatures: List[Dict[str, Any]]) -> Iterable[Tuple[int, int]]:
    buckets: Dict[str, List[int]] = defaultdict(list)
    for i, sig in enumerate(signatures):
        buckets[f"type:{sig.get('loop_kind')}"].append(i)
        buckets[f"depth:{sig.get('loop_depth')}:{sig.get('loop_kind')}"].append(i)
        for arr in sorted(set(sig.get("read_arrays", set())) | set(sig.get("write_arrays", set()))):
            buckets[f"arr:{arr.lower()}"].append(i)
        for call in sorted(sig.get("call_tokens", set())):
            buckets[f"call:{call}"].append(i)
    pairs: Set[Tuple[int, int]] = set()
    for bucket in buckets.values():
        if len(bucket) > 300:
            continue
        for pos, i in enumerate(bucket):
            for j in bucket[pos + 1:]:
                a, b = (i, j) if i < j else (j, i)
                pairs.add((a, b))
    return sorted(pairs)


def build_similarity_kg(kg_dir: Path, *, top_k: int = 8, threshold: float = 0.58) -> Dict[str, int]:
    out = Path(kg_dir)
    program_nodes = {r["node_id"]: r for r in load_jsonl(out / "program_nodes.jsonl")}
    program_edges = load_jsonl(out / "program_edges.jsonl")
    slot_nodes = [r for r in load_jsonl(out / "slot_nodes.jsonl") if r.get("type") == "InsertionSlot"]
    signatures = [_signature(row, program_nodes, program_edges) for row in slot_nodes]
    loop_signatures_all = _loop_dataflow_signatures(program_nodes, program_edges)
    coverage_summary = _write_coverage_report(out, program_nodes)
    slot_target_loops = {
        str(sig.get("target_node") or "")
        for sig in signatures
        if str(sig.get("target_type") or "") == "Loop" and str(sig.get("target_node") or "")
    }
    loop_signatures = [sig for sig in loop_signatures_all if sig["node_id"] in slot_target_loops]

    neighbors: Dict[int, List[Tuple[int, Dict[str, Optional[float]]]]] = defaultdict(list)
    for i, j in _candidate_pairs(signatures):
        a = signatures[i]
        b = signatures[j]
        if not a["kernel_id"] or not b["kernel_id"]:
            continue
        sim = _slot_context_similarity(a, b)
        if sim["score"] < threshold:
            continue
        neighbors[i].append((j, sim))
        neighbors[j].append((i, sim))

    edges: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for i, rows in neighbors.items():
        rows = sorted(rows, key=lambda item: (-item[1]["score"], signatures[item[0]]["slot_id"]))[:top_k]
        for j, sim in rows:
            src = signatures[i]["slot_id"]
            dst = signatures[j]["slot_id"]
            props = {
                **sim,
                        "method": "slot_context_ast_access_pragma_context",
                "edge_role": "retrieval_similarity",
                "source_kernel_id": signatures[i]["kernel_id"],
                "target_kernel_id": signatures[j]["kernel_id"],
                "source_target_type": signatures[i]["target_type"],
                "target_target_type": signatures[j]["target_type"],
                "shared_families": sorted(set(signatures[i].get("families", set())) & set(signatures[j].get("families", set()))),
            }
            edges[(src, dst, "SLOT_CONTEXT_SIMILAR_TO")] = _edge(
                src,
                dst,
                "SLOT_CONTEXT_SIMILAR_TO",
                props,
                {"source": "kg_similarity_builder", "method": "pairwise_slot_signature"},
            )

    loop_neighbors: Dict[int, List[Tuple[int, Dict[str, Optional[float]]]]] = defaultdict(list)
    code_dataflow_threshold = max(0.50, threshold - 0.06)
    for i, j in _loop_candidate_pairs(loop_signatures):
        a = loop_signatures[i]
        b = loop_signatures[j]
        if not a["kernel_id"] or not b["kernel_id"]:
            continue
        sim = _code_dataflow_similarity(a, b)
        if sim["score"] < code_dataflow_threshold:
            continue
        loop_neighbors[i].append((j, sim))
        loop_neighbors[j].append((i, sim))

    for i, rows in loop_neighbors.items():
        rows = sorted(rows, key=lambda item: (-item[1]["score"], loop_signatures[item[0]]["node_id"]))[:top_k]
        for j, sim in rows:
            src = loop_signatures[i]["node_id"]
            dst = loop_signatures[j]["node_id"]
            props = {
                **sim,
                "method": "ast_derived_access_flow",
                "edge_role": "retrieval_similarity",
                "source_kernel_id": loop_signatures[i]["kernel_id"],
                "target_kernel_id": loop_signatures[j]["kernel_id"],
                "source_loop": loop_signatures[i]["label"],
                "target_loop": loop_signatures[j]["label"],
                "shared_read_arrays": sorted(set(loop_signatures[i].get("read_arrays", set())) & set(loop_signatures[j].get("read_arrays", set()))),
                "shared_write_arrays": sorted(set(loop_signatures[i].get("write_arrays", set())) & set(loop_signatures[j].get("write_arrays", set()))),
            }
            edges[(src, dst, "CODE_DATAFLOW_SIMILAR_TO")] = _edge(
                src,
                dst,
                "CODE_DATAFLOW_SIMILAR_TO",
                props,
                {"source": "kg_similarity_builder", "method": "pairwise_loop_access_flow_signature"},
            )

    write_jsonl(out / "similarity_edges.jsonl", edges.values())
    (out / "similarity_index.json").write_text(
        json.dumps(
            {
                "n_signatures": len(signatures),
                "n_loop_signatures": len(loop_signatures_all),
                "n_slot_target_loop_signatures": len(loop_signatures),
                "n_edges": len(edges),
                "top_k": top_k,
                "threshold": threshold,
                "slot_context_method": "slot_context_ast_access_pragma_context",
                "code_dataflow_method": "ast_derived_access_flow",
                "uses_functional_description_tokens": True,
                "coverage_report_json": "kg_coverage_report.json",
                "coverage_report_txt": "kg_coverage_report.txt",
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    meta_path = out / "kg_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta.update({
        "has_similarity_graph": True,
        "similarity_graph": {
            "n_edges": len(edges),
            "n_signatures": len(signatures),
            "n_loop_signatures": len(loop_signatures_all),
            "n_slot_target_loop_signatures": len(loop_signatures),
            "top_k": top_k,
            "threshold": threshold,
            "slot_context_method": "slot_context_ast_access_pragma_context",
            "code_dataflow_method": "ast_derived_access_flow",
            "uses_functional_description_tokens": True,
            "coverage": coverage_summary,
        },
    })
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    return {
        "n_signatures": len(signatures),
        "n_loop_signatures": len(loop_signatures_all),
        "n_slot_target_loop_signatures": len(loop_signatures),
        "n_edges": len(edges),
        "top_k": top_k,
        "threshold": threshold,
    }
