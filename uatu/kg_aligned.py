"""Historical design points rendered against the target's action surface.

For every retrieved design point the prompt gets a compact table built from the
evidence graph instead of only raw chunk text:

* each historical directive with the target slot it lands on (same program:
  the graph's source alignment; another program: the structurally most similar
  target loop), the historical parameter, and the parameter relative to the
  loop's trip count;
* the design point's own per-loop report rows (latency, interval), mapped back
  to baseline source loops, and its resource utilization;
* design points of the same kernel that differ from it by exactly one
  directive, with both latencies.

Every number already exists in the retrieved document or in the history the
graph stores; nothing is ranked by QoR and nothing is filled in for the model.
The planner checks each row against the final slot list and parameter
envelopes (plan_llm_compact._finalize_kg_aligned_configuration).
"""

from __future__ import annotations
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .kg_align import load_jsonl
from .kg_build import _source_line_map
from .kg_structure import StructureIndex

_SECTION = re.compile(r"^## ([A-Z_]+)(?::(.*))?$", re.MULTILINE)
_LOOP_FAMILIES = {"pipeline", "unroll", "loop_flatten"}
_ARRAY_FAMILIES = {"array_partition", "array_reshape"}


def _props(row: Dict[str, Any] | None) -> Dict[str, Any]:
    return dict((row or {}).get("properties") or {})


def _run_to_parent_id(run_id: str) -> str:
    if not run_id.startswith("run::") or "::dsepoint::" not in run_id:
        return ""
    return "dsepoint::" + run_id.removeprefix("run::").replace("::dsepoint::", "::", 1)


def _section(text: str, name: str) -> str:
    sections = list(_SECTION.finditer(text))
    for i, match in enumerate(sections):
        if match.group(1) == name:
            end = sections[i + 1].start() if i + 1 < len(sections) else len(text)
            return text[match.end():end]
    return ""


def directive_parameters(raw: str, family: str) -> Dict[str, Any]:
    """Parameters of one pragma / Tcl directive, as written."""
    text = str(raw)
    params: Dict[str, Any] = {}
    if re.search(r"\boff\b", text, re.IGNORECASE) and family == "pipeline":
        params["off"] = True
    for name, pattern in (
        ("ii", r"(?:^|[\s-])II(?:\s+|\s*=\s*)(\d+)\b"),
        ("factor", r"(?:^|[\s-])factor(?:\s+|\s*=\s*)(\d+)\b"),
        ("dim", r"(?:^|[\s-])dim(?:\s+|\s*=\s*)(\d+)\b"),
    ):
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            params[name] = int(match.group(1))
    kind = re.search(r"(?:^|[\s-])type(?:\s+|\s*=\s*)([A-Za-z]+)\b", text, re.IGNORECASE)
    if kind:
        params["type"] = kind.group(1).lower()
    elif family in _ARRAY_FAMILIES:
        for word in ("cyclic", "block", "complete"):
            if re.search(rf"\b{word}\b", text, re.IGNORECASE):
                params["type"] = word
                break
    return params


def _pragma_text(raw: str) -> str:
    text = str(raw).strip()
    match = re.match(r"^.+?:\d+:\s*(#\s*pragma\s+HLS\s+.*)$", text, re.IGNORECASE)
    return re.sub(r"\s+", " ", (match.group(1) if match else text)).strip()


# ---------------------------------------------------------------------------
# historical report rows
# ---------------------------------------------------------------------------

def _report_rows(report: str) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    """Per-loop rows (instance and loop tables) and the utilization summary of a csynth report."""
    rows: List[Dict[str, Any]] = []
    perf = report.split("== Utilization Estimates")[0]
    for line in perf.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 7 and cells[0].startswith("grp_"):
            try:
                rows.append({"name": cells[1], "latency": int(cells[3]), "interval": int(cells[7]) if len(cells) > 7 and cells[7].isdigit() else None})
            except ValueError:
                pass
        elif len(cells) >= 8 and re.match(r"^[-o+]\s+\S", cells[0]):
            try:
                rows.append({
                    "name": re.sub(r"^[-o+]\s+", "", cells[0]),
                    "latency": int(cells[2]) if cells[2].isdigit() else None,
                    "achieved_ii": int(cells[4]) if cells[4].isdigit() else None,
                    "trip_count": int(cells[6]) if cells[6].isdigit() else None,
                    "pipelined": cells[7],
                })
            except (ValueError, IndexError):
                pass
    utilization: Dict[str, str] = {}
    util = report.split("== Utilization Estimates")[1] if "== Utilization Estimates" in report else ""
    header: List[str] = []
    for line in util.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells and cells[0] == "Name" and not header:
            header = cells
        elif header and cells and cells[0].startswith("Utilization"):
            utilization = {h: v for h, v in zip(header[1:], cells[1:]) if v not in {"", "-"}}
            break
    return rows, utilization


# ---------------------------------------------------------------------------
# building the store
# ---------------------------------------------------------------------------

def build_aligned_evidence_store(
    kg_dir: str | Path,
    corpus_path: str | Path,
    dse_source_root: str | Path,
    baseline_task_root: str | Path,
    index: StructureIndex,
) -> Dict[str, Any]:
    """Everything needed to render aligned evidence, keyed by design point."""
    kg_path = Path(kg_dir)
    nodes = {row["node_id"]: row for row in load_jsonl(kg_path / "program_nodes.jsonl")}
    directives = {row["node_id"]: _props(row) for row in load_jsonl(kg_path / "run_nodes.jsonl") if row.get("type") == "Directive"}
    owner: Dict[str, Tuple[str, str]] = {}
    for edge in load_jsonl(kg_path / "run_edges.jsonl"):
        if edge.get("type") == "APPLIES_TO":
            owner[str(edge["src"])] = (str(edge["dst"]), str(_props(edge).get("target_type") or ""))

    rows_by_parent: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for directive_id, directive in directives.items():
        parent_id = _run_to_parent_id(str(directive.get("run_id") or ""))
        family = str(directive.get("family") or "").lower()
        raw = str(directive.get("raw") or "")
        node_id, node_type = owner.get(directive_id, ("", ""))
        node = _props(nodes.get(node_id))
        rows_by_parent[parent_id].append({
            "family": family,
            "pragma": _pragma_text(raw),
            "params": directive_parameters(raw, family),
            "owner_type": node_type,
            "owner_node": node_id,
            "function": str(node.get("function") or node.get("name") or "") if node_type != "Function" else str(node.get("name") or ""),
            "array": str(node.get("name") or "") if node_type == "Array" else "",
            "loop_line": int(node.get("line_start") or 0) if node_type == "Loop" else None,
            "file": Path(str(node.get("file_rel") or "")).name,
        })

    loops_by_kernel: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in nodes.values():
        if row.get("type") == "Loop":
            p = _props(row)
            loops_by_kernel[p["kernel_id"]].append({
                "node_id": row["node_id"], "file": Path(str(p["file_rel"])).name,
                "line": int(p["line_start"]), "label": str(p.get("label") or ""),
            })

    design_points: Dict[str, Dict[str, Any]] = {}
    for doc in load_jsonl(Path(corpus_path)):
        parent_id = doc["parent_dsepoint_id"]
        kernel = doc["kernel_id"]
        qor = doc.get("paired_qor") or {}
        report_rows, utilization = _report_rows(_section(doc["text"], "DSE_REPORT_RAW"))
        dse_dir = Path(dse_source_root) / kernel / doc["dsepoint_id"]
        base_dir = Path(baseline_task_root) / kernel / "baseline/source"
        line_maps = {}
        for path in dse_dir.rglob("*"):
            if path.is_file():
                line_maps[path.name] = _source_line_map(str(dse_dir), str(base_dir), path.name) if (base_dir / path.name).exists() else {}
        loops = loops_by_kernel.get(kernel, [])
        by_line = {(l["file"], l["line"]): l["node_id"] for l in loops}
        mapped_rows = []
        for report_row in report_rows:
            targets = set()
            for match in re.finditer(r"VITIS_LOOP_(\d+)_\d+", report_row["name"]):
                dse_line = int(match.group(1))
                for file_name, mapping in line_maps.items():
                    node_id = by_line.get((file_name, mapping.get(dse_line, -1)))
                    if node_id:
                        targets.add(node_id)
            for loop in loops:
                if loop["label"] and re.search(rf"(?:^|_){re.escape(loop['label'])}(?:_|$)", report_row["name"]):
                    targets.add(loop["node_id"])
            if targets:
                mapped_rows.append({**report_row, "loops": sorted(targets)})
        design_points[parent_id] = {
            "kernel_id": kernel,
            "speedup": float(qor.get("speedup_vs_baseline") or 0.0),
            "baseline_latency": qor.get("baseline_latency_max"),
            "design_latency": qor.get("dse_latency_max"),
            "utilization_pct": utilization,
            "report_rows": mapped_rows,
        }

    # single-directive neighbours inside one kernel
    def config(parent_id: str) -> Dict[Tuple[str, str, Any], str]:
        out = {}
        for row in rows_by_parent.get(parent_id, []):
            key = (row["family"], row["owner_node"] or row["pragma"], row["params"].get("dim"))
            out[key] = row["pragma"]
        return out

    neighbors: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_kernel: Dict[str, List[str]] = defaultdict(list)
    for parent_id, point in design_points.items():
        by_kernel[point["kernel_id"]].append(parent_id)
    for kernel, parent_ids in by_kernel.items():
        configs = {pid: config(pid) for pid in parent_ids}
        for a in parent_ids:
            for b in parent_ids:
                if a == b:
                    continue
                ca, cb = configs[a], configs[b]
                changed = [key for key in set(ca) | set(cb) if ca.get(key) != cb.get(key)]
                if len(changed) == 1:
                    key = changed[0]
                    neighbors[a].append({
                        "other_design_point": b,
                        "this_directive": ca.get(key),
                        "other_directive": cb.get(key),
                        "this_latency": design_points[a]["design_latency"],
                        "other_latency": design_points[b]["design_latency"],
                    })
    return {
        "schema": "kg_aligned_evidence_v1",
        "directives": dict(rows_by_parent),
        "design_points": design_points,
        "neighbors": dict(neighbors),
    }
