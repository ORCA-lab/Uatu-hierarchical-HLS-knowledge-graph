"""Loop-nest retrieval units: a second retrieval channel over the evidence graph.

Graph organization.  The document-level graph stores a design point as one node
with directives hanging off program nodes.  This module adds a finer unit: one
node per (design point, loop nest) holding everything that design point did to
that nest -- the loop directives of every loop in the nest, the partitions of the
arrays the nest accesses, the nest's effective replication and the design's own
report rows for those loops -- linked to the nest's structure signature.  Units
are built for every kernel in the graph (``build_nest_units``).

Retrieval.  The query is the target's own heavy loop nests (static loop work from
the program layer).  Units are scored by structural similarity of the nests
(identifier free), never by QoR.  Two selection rules:

* ``similarity``: the k most similar units per target nest (R1);
* ``coverage``: greedy decision coverage -- each pick maximises similarity x the
  number of the target nest's loops / arrays it says something new about (R2).

Rendering.  Retrieved units are rendered per target nest with their historical
directives as written (absolute values), each historical loop aligned to a target
loop line, and the unit's relation to the target (same kernel / same-origin
variant / other kernel, from kg_variant).  The planner places the block in the
prompt; it is evidence, never filled in for the model.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

from .kg_aligned import _ARRAY_FAMILIES, _LOOP_FAMILIES
from .kg_structure import StructureIndex, loop_similarity
from .kg_witness import _dead_code, canonical_pragma, nest_replication

NEST_EVIDENCE_MARKER = "HLS_KG_NEST_EVIDENCE:"
_MIN_SIMILARITY = 0.5
_MAX_REPORT_ROWS = 3


# ---------------------------------------------------------------------------
# nest geometry
# ---------------------------------------------------------------------------

def nest_root(index: StructureIndex, node: str) -> str:
    while index.signatures[node].parent:
        node = index.signatures[node].parent
    return node


def nest_loops(index: StructureIndex, root: str) -> List[str]:
    out, stack = [], [root]
    while stack:
        node = stack.pop()
        out.append(node)
        stack.extend(c for c in index.signatures[node].children if c in index.signatures)
    return sorted(out, key=lambda n: (index.signatures[n].line_start, n))


def main_path(index: StructureIndex, root: str) -> List[str]:
    """Outermost-to-innermost path following the child with the most body executions."""
    path, node = [root], root
    while True:
        children = [c for c in index.signatures[node].children if c in index.signatures]
        if not children:
            return path
        node = max(children, key=lambda c: (index.signatures[c].body_iterations, -index.signatures[c].line_start))
        path.append(node)


def nest_work(index: StructureIndex, root: str) -> float:
    return sum(index.signatures[n].body_iterations for n in nest_loops(index, root))


def nest_similarity(index: StructureIndex, target_root: str, source_root: str) -> float:
    """Mean loop similarity along the two main paths, scaled by the depth overlap."""
    a, b = main_path(index, target_root), main_path(index, source_root)
    shared = min(len(a), len(b))
    scores = [loop_similarity(index.signatures[a[i]], index.signatures[b[i]])["score"] for i in range(shared)]
    return float(sum(scores) / max(len(a), len(b)))


def align_loops(index: StructureIndex, target_root: str, source_root: str, same_program: bool) -> Dict[str, str]:
    """Source loop -> target loop.  Identity for the same nest; otherwise by depth, best structural match."""
    if same_program and target_root == source_root:
        return {n: n for n in nest_loops(index, source_root)}
    target = nest_loops(index, target_root)
    out = {}
    for node in nest_loops(index, source_root):
        sig = index.signatures[node]
        same_depth = [t for t in target if index.signatures[t].depth == sig.depth]
        if same_depth:
            out[node] = max(same_depth, key=lambda t: (loop_similarity(sig, index.signatures[t])["score"], -index.signatures[t].line_start))
    return out


def target_nests(index: StructureIndex, kernel: str, *, min_share: float = 0.10, limit: int = 3) -> List[str]:
    """The target's heavy nests: roots holding >= ``min_share`` of the static loop work, heaviest first."""
    roots = [n for n in index.loops_by_kernel.get(kernel, []) if not index.signatures[n].parent]
    live = [n for n in roots if index.signatures[n].reachable_from_top]
    roots = live or roots
    work = {n: nest_work(index, n) for n in roots}
    total = sum(work.values())
    if total <= 0:
        return []
    heavy = [n for n in roots if work[n] / total >= min_share]
    return sorted(heavy, key=lambda n: (-work[n], index.signatures[n].line_start))[:limit]


# ---------------------------------------------------------------------------
# building the units (graph organization)
# ---------------------------------------------------------------------------

def build_nest_units(store: Dict[str, Any], index: StructureIndex) -> Dict[str, Any]:
    """``{"units": {unit_id: unit}, "by_root": {nest root: [unit ids]}}`` for every design point."""
    units: Dict[str, Dict[str, Any]] = {}
    by_root: Dict[str, List[str]] = {}
    for parent_id, point in sorted(store["design_points"].items()):
        kernel = point["kernel_id"]
        trusted, dead_functions = _dead_code(store, index, kernel)
        loop_rows: Dict[str, Dict[str, Dict[str, Any]]] = {}
        array_rows: Dict[Tuple[str, Any], Dict[str, Any]] = {}
        for row in store["directives"].get(parent_id, []):
            family = row["family"]
            if family not in _LOOP_FAMILIES | _ARRAY_FAMILIES or row["function"] in dead_functions:
                continue
            if family == "unroll" and row["params"].get("factor") == 1:
                continue  # the default
            if family in _LOOP_FAMILIES:
                node = row["owner_node"]
                if row["owner_type"] != "Loop" or node not in index.signatures:
                    continue
                if trusted and not index.signatures[node].reachable_from_top:
                    continue  # code the top function never calls
                loop_rows.setdefault(node, {})[family] = row  # later pragma = the DSE choice
            elif row["array"]:
                array_rows[(row["array"], row["params"].get("dim"))] = row
        roots = sorted({nest_root(index, n) for n in loop_rows} | {
            nest_root(index, n)
            for n in index.loops_by_kernel.get(kernel, [])
            if any(a in {k[0] for k in array_rows} for a in index.loop_arrays.get(n, []))
            and (not trusted or index.signatures[n].reachable_from_top)
        })
        for root in roots:
            loops = nest_loops(index, root)
            accessed = {a for n in loops for a in index.loop_arrays.get(n, [])}
            loop_entries, loop_values = [], {}
            for node in loops:
                rows = loop_rows.get(node) or {}
                pragmas = [p for p in (canonical_pragma(r) for r in rows.values()) if p]
                if pragmas:
                    sig = index.signatures[node]
                    loop_entries.append({"loop": node, "depth": sig.depth, "line": sig.line_start, "trip": sig.trip, "pragmas": pragmas})
                for family, row in rows.items():
                    if family == "unroll" and not row["params"].get("off"):
                        loop_values.setdefault(node, {})["unroll"] = int(row["params"].get("factor") or 0) or "full"
                    elif family == "pipeline" and not row["params"].get("off"):
                        loop_values.setdefault(node, {})["pipeline"] = True
            array_entries = [
                {"array": name, "pragma": canonical_pragma(row)}
                for (name, _), row in sorted(array_rows.items(), key=lambda kv: (kv[0][0], str(kv[0][1])))
                if name in accessed and canonical_pragma(row)
            ]
            if not loop_entries and not array_entries:
                continue
            nest = set(loops)
            report = [
                {k: v for k, v in r.items() if k in {"name", "latency", "achieved_ii", "interval", "trip_count", "pipelined"} and v is not None}
                for r in point["report_rows"] if nest & set(r["loops"])
            ][:_MAX_REPORT_ROWS]
            unit_id = f"{parent_id}@{root}"
            units[unit_id] = {
                "unit_id": unit_id,
                "design_point": parent_id,
                "kernel_id": kernel,
                "root": root,
                "loops": loop_entries,
                "arrays": array_entries,
                "replication": nest_replication(index, kernel, loop_values).get(root),
                "report": report,
                "paired_latency": {"baseline": point["baseline_latency"], "design": point["design_latency"]},
            }
            by_root.setdefault(root, []).append(unit_id)
    return {"schema": "kg_nest_units_v1", "units": units, "by_root": by_root}


# ---------------------------------------------------------------------------
# retrieval
# ---------------------------------------------------------------------------

def _decision_keys(index: StructureIndex, unit: Dict[str, Any], alignment: Dict[str, str], same_program: bool) -> Set[Tuple[str, ...]]:
    """What the unit says about the target nest: (target loop, family) and, same program, (array,)."""
    keys: Set[Tuple[str, ...]] = set()
    for entry in unit["loops"]:
        target = alignment.get(entry["loop"])
        if target:
            for pragma in entry["pragmas"]:
                keys.add((target, pragma.split()[2].lower()))
    if same_program:
        keys.update(("array", a["array"]) for a in unit["arrays"])
    return keys


def _signature(unit: Dict[str, Any]) -> Tuple:
    return (tuple((e["depth"], tuple(e["pragmas"])) for e in unit["loops"]), tuple(a["pragma"] for a in unit["arrays"]))


def retrieve_nest_units(
    units: Dict[str, Any],
    index: StructureIndex,
    target_kernel: str,
    *,
    mode: str = "similarity",
    per_nest: int = 3,
    relation_of=None,
    excluded_kernels: Sequence[str] = (),
) -> List[Dict[str, Any]]:
    """Per target nest, the retrieved units with their similarity and alignment."""
    excluded = set(excluded_kernels)
    out = []
    for target_root in target_nests(index, target_kernel):
        candidates = []
        for root, unit_ids in units["by_root"].items():
            kernel = index.signatures[root].kernel_id
            if kernel in excluded:
                continue
            score = nest_similarity(index, target_root, root)
            if score < _MIN_SIMILARITY:
                continue
            for unit_id in unit_ids:
                candidates.append((score, unit_id))
        candidates.sort(key=lambda item: (-item[0], item[1]))
        chosen: List[Tuple[float, str, Dict[str, str]]] = []
        seen_signatures: Set[Tuple] = set()
        covered: Set[Tuple[str, ...]] = set()
        pool = []
        for score, unit_id in candidates:
            unit = units["units"][unit_id]
            same = unit["kernel_id"] == target_kernel
            alignment = align_loops(index, target_root, unit["root"], same)
            sig = (same, _signature(unit))
            if sig in seen_signatures:
                continue  # an identical treatment is already in the pool
            seen_signatures.add(sig)
            pool.append((score, unit_id, alignment, _decision_keys(index, unit, alignment, same)))
        if mode == "coverage":
            remaining = list(pool)
            while remaining and len(chosen) < per_nest:
                best = min(remaining, key=lambda item: (-item[0] * len(item[3] - covered), -item[0], item[1]))
                if not best[3] - covered and chosen:
                    break  # nothing new to say about this nest
                remaining.remove(best)
                covered |= best[3]
                chosen.append((best[0], best[1], best[2]))
        else:
            raise ValueError(f"unknown nest retrieval mode: {mode}")
        out.append({"target_root": target_root, "units": chosen})
    return out


def render_nest_evidence(
    retrieved: List[Dict[str, Any]],
    units: Dict[str, Any],
    index: StructureIndex,
    target_kernel: str,
    relation_of=None,
) -> Dict[str, Any]:
    """Prompt block for the retrieved units (absolute values, historical text as written)."""
    def loop_name(node: str) -> str:
        sig = index.signatures[node]
        return f"{sig.label + ' ' if sig.label else ''}loop at {Path(sig.file_rel).name}:{sig.line_start}"

    nests = []
    for item in retrieved:
        root = item["target_root"]
        path = main_path(index, root)
        trips = "x".join(str(index.signatures[n].trip or "?") for n in path)
        entries = []
        for score, unit_id, alignment in item["units"]:
            unit = units["units"][unit_id]
            same = unit["kernel_id"] == target_kernel
            relation = "same kernel" if same else "other kernel"
            entries.append({
                "retrieved_from": unit["design_point"],
                "relation_to_target": relation,
                "nest_structure_similarity": round(score, 3),
                "historical_nest": loop_name(unit["root"]),
                "loops": [
                    {
                        "historical_loop": f"line {e['line']} (depth {e['depth']}, trip {e['trip'] if e['trip'] else 'unknown'})",
                        **({"aligned_target_loop": loop_name(alignment[e["loop"]])} if alignment.get(e["loop"]) else {}),
                        "pragmas": e["pragmas"],
                    }
                    for e in unit["loops"]
                ],
                **({"arrays_of_this_nest": [a["pragma"] for a in unit["arrays"]]} if unit["arrays"] else {}),
                **({"nest_effective_replication": unit["replication"]} if unit["replication"] else {}),
                **({"historical_report_rows": unit["report"]} if unit["report"] else {}),
                "design_latency": unit["paired_latency"],
            })
        nests.append({
            "target_nest": f"{loop_name(root)} (depth {len(path)}, trip counts {trips})",
            "retrieved": entries,
        })
    return {
        "what": (
            "Second retrieval channel: for each heavy loop nest of this kernel, the evidence graph's loop-nest "
            "units most similar in structure (identifier-free), i.e. how verified design points treated nests "
            "shaped like it. Pragmas are as written in those designs; aligned_target_loop is the structural "
            "match in this kernel. Effective replication = largest product of UNROLL factors along a loop path, "
            "loops below a PIPELINE counted fully unrolled."
        ),
        "nests": nests,
    }


def attach_nest_evidence(context: str, block: Dict[str, Any]) -> str:
    """Append the block to the rendered retrieval context as one marked line."""
    if not block.get("nests") or not any(n["retrieved"] for n in block["nests"]):
        return context
    return context + "\n" + NEST_EVIDENCE_MARKER + " " + json.dumps(block, ensure_ascii=False, sort_keys=False)
