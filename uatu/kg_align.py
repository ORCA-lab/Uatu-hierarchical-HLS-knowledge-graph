from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _props(row: Dict[str, Any]) -> Dict[str, Any]:
    return row.get("properties") or {}


def load_program_lookup(kg_dir: str | Path) -> Dict[str, Any]:
    nodes = load_jsonl(Path(kg_dir) / "program_nodes.jsonl")
    lookup: Dict[str, Any] = {
        "nodes": {r["node_id"]: r for r in nodes},
        "functions": {},
        "loops_by_label": {},
        "loops_by_line": {},
        "arrays": {},
    }
    for row in nodes:
        p = _props(row)
        kid = p.get("kernel_id")
        if not kid:
            continue
        if row.get("type") == "Function":
            lookup["functions"].setdefault(kid, {})[p.get("name")] = row
        elif row.get("type") == "Loop":
            label = str(p.get("label") or "")
            func = str(p.get("function") or "")
            lookup["loops_by_label"].setdefault(kid, {}).setdefault(label, []).append(row)
            lookup["loops_by_label"].setdefault(kid, {}).setdefault(f"{func}/{label}", []).append(row)
            lookup["loops_by_line"].setdefault(kid, {})[p.get("line_start")] = row
        elif row.get("type") == "Array":
            name = str(p.get("name") or "")
            func = str(p.get("function") or "")
            lookup["arrays"].setdefault(kid, {}).setdefault(name, []).append(row)
            lookup["arrays"].setdefault(kid, {}).setdefault(f"{func}/{name}", []).append(row)
    for kid, by_label in list(lookup["loops_by_label"].items()):
        by_func: Dict[str, List[Dict[str, Any]]] = {}
        for rows in by_label.values():
            for row in rows:
                p = _props(row)
                by_func.setdefault(str(p.get("function") or ""), []).append(row)
        for func, rows in by_func.items():
            uniq = {r["node_id"]: r for r in rows}
            ordered = sorted(uniq.values(), key=lambda r: int(_props(r).get("line_start") or 0))
            for n, row in enumerate(ordered, start=1):
                # HLS templates often name loops by ordinal (loop1, loop2, ...)
                # even when the source only has compiler-generated labels.
                key = f"{func}/loop{n}"
                lookup["loops_by_label"].setdefault(kid, {}).setdefault(key, []).append(row)
    return lookup


def _kernel_base(kernel_id: str) -> str:
    return kernel_id.split("/")[-1].split("__")[0].replace("-", "_")


def _candidate_functions(kernel_id: str, top_func: str, func_name: str) -> List[str]:
    base = _kernel_base(kernel_id)
    ordered = [func_name]
    if func_name:
        ordered.append(f"kernel_{func_name}")
    if func_name == base:
        ordered.extend([f"kernel_{base}", top_func, "main"])
    if func_name == top_func:
        ordered.append("main")
    if base:
        ordered.append(f"kernel_{base}")
    if top_func and top_func not in ordered:
        ordered.append(top_func)
    seen: set[str] = set()
    return [x for x in ordered if x and not (x in seen or seen.add(x))]


def directive_family_from_raw(raw: str, kind: str = "") -> str:
    if kind:
        return str(kind).lower()
    m = re.search(r"\bset_directive_([A-Za-z_][A-Za-z0-9_]*)", raw or "")
    return m.group(1).lower() if m else "unknown"


def align_directive_target(
    *,
    kernel_id: str,
    top_func: str,
    family: str,
    target: str,
    raw: str,
    program_lookup: Dict[str, Any],
) -> Dict[str, Any]:
    funcs = program_lookup.get("functions", {}).get(kernel_id, {})
    loops = program_lookup.get("loops_by_label", {}).get(kernel_id, {})
    arrays = program_lookup.get("arrays", {}).get(kernel_id, {})
    target_s = str(target or "").strip().strip('"')
    family_s = directive_family_from_raw(raw, family)
    parts = [p for p in target_s.split("/") if p]

    # Vitis array directives often encode function and array as separate Tcl
    # arguments. parse_opt_tcl_directives keeps only the final target token, so
    # the target may be just "array_0".
    if family_s in {"array_partition", "array_reshape", "bind_storage", "resource", "dependence"}:
        if target_s in arrays and arrays[target_s]:
            row = arrays[target_s][0]
            return {"status": "aligned", "target_node": row["node_id"], "target_type": "Array", "method": "array_name"}
        for fn in _candidate_functions(kernel_id, top_func, parts[0] if parts else top_func):
            key = f"{fn}/{parts[-1]}" if parts else ""
            if key in arrays and arrays[key]:
                row = arrays[key][0]
                return {"status": "aligned", "target_node": row["node_id"], "target_type": "Array", "method": "array_scope"}

    if len(parts) >= 2:
        func, label = parts[0], parts[-1]
        for fn in _candidate_functions(kernel_id, top_func, func):
            for key in (f"{fn}/{label}", label):
                rows = loops.get(key) or []
                if rows:
                    return {"status": "aligned", "target_node": rows[0]["node_id"], "target_type": "Loop", "method": "function_loop_label"}

    if len(parts) == 1:
        name = parts[0]
        for fn in _candidate_functions(kernel_id, top_func, name):
            if fn in funcs:
                return {"status": "aligned", "target_node": funcs[fn]["node_id"], "target_type": "Function", "method": "function_alias"}
        arr_rows = arrays.get(name) or []
        if arr_rows:
            return {"status": "aligned", "target_node": arr_rows[0]["node_id"], "target_type": "Array", "method": "array_name_fallback"}

    return {
        "status": "unresolved",
        "target_node": "",
        "target_type": "",
        "method": "no_match",
        "reason": f"Could not align target={target_s!r} family={family_s!r}",
    }
