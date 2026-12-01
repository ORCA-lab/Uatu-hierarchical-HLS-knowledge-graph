"""Identifier-free structure of the program layer and of historical configurations.

Two things are derived here, both without reading any QoR:

* a *loop signature* for every baseline loop (nest position, trip counts, how
  the body touches arrays), which says what a loop looks like rather than what
  it is called, and
* a *loop treatment* for every (design point, loop) pair: what the historical
  configuration did to that loop, with parameters expressed relative to the
  loop (an unroll factor as a fraction of the trip count).

They are the inputs of structure-based similarity and of QoR-free evidence
selection.  Everything is computed from the baseline source and the evidence
graph's ``APPLIES_TO`` alignment.
"""

from __future__ import annotations

import ast
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .kg_align import load_jsonl

_DEFAULT_TRIP = 16  # used only to weight work when a bound cannot be resolved


def _props(row: Dict[str, Any] | None) -> Dict[str, Any]:
    return dict((row or {}).get("properties") or {})


# ---------------------------------------------------------------------------
# constant evaluation and loop headers
# ---------------------------------------------------------------------------

_DEFINE = re.compile(r"^\s*#\s*define\s+([A-Za-z_]\w*)\s+(.+?)\s*(?://.*)?$")
_CONST = re.compile(
    r"\b(?:static\s+)?(?:const|constexpr)\s+(?:unsigned\s+|static\s+)?[A-Za-z_][\w:<> ]*?\s+([A-Za-z_]\w*)\s*=\s*([^;{]+);"
)
_ALLOWED_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Add, ast.Sub, ast.Mult, ast.Div,
    ast.FloorDiv, ast.Mod, ast.LShift, ast.RShift, ast.USub, ast.UAdd, ast.Pow,
)


def _eval_int(expr: str, env: Dict[str, int]) -> Optional[int]:
    """Evaluate a C integer constant expression made of literals and known names."""
    text = re.sub(r"/\*.*?\*/", " ", str(expr or ""))
    text = re.sub(r"\(\s*(?:unsigned\s+)?(?:int|long|short|char|size_t|unsigned)\s*\)", " ", text)
    text = re.sub(r"\b(0[xX][0-9a-fA-F]+|\d+)[uUlL]*\b", r"\1", text).strip()
    if not text:
        return None

    def substitute(match: re.Match) -> str:
        name = match.group(0)
        return str(env[name]) if name in env else name

    text = re.sub(r"[A-Za-z_]\w*", substitute, text)
    if re.search(r"[A-Za-z_]", re.sub(r"0[xX][0-9a-fA-F]+", "0", text)):
        return None
    try:
        tree = ast.parse(text.replace("/", "//"), mode="eval")
        if not all(isinstance(node, _ALLOWED_NODES) for node in ast.walk(tree)):
            return None
        value = eval(compile(tree, "<const>", "eval"), {"__builtins__": {}}, {})
    except Exception:
        return None
    return int(value) if isinstance(value, (int, float)) and abs(value) < 1e12 else None


def source_constants(texts: List[str]) -> Dict[str, int]:
    """Integer macros and const definitions of one kernel, resolved to a fixpoint."""
    raw: Dict[str, str] = {}
    for text in texts:
        for line in text.splitlines():
            match = _DEFINE.match(line)
            if match and "(" not in match.group(1):
                raw.setdefault(match.group(1), match.group(2))
        for match in _CONST.finditer(text):
            raw.setdefault(match.group(1), match.group(2))
    env: Dict[str, int] = {}
    for _ in range(6):
        progressed = False
        for name, expr in raw.items():
            if name in env:
                continue
            value = _eval_int(expr, env)
            if value is not None:
                env[name] = value
                progressed = True
        if not progressed:
            break
    return env


def _for_header(lines: List[str], line_start: int) -> Optional[Tuple[str, str, str]]:
    """(init, condition, step) of the ``for`` statement that starts at ``line_start``."""
    text = " ".join(lines[line_start - 1: line_start + 5])
    start = text.find("for")
    while start >= 0 and not re.match(r"for\s*\(", text[start:]):
        start = text.find("for", start + 3)
    if start < 0:
        return None
    open_paren = text.index("(", start)
    depth, parts, current = 0, [], []
    for char in text[open_paren:]:
        if char == "(":
            depth += 1
            if depth == 1:
                continue
        elif char == ")":
            depth -= 1
            if depth == 0:
                parts.append("".join(current))
                break
        if char == ";" and depth == 1:
            parts.append("".join(current))
            current = []
        else:
            current.append(char)
    return (parts[0].strip(), parts[1].strip(), parts[2].strip()) if len(parts) == 3 else None


def _trip_count(header: Optional[Tuple[str, str, str]], env: Dict[str, int]) -> Tuple[Optional[int], str]:
    """Trip count and induction variable of a canonical counted loop, when resolvable."""
    if header is None:
        return None, ""
    init, cond, step = header
    cond_match = re.match(r"^\s*([A-Za-z_]\w*)\s*(<=|>=|<|>|!=)\s*(.+)$", cond)
    if not cond_match:
        return None, ""
    var, op, bound_expr = cond_match.groups()
    init_match = re.search(rf"\b{re.escape(var)}\s*=\s*(.+)$", init)
    start = _eval_int(init_match.group(1), env) if init_match else None
    bound = _eval_int(bound_expr, env)
    if re.search(rf"(\+\+\s*{re.escape(var)}|{re.escape(var)}\s*\+\+)", step):
        stride = 1
    elif re.search(rf"(--\s*{re.escape(var)}|{re.escape(var)}\s*--)", step):
        stride = -1
    else:
        step_match = re.search(rf"{re.escape(var)}\s*(\+|-)=\s*(.+)$", step) or re.search(
            rf"{re.escape(var)}\s*=\s*{re.escape(var)}\s*(\+|-)\s*(.+)$", step
        )
        amount = _eval_int(step_match.group(2), env) if step_match else None
        if not step_match or not amount:
            return None, var
        stride = amount if step_match.group(1) == "+" else -amount
    if start is None or bound is None:
        return None, var
    span = (bound - start) if stride > 0 else (start - bound)
    if op in {"<=", ">="}:
        span += 1
    trips = math.ceil(span / abs(stride)) if span > 0 else 0
    return (trips if trips > 0 else None), var


# ---------------------------------------------------------------------------
# loop signatures
# ---------------------------------------------------------------------------

@dataclass
class LoopSignature:
    node_id: str
    kernel_id: str
    file_rel: str
    function: str
    line_start: int
    line_end: int
    label: str
    depth: int                      # 0 = outermost loop of its nest
    height: int                     # loop levels nested below this one
    n_children: int
    trip: Optional[int]             # resolved trip count, None when data dependent
    inner_iterations: Optional[int]  # product of the trips of all loops nested below (1 for innermost)
    body_iterations: float          # total executions of this loop's body within its nest
    work_share: float               # share of the kernel's static loop work under this loop
    arrays_read: int
    arrays_written: int
    accesses: int
    indexed_by_induction: Optional[float]  # share of direct array accesses indexed by this loop's variable
    reduction_like: bool
    has_call: bool
    body_lines: int
    reachable_from_top: bool
    parent: str = ""
    children: List[str] = field(default_factory=list)

    @property
    def is_innermost(self) -> bool:
        return self.height == 0


def build_loop_signatures(kg_dir: str | Path) -> Dict[str, LoopSignature]:
    """Signature of every baseline loop in the program layer of ``kg_dir``."""
    kg_path = Path(kg_dir)
    nodes = {row["node_id"]: row for row in load_jsonl(kg_path / "program_nodes.jsonl")}
    edges = load_jsonl(kg_path / "program_edges.jsonl")

    files: Dict[Tuple[str, str], List[str]] = {}
    texts_by_kernel: Dict[str, List[str]] = defaultdict(list)
    top_func: Dict[str, str] = {}
    for row in nodes.values():
        props = _props(row)
        if row.get("type") == "SourceFile":
            path = Path(str(props.get("path") or ""))
            text = path.read_text(encoding="utf-8", errors="ignore") if path.is_file() else ""
            files[(props["kernel_id"], props["file_rel"])] = text.splitlines()
            texts_by_kernel[props["kernel_id"]].append(text)
        elif row.get("type") == "Kernel":
            top_func[props["kernel_id"]] = str(props.get("top_func") or "")
    constants = {kernel: source_constants(texts) for kernel, texts in texts_by_kernel.items()}

    # call graph: functions reachable from the top function
    function_of_call: Dict[str, str] = {}
    calls: Dict[Tuple[str, str], set] = defaultdict(set)
    for row in nodes.values():
        if row.get("type") == "CallSite":
            props = _props(row)
            calls[(props["kernel_id"], str(props.get("caller") or ""))].add(str(props.get("callee") or ""))
            function_of_call[row["node_id"]] = str(props.get("caller") or "")
    reachable: Dict[str, set] = {}
    for kernel, top in top_func.items():
        seen, stack = set(), [top]
        while stack:
            name = stack.pop()
            if name in seen:
                continue
            seen.add(name)
            stack.extend(calls.get((kernel, name), ()))
        reachable[kernel] = seen

    loops = {nid: row for nid, row in nodes.items() if row.get("type") == "Loop"}
    parent: Dict[str, str] = {}
    children: Dict[str, List[str]] = defaultdict(list)
    for edge in edges:
        if edge.get("type") != "LOOP_NESTED_IN":
            continue
        a, b = str(edge["src"]), str(edge["dst"])
        if a not in loops or b not in loops:
            continue
        # The edge direction is not uniform across builder versions; the loop
        # with the wider line span is the outer one.
        pa, pb = _props(loops[a]), _props(loops[b])
        outer, inner = (a, b) if (pa["line_start"], -pa["line_end"]) <= (pb["line_start"], -pb["line_end"]) else (b, a)
        current = parent.get(inner)
        if current is None or _props(loops[outer])["line_start"] >= _props(loops[current])["line_start"]:
            parent[inner] = outer  # keep the nearest enclosing loop
    for inner, outer in parent.items():
        children[outer].append(inner)

    accesses: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    call_lines: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    for row in nodes.values():
        props = _props(row)
        if row.get("type") == "ArrayAccess":
            accesses[(props["kernel_id"], props["file_rel"])].append(props)
        elif row.get("type") == "CallSite":
            call_lines[(props["kernel_id"], props["file_rel"])].append(int(props.get("line") or 0))

    trips: Dict[str, Optional[int]] = {}
    variables: Dict[str, str] = {}
    for nid, row in loops.items():
        props = _props(row)
        lines = files.get((props["kernel_id"], props["file_rel"]), [])
        header = _for_header(lines, int(props["line_start"])) if props.get("kind") == "for" and lines else None
        trips[nid], variables[nid] = _trip_count(header, constants.get(props["kernel_id"], {}))
    # baseline loop_tripcount pragmas resolve data-dependent bounds
    for edge in edges:
        if edge.get("type") == "BINDS_TO" and edge["dst"] in loops and trips.get(edge["dst"]) is None:
            raw = str(_props(nodes.get(edge["src"])).get("raw") or "")
            match = re.search(r"loop_tripcount\b.*?\bmax\s*=\s*([\w+\-*/() ]+)", raw, re.IGNORECASE)
            if match:
                kernel = _props(loops[edge["dst"]])["kernel_id"]
                trips[edge["dst"]] = _eval_int(match.group(1), constants.get(kernel, {}))

    def depth_of(nid: str) -> int:
        depth = 0
        while nid in parent:
            nid = parent[nid]
            depth += 1
        return depth

    def height_of(nid: str) -> int:
        return 1 + max((height_of(c) for c in children.get(nid, [])), default=-1)

    def inner_iterations(nid: str) -> Optional[int]:
        total = 1
        for child in children.get(nid, []):
            below = inner_iterations(child)
            if trips.get(child) is None or below is None:
                return None
            total = max(total, trips[child] * below) if len(children[nid]) == 1 else total
        if len(children.get(nid, [])) > 1:
            total = 0
            for child in children[nid]:
                below = inner_iterations(child)
                if trips.get(child) is None or below is None:
                    return None
                total += trips[child] * below
        return total

    def body_iterations(nid: str) -> float:
        value = float(trips.get(nid) or _DEFAULT_TRIP)
        cursor = nid
        while cursor in parent:
            cursor = parent[cursor]
            value *= float(trips.get(cursor) or _DEFAULT_TRIP)
        return value

    def leaf_work(nid: str) -> float:
        kids = children.get(nid, [])
        return body_iterations(nid) if not kids else sum(leaf_work(c) for c in kids)

    kernel_work: Dict[str, float] = defaultdict(float)
    for nid, row in loops.items():
        props = _props(row)
        if nid not in parent and str(props.get("function") or "") in reachable.get(props["kernel_id"], set()):
            kernel_work[props["kernel_id"]] += leaf_work(nid)

    signatures: Dict[str, LoopSignature] = {}
    for nid, row in loops.items():
        props = _props(row)
        kernel, file_rel = props["kernel_id"], props["file_rel"]
        start, end = int(props["line_start"]), int(props["line_end"])
        child_spans = [
            (int(_props(loops[c])["line_start"]), int(_props(loops[c])["line_end"])) for c in children.get(nid, [])
        ]
        direct = [
            a for a in accesses.get((kernel, file_rel), [])
            if start <= int(a.get("line") or 0) <= end
            and not any(s <= int(a.get("line") or 0) <= e for s, e in child_spans)
        ]
        subtree = [a for a in accesses.get((kernel, file_rel), []) if start <= int(a.get("line") or 0) <= end]
        reads = {a["array_name"] for a in subtree if a.get("access_mode") != "write"}
        writes = {a["array_name"] for a in subtree if a.get("access_mode") == "write"}
        var = variables.get(nid) or ""
        indexed = None
        if direct and var:
            pattern = re.compile(rf"\[[^\]]*\b{re.escape(var)}\b[^\]]*\]")
            indexed = sum(1 for a in direct if pattern.search(str(a.get("expr") or ""))) / len(direct)
        reachable_from_top = str(props.get("function") or "") in reachable.get(kernel, set())
        share = leaf_work(nid) / kernel_work[kernel] if reachable_from_top and kernel_work.get(kernel) else 0.0
        signatures[nid] = LoopSignature(
            node_id=nid,
            kernel_id=kernel,
            file_rel=file_rel,
            function=str(props.get("function") or ""),
            line_start=start,
            line_end=end,
            label=str(props.get("label") or ""),
            depth=depth_of(nid),
            height=height_of(nid),
            n_children=len(children.get(nid, [])),
            trip=trips.get(nid),
            inner_iterations=inner_iterations(nid),
            body_iterations=body_iterations(nid),
            work_share=min(1.0, share),
            arrays_read=len(reads),
            arrays_written=len(writes),
            accesses=len(subtree),
            indexed_by_induction=indexed,
            reduction_like=bool(reads & writes),
            has_call=any(start <= line <= end for line in call_lines.get((kernel, file_rel), [])),
            body_lines=end - start + 1,
            reachable_from_top=reachable_from_top,
            parent=parent.get(nid, ""),
            children=sorted(children.get(nid, [])),
        )
    return signatures


# ---------------------------------------------------------------------------
# structural similarity (no identifiers, no pragma history, no QoR)
# ---------------------------------------------------------------------------

def _log_closeness(a: Optional[float], b: Optional[float], scale: float) -> Optional[float]:
    if a is None or b is None or a <= 0 or b <= 0:
        return None
    return max(0.0, 1.0 - abs(math.log2(a) - math.log2(b)) / scale)


def _closeness(a: Optional[float], b: Optional[float], scale: float) -> Optional[float]:
    if a is None or b is None:
        return None
    return max(0.0, 1.0 - abs(float(a) - float(b)) / scale)


_SIMILARITY_WEIGHTS = (
    ("nest_position", 0.22),
    ("trip", 0.18),
    ("inner_iterations", 0.14),
    ("array_use", 0.16),
    ("indexing", 0.10),
    ("reduction", 0.08),
    ("calls", 0.04),
    ("work_share", 0.08),
)


def loop_similarity(a: LoopSignature, b: LoopSignature) -> Dict[str, Optional[float]]:
    """Similarity of two loops from structure alone; components without evidence are None."""
    nest = (
        0.4 * _closeness(a.depth, b.depth, 3.0)
        + 0.4 * _closeness(a.height, b.height, 3.0)
        + 0.2 * _closeness(a.n_children, b.n_children, 3.0)
    )
    array_use = 0.5 * _closeness(a.arrays_read, b.arrays_read, 4.0) + 0.5 * _closeness(a.arrays_written, b.arrays_written, 3.0)
    parts: Dict[str, Optional[float]] = {
        "nest_position": nest,
        "trip": _log_closeness(a.trip, b.trip, 6.0),
        "inner_iterations": _log_closeness(a.inner_iterations, b.inner_iterations, 10.0),
        "array_use": array_use if (a.accesses or b.accesses) else None,
        "indexing": _closeness(a.indexed_by_induction, b.indexed_by_induction, 1.0),
        "reduction": 1.0 if a.reduction_like == b.reduction_like else 0.0,
        "calls": 1.0 if a.has_call == b.has_call else 0.0,
        "work_share": _closeness(a.work_share, b.work_share, 1.0) if a.reachable_from_top and b.reachable_from_top else None,
    }
    weight = sum(w for name, w in _SIMILARITY_WEIGHTS if parts[name] is not None)
    score = sum(w * parts[name] for name, w in _SIMILARITY_WEIGHTS if parts[name] is not None) / weight if weight else 0.0
    return {"score": float(score), "evidence_weight": float(weight), **parts}


# ---------------------------------------------------------------------------
# loop treatments of historical design points
# ---------------------------------------------------------------------------

@dataclass
class LoopTreatment:
    pipeline: str = "none"          # none | on | off
    pipeline_ii: Optional[int] = None
    unroll_factor: Optional[int] = None   # None = no unroll pragma; 0 = unroll without factor (complete)
    flatten: bool = False

    def unroll_fraction(self, trip: Optional[int]) -> Optional[float]:
        """Unroll factor as a share of the trip count (1.0 = complete), None without an unroll."""
        if self.unroll_factor is None:
            return None
        if self.unroll_factor == 0:
            return 1.0
        if self.unroll_factor <= 1:
            return 0.0
        return min(1.0, self.unroll_factor / trip) if trip else None

    @property
    def effective(self) -> bool:
        return self.pipeline == "on" or self.flatten or (self.unroll_factor is not None and self.unroll_factor != 1)

    def label(self, trip: Optional[int]) -> str:
        """Coarse treatment class used to compare what similar loops received."""
        fraction = self.unroll_fraction(trip)
        unroll = "none" if fraction is None or fraction == 0.0 else "full" if fraction >= 1.0 else "partial"
        if self.unroll_factor is not None and self.unroll_factor > 1 and fraction is None:
            unroll = "partial"
        return f"pipeline={self.pipeline}|unroll={unroll}"


def _int_param(raw: str, name: str) -> Optional[int]:
    match = re.search(rf"(?:^|[\s-]){name}(?:\s+|\s*=\s*)(\d+)\b", raw, re.IGNORECASE)
    return int(match.group(1)) if match else None


def build_loop_treatments(kg_dir: str | Path) -> Dict[str, Dict[str, LoopTreatment]]:
    """``{parent_dsepoint_id: {loop node id: LoopTreatment}}`` from the graph's alignment."""
    from .kg_retrieval import _run_to_parent_id

    kg_path = Path(kg_dir)
    directives = {
        row["node_id"]: _props(row)
        for row in load_jsonl(kg_path / "run_nodes.jsonl")
        if row.get("type") == "Directive"
    }
    treatments: Dict[str, Dict[str, LoopTreatment]] = defaultdict(dict)
    for edge in load_jsonl(kg_path / "run_edges.jsonl"):
        if edge.get("type") != "APPLIES_TO" or _props(edge).get("target_type") != "Loop":
            continue
        directive = directives.get(str(edge["src"]))
        if not directive:
            continue
        family, raw = str(directive.get("family") or "").lower(), str(directive.get("raw") or "")
        parent_id = _run_to_parent_id(str(directive.get("run_id") or ""))
        if not parent_id or family not in {"pipeline", "unroll", "loop_flatten"}:
            continue
        treatment = treatments[parent_id].setdefault(str(edge["dst"]), LoopTreatment())
        if family == "pipeline":
            if re.search(r"\boff\b", raw, re.IGNORECASE):
                treatment.pipeline = "off"
            else:
                treatment.pipeline = "on"
                treatment.pipeline_ii = _int_param(raw, "II")
        elif family == "unroll":
            factor = _int_param(raw, "factor")
            treatment.unroll_factor = 0 if factor is None else factor
        else:
            treatment.flatten = not re.search(r"\boff\b", raw, re.IGNORECASE)
    return dict(treatments)


def build_array_partitions(kg_dir: str | Path) -> Dict[str, Dict[str, int]]:
    """``{parent_dsepoint_id: {array name: product of its partition factors}}``.

    ``complete`` partitions without a factor count as a large factor; factor 1
    is no partitioning.
    """
    from .kg_retrieval import _run_to_parent_id

    kg_path = Path(kg_dir)
    directives = {
        row["node_id"]: _props(row)
        for row in load_jsonl(kg_path / "run_nodes.jsonl")
        if row.get("type") == "Directive"
    }
    partitions: Dict[str, Dict[str, int]] = defaultdict(dict)
    for directive in directives.values():
        if str(directive.get("family") or "").lower() not in {"array_partition", "array_reshape"}:
            continue
        raw = str(directive.get("raw") or "")
        name_match = re.search(r"\bvariable\s*=\s*([A-Za-z_]\w*)", raw, re.IGNORECASE)
        name = name_match.group(1) if name_match else str(directive.get("target") or "").split("/")[-1]
        parent_id = _run_to_parent_id(str(directive.get("run_id") or ""))
        if not parent_id or not name:
            continue
        factor = _int_param(raw, "factor")
        if factor is None:
            factor = 64 if re.search(r"\bcomplete\b", raw, re.IGNORECASE) else 2
        if factor > 1:
            partitions[parent_id][name] = partitions[parent_id].get(name, 1) * factor
    return dict(partitions)


# ---------------------------------------------------------------------------
# target-side utility of a historical configuration (QoR-free)
# ---------------------------------------------------------------------------

@dataclass
class StructureIndex:
    """Everything structure-based retrieval needs, computed once per graph."""

    signatures: Dict[str, LoopSignature]
    treatments: Dict[str, Dict[str, LoopTreatment]]
    partitions: Dict[str, Dict[str, int]]
    loop_arrays: Dict[str, List[str]]
    loops_by_kernel: Dict[str, List[str]]
    partition_actions: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    # {kernel_id: {source file name: sorted HLS pragma line numbers}} of the baseline source
    pragma_lines: Dict[str, Dict[str, List[int]]] = field(default_factory=dict)


def build_structure_index(kg_dir: str | Path) -> StructureIndex:
    kg_path = Path(kg_dir)
    signatures = build_loop_signatures(kg_path)
    loops_by_kernel: Dict[str, List[str]] = defaultdict(list)
    for nid, sig in signatures.items():
        loops_by_kernel[sig.kernel_id].append(nid)
    innermost: Dict[Tuple[str, str], List[LoopSignature]] = defaultdict(list)
    for sig in signatures.values():
        if sig.is_innermost:
            innermost[(sig.kernel_id, sig.file_rel)].append(sig)
    loop_arrays: Dict[str, set] = defaultdict(set)
    pragma_lines: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))
    for row in load_jsonl(kg_path / "program_nodes.jsonl"):
        if row.get("type") == "Pragma":
            props = _props(row)
            pragma_lines[props["kernel_id"]][Path(str(props["file_rel"])).name].append(int(props["line"]))
            continue
        if row.get("type") != "ArrayAccess":
            continue
        props = _props(row)
        line = int(props.get("line") or 0)
        for sig in innermost.get((props["kernel_id"], props["file_rel"]), []):
            if sig.line_start <= line <= sig.line_end:
                loop_arrays[sig.node_id].add(str(props.get("array_name") or ""))
    return StructureIndex(
        signatures=signatures,
        treatments=build_loop_treatments(kg_path),
        partitions=build_array_partitions(kg_path),
        loop_arrays={nid: sorted(names) for nid, names in loop_arrays.items()},
        loops_by_kernel=dict(loops_by_kernel),
        partition_actions=build_array_partition_actions(kg_path),
        pragma_lines={k: {f: sorted(v) for f, v in files.items()} for k, files in pragma_lines.items()},
    )


# ---------------------------------------------------------------------------
# what the target's action surface can express
# ---------------------------------------------------------------------------

def build_array_partition_actions(kg_dir: str | Path) -> Dict[str, List[Dict[str, Any]]]:
    """``{parent_dsepoint_id: [{"array", "family", "dim", "factor"}]}`` for partition / reshape directives."""
    from .kg_retrieval import _run_to_parent_id

    actions: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in load_jsonl(Path(kg_dir) / "run_nodes.jsonl"):
        if row.get("type") != "Directive":
            continue
        directive = _props(row)
        family = str(directive.get("family") or "").lower()
        if family not in {"array_partition", "array_reshape"}:
            continue
        raw = str(directive.get("raw") or "")
        name_match = re.search(r"\bvariable\s*=\s*([A-Za-z_]\w*)", raw, re.IGNORECASE)
        name = name_match.group(1) if name_match else str(directive.get("target") or "").split("/")[-1]
        parent_id = _run_to_parent_id(str(directive.get("run_id") or ""))
        factor = _int_param(raw, "factor")
        if factor is None:
            factor = 64 if re.search(r"\bcomplete\b", raw, re.IGNORECASE) else 2
        if parent_id and name and factor > 1:
            actions[parent_id].append({"array": name, "family": family, "dim": _int_param(raw, "dim"), "factor": factor})
    return dict(actions)


# ---------------------------------------------------------------------------
# target action surface: annotate the target's own loop slots with L1 structure
# ---------------------------------------------------------------------------

def annotate_loop_slots(
    index: StructureIndex,
    kernel_id: str,
    slots: List[Dict[str, Any]],
    *,
    relax_heavy_loops: bool = False,
    fill_tripcounts: bool = True,
    mark_heavy_loops: bool = True,
) -> Dict[str, int]:
    """Attach the target's L1 loop signature to its loop slots.  Target-side only.

    Each loop slot whose header line matches a baseline loop gets
    ``slot["kg_loop_structure"]`` (static work share, resolved trip count,
    reachability from the top function).  When the slot miner left the trip
    count unresolved (macro or ``const`` bounds) and L1 resolved it, the value
    is written to ``loop_features["tripcount_value"]`` so that the slot's
    parameter envelope follows the real trip count.  Nothing here reads
    historical design points or QoR.

    ``relax_heavy_loops`` also passes the loop's static work share and the
    iterations nested below it, so the planner can widen the unroll range of
    loops that carry most of the work (bounded by a replication budget).
    ``fill_tripcounts`` / ``mark_heavy_loops`` switch the trip-count filling and
    the ``kg_loop_structure`` annotation (which drives heavy-loop slot
    inclusion) off for ablations.
    """
    by_line: Dict[Tuple[str, int], LoopSignature] = {}
    for sig in index.signatures.values():
        if sig.kernel_id == kernel_id:
            by_line[(Path(sig.file_rel).name, sig.line_start)] = sig
    stats = {"loop_slots": 0, "matched": 0, "tripcount_filled": 0}
    for slot in slots:
        features = slot.get("loop_features")
        if not isinstance(features, dict) or not features.get("header_line"):
            continue
        stats["loop_slots"] += 1
        sig = by_line.get((Path(str(slot.get("file_rel") or "")).name, int(features["header_line"])))
        if sig is None:
            continue
        stats["matched"] += 1
        if mark_heavy_loops:
            slot["kg_loop_structure"] = {
                "work_share": round(sig.work_share, 6),
                "trip": sig.trip,
                "reachable_from_top": sig.reachable_from_top,
            }
        if relax_heavy_loops:
            # Read by the planner's parameter envelope (plan_llm_compact._slot_relaxation_policy).
            features["kg_static_work_share"] = round(sig.work_share, 6)
            features["kg_inner_iterations"] = sig.inner_iterations
        if fill_tripcounts and features.get("tripcount_value") is None and sig.trip is not None:
            features["tripcount_value"] = int(sig.trip)
            features["tripcount_source"] = "kg_constant_evaluation"
            stats["tripcount_filled"] += 1
    return stats


# ---------------------------------------------------------------------------
# report loop names -> baseline source lines
# ---------------------------------------------------------------------------

_REPORT_LOOP_NAME = re.compile(r"VITIS_LOOP_(\d+)_")


def report_loop_line_map(index: StructureIndex, kernel_id: str) -> Dict[int, int]:
    """Map report loop line numbers to baseline source lines where they differ.

    The minimal-pragma baseline is synthesized with its HLS pragma lines
    removed, so a loop's ``VITIS_LOOP_<line>_<n>`` name counts lines of the
    stripped file.  A loop after k pragma lines is reported k lines early, and
    report-to-source matching then misses it.  A report line is remapped only
    when it is not itself a loop header and exactly one loop, after removing
    the preceding pragma lines, lands on it.
    """
    pragmas = index.pragma_lines.get(kernel_id, {})
    loops = [index.signatures[nid] for nid in index.loops_by_kernel.get(kernel_id, [])]
    headers = {sig.line_start for sig in loops}
    landing: Dict[int, set] = defaultdict(set)
    for sig in loops:
        before = sum(1 for line in pragmas.get(Path(sig.file_rel).name, []) if line < sig.line_start)
        if before:
            landing[sig.line_start - before].add(sig.line_start)
    return {
        reported: next(iter(lines))
        for reported, lines in landing.items()
        if len(lines) == 1 and reported not in headers
    }


def remap_report_loop_names(value: Any, mapping: Dict[int, int]) -> Any:
    """Rewrite ``VITIS_LOOP_<line>_`` names inside a diagnostics structure."""
    if not mapping:
        return value
    if isinstance(value, str):
        return _REPORT_LOOP_NAME.sub(
            lambda m: f"VITIS_LOOP_{mapping.get(int(m.group(1)), int(m.group(1)))}_", value
        )
    if isinstance(value, list):
        return [remap_report_loop_names(item, mapping) for item in value]
    if isinstance(value, tuple):
        return tuple(remap_report_loop_names(item, mapping) for item in value)
    if isinstance(value, dict):
        return {remap_report_loop_names(k, mapping): remap_report_loop_names(v, mapping) for k, v in value.items()}
    return value
