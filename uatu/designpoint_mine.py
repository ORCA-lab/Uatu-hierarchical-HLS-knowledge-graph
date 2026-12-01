from __future__ import annotations

import json
import re
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from .source_transform_dsl import discover_source_transform_preflight

_PRAGMA = re.compile(r"^\s*#\s*pragma\s+HLS\b", re.I)
_TCL_DIRECTIVE = re.compile(r"\bset_directive_([A-Za-z_][A-Za-z0-9_]*)\b")
_FILE_RE = re.compile(r"([A-Za-z0-9_./\-]+\.(?:cpp|cxx|cc|c|hpp|h))", re.I)


@dataclass
class TclDirective:
    raw: str
    kind: str
    target: str
    file_rel: str


@dataclass
class FunctionInfo:
    name: str
    file_rel: str
    start_line: int
    brace_line: int
    end_line: int


@dataclass
class LoopInfo:
    func: str
    label: str
    file_rel: str
    header_line: int
    body_begin_line: Optional[int]
    end_line: Optional[int] = None
    is_labeled: bool = True
    kind: str = "for"
    depth: int = 0
    tripcount_expr: str = ""
    tripcount_value: Optional[int] = None
    array_reads: Tuple[str, ...] = ()
    array_writes: Tuple[str, ...] = ()
    role: str = ""
    function_has_dataflow: bool = False


@dataclass
class ArrayInfo:
    name: str
    func: str
    file_rel: str
    line: int
    anchor: str
    scope: str
    dimensions: Tuple[str, ...] = ()


_ARRAY_DIRECTIVE_KINDS = {
    "array_partition",
    "array_reshape",
    "bind_storage",
    "resource",
    "dependence",
    "interface",
}
_LOOP_DIRECTIVE_KINDS = {"pipeline", "unroll", "loop_flatten", "loop_tripcount"}
_RISKY_DIRECTIVE_KINDS = {"dataflow", "dependence", "resource", "interface", "allocation"}
_SOURCE_SCAN_ARRAY_KINDS = ("array_partition", "array_reshape", "bind_storage")
_SOURCE_SCAN_LOOP_KINDS = ("pipeline", "unroll", "loop_flatten")


def canonical_loop_uid(function: str, loop_label: str, source_line: Optional[int]) -> str:
    """Build the report-compatible identity for one source loop."""
    func = str(function or "").strip()
    label = str(loop_label or "").strip()
    if not func:
        return ""
    line_match = re.search(r"VITIS_LOOP_(\d+)_", label)
    if not line_match:
        line_match = re.fullmatch(r"loop_L(\d+)", label)
    if line_match:
        source_line = int(line_match.group(1))
        label = ""
    if label:
        return f"{func}|label:{label}"
    if source_line is not None:
        return f"{func}|line:{int(source_line)}"
    return ""


def canonical_source_loop_identity(
    function: str,
    file_rel: str,
    loop_label: str,
    source_line: Optional[int],
) -> Dict[str, Any]:
    """Build an owner-aware source identity for one loop."""
    label = str(loop_label or "").strip()
    line_match = re.search(r"VITIS_LOOP_(\d+)_", label)
    if not line_match:
        line_match = re.fullmatch(r"loop_L(\d+)", label)
    if line_match:
        source_line = int(line_match.group(1))
        label = ""
    return {
        key: value
        for key, value in {
            "function": str(function or "").strip(),
            "file": str(file_rel or "").replace("\\", "/").lstrip("./"),
            "line": int(source_line) if source_line is not None else None,
            "label": label or None,
        }.items()
        if value not in (None, "")
    }


def _mask_c_comments(text: str) -> str:
    """Mask C/C++ comments while preserving source offsets and line numbers."""
    chars = list(text)
    state = "code"
    escaped = False
    i = 0
    while i < len(chars):
        ch = chars[i]
        nxt = chars[i + 1] if i + 1 < len(chars) else ""
        if state == "line_comment":
            if ch == "\n":
                state = "code"
            else:
                chars[i] = " "
            i += 1
            continue
        if state == "block_comment":
            if ch == "*" and nxt == "/":
                chars[i] = " "
                chars[i + 1] = " "
                state = "code"
                i += 2
                continue
            if ch != "\n":
                chars[i] = " "
            i += 1
            continue
        if state in {"string", "char"}:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif (state == "string" and ch == '"') or (state == "char" and ch == "'"):
                state = "code"
            i += 1
            continue
        if ch == "/" and nxt == "/":
            chars[i] = " "
            chars[i + 1] = " "
            state = "line_comment"
            i += 2
            continue
        if ch == "/" and nxt == "*":
            chars[i] = " "
            chars[i + 1] = " "
            state = "block_comment"
            i += 2
            continue
        if ch == '"':
            state = "string"
        elif ch == "'":
            state = "char"
        i += 1
    return "".join(chars)


def _strip_c_comments(text: str) -> str:
    """Remove comment contents without changing source line numbers."""
    return _mask_c_comments(text)


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def parse_dataset_sources(dataset_tcl: str, kernel_dir: str) -> List[Tuple[str, Path]]:
    p = Path(dataset_tcl)
    root = Path(kernel_dir).resolve()
    out: List[Tuple[str, Path]] = []
    seen: set[str] = set()

    def add_source(fp: Path) -> None:
        if not fp.exists() or fp.suffix.lower() not in {".c", ".cc", ".cpp", ".cxx", ".h", ".hpp"}:
            return
        try:
            rel = str(fp.resolve().relative_to(root)).replace("\\", "/")
        except Exception:
            rel = fp.name
        if rel not in seen:
            out.append((rel, fp.resolve()))
            seen.add(rel)

    if p.exists():
        txt = _read_text(p)
        for ln in txt.splitlines():
            s = ln.strip()
            if not s or s.startswith("#") or not s.startswith("add_files"):
                continue
            if " -tb " in (" " + s + " ") or s.startswith("add_files -tb"):
                continue
            for m in _FILE_RE.finditer(s):
                raw = m.group(1).replace("\\", "/")
                pp = Path(raw)
                p2 = (root / pp).resolve() if not pp.is_absolute() else pp
                add_source(p2)
    if out:
        # HLS benchmarks often compile a single translation unit that includes
        # local .c/.h files. Index those included files as first-class evidence
        # nodes so Tcl directive targets such as encrypt/loop2 can be aligned.
        queue = [fp for _, fp in out]
        include_re = re.compile(r"^\s*#\s*include\s+[\"<]([^\">]+)[\">]")
        while queue:
            cur = queue.pop(0)
            try:
                txt = _read_text(cur)
            except Exception:
                continue
            for ln in txt.splitlines():
                m = include_re.match(ln)
                if not m:
                    continue
                inc = m.group(1).strip()
                if inc.startswith("/") or ".." in Path(inc).parts:
                    continue
                p2 = (cur.parent / inc).resolve()
                before = len(seen)
                add_source(p2)
                if len(seen) > before:
                    queue.append(p2)
    if out:
        return out
    # fallback: whole tree
    for ext in ("*.cpp", "*.cxx", "*.cc", "*.c", "*.hpp", "*.h"):
        for fp in sorted(root.rglob(ext)):
            try:
                rel = str(fp.relative_to(root)).replace("\\", "/")
            except Exception:
                rel = fp.name
            if rel not in seen:
                out.append((rel, fp))
                seen.add(rel)
    return out


def parse_tcl_function_aliases(dataset_tcl: str, kernel_dir: str) -> Dict[str, str]:
    """Read explicit preprocessor function aliases from the dataset Tcl chain."""
    root = Path(kernel_dir).resolve()
    queue = [Path(dataset_tcl).resolve()]
    seen: set[Path] = set()
    aliases: Dict[str, str] = {}
    while queue:
        path = queue.pop(0)
        if path in seen or not path.exists():
            continue
        seen.add(path)
        text = _read_text(path)
        for source in re.findall(r"^\s*source\s+[\"{]?([^\"}\s]+\.tcl)", text, flags=re.M):
            child = Path(source)
            if not child.is_absolute():
                child = (path.parent / child).resolve()
            if not child.exists():
                child = (root / source).resolve()
            queue.append(child)
        for source_name, compiled_name in re.findall(
            r"-D([A-Za-z_]\w*)=([A-Za-z_]\w*)",
            text,
        ):
            aliases[source_name] = compiled_name
    return aliases


def _kernel_basename(kernel_id: str) -> str:
    return kernel_id.split("/")[-1].split("__")[0].replace("-", "_")


def _canonical_aliases(*, location: str, target: str, top_func: str, kernel_id: str, loop_label: str = "", func: str = "") -> List[str]:
    aliases: List[str] = []

    def add(x: str) -> None:
        x = str(x or "").strip()
        if x and x not in aliases:
            aliases.append(x)

    add(location)
    add(target)
    base = _kernel_basename(kernel_id)
    if loop_label:
        add(loop_label)
        if func:
            add(f"{func}/{loop_label}")
        add(f"{top_func}/{loop_label}")
        add(f"{base}/{loop_label}")
    return aliases


def _extract_int_constants(files_text: Dict[str, str]) -> Dict[str, int]:
    raw: Dict[str, str] = {}
    for text in files_text.values():
        for ln in text.splitlines():
            m = re.match(r"\s*#\s*define\s+([A-Za-z_]\w*)\s+([0-9A-Za-z_()+\-*/ ]+)\s*(?://.*)?$", ln)
            if m and "(" not in m.group(1):
                raw[m.group(1)] = m.group(2).strip()
                continue
            m = re.match(r"\s*(?:static\s+)?(?:const\s+)?int\s+([A-Za-z_]\w*)\s*=\s*([0-9A-Za-z_()+\-*/ ]+)\s*;", ln)
            if m:
                raw[m.group(1)] = m.group(2).strip()

    resolved: Dict[str, int] = {}

    def resolve_expr(expr: str, depth: int = 0) -> Optional[int]:
        if depth > 8:
            return None
        expr = str(expr or "").strip()
        if not expr:
            return None
        def repl(m: re.Match[str]) -> str:
            name = m.group(0)
            if name in resolved:
                return str(resolved[name])
            if name in raw:
                val = resolve_expr(raw[name], depth + 1)
                if val is not None:
                    resolved[name] = val
                    return str(val)
            return name
        expanded = re.sub(r"\b[A-Za-z_]\w*\b", repl, expr)
        if not re.fullmatch(r"[0-9()+\-*/ ]+", expanded):
            return None
        try:
            value = eval(expanded, {"__builtins__": {}}, {})
        except Exception:
            return None
        if isinstance(value, (int, float)) and int(value) == value and value > 0:
            return int(value)
        return None

    for name, expr in list(raw.items()):
        val = resolve_expr(expr)
        if val is not None:
            resolved[name] = val
    return resolved


def _resolve_tripcount_value(expr: str, constants: Dict[str, int]) -> Optional[int]:
    expr = str(expr or "").strip()
    if not expr:
        return None
    if re.fullmatch(r"\d+", expr):
        return int(expr)
    for suffix in ("U", "u", "L", "l"):
        if expr.endswith(suffix) and expr[:-1].isdigit():
            return int(expr[:-1])
    if expr in constants:
        return constants[expr]
    expanded = expr
    for name, value in sorted(constants.items(), key=lambda x: -len(x[0])):
        expanded = re.sub(rf"\b{re.escape(name)}\b", str(value), expanded)
    if not re.fullmatch(r"[0-9()+\-*/ ]+", expanded):
        return None
    try:
        value = eval(expanded, {"__builtins__": {}}, {})
    except Exception:
        return None
    if isinstance(value, (int, float)) and int(value) == value and value > 0:
        return int(value)
    return None


def _loop_role(*, depth: int, tripcount_expr: str, reads: Tuple[str, ...], writes: Tuple[str, ...], body_lines: Optional[List[str]] = None) -> str:
    text = "\n".join(body_lines or [])
    arithmetic = bool(re.search(r"[*%/]", text) or re.search(r"[A-Za-z_]\w*\s*\[[^\]]+\]\s*[+\-*/]?=", text))
    accumulation = bool(re.search(r"[+\-*/]=", text) or re.search(r"=\s*[^;]*\+\s*[A-Za-z_]\w*\s*\[", text))
    if writes and len(reads) >= 2 and arithmetic:
        return "accumulate_compute" if accumulation else "compute_with_memory"
    if writes and len(reads) >= 2:
        return "memory_copy_or_init"
    if writes and arithmetic:
        return "compute_with_memory"
    if len(reads) >= 2:
        return "read_heavy_compute"
    if writes:
        return "write/update"
    if tripcount_expr:
        return "counted_loop"
    return "control_loop"


def _array_dimensions(declaration: str, name: str) -> Tuple[str, ...]:
    match = re.search(rf"\b{re.escape(name)}\s*((?:\[[^\]]*\]\s*)+)", declaration)
    if not match:
        return ()
    return tuple(x.strip() for x in re.findall(r"\[([^\]]*)\]", match.group(1)))


def parse_arrays_from_file(text: str, file_rel: str, functions: List[FunctionInfo]) -> List[ArrayInfo]:
    lines = text.splitlines()
    arrays: List[ArrayInfo] = []
    # Keep every dimension in a function parameter declaration. Matching only
    # the first bracket silently collapsed T a[M][N] to rank one and removed
    # legal dim=2 banking actions from the prompt action space.
    param_arr = re.compile(r"\b([A-Za-z_]\w*)\s*(?:\[[^\]]*\]\s*)+")
    decl_arr = re.compile(
        r"^\s*(?:static\s+)?(?:const\s+)?(?:volatile\s+)?[A-Za-z_]\w*(?:\s*<[^>]+>\s*)?(?:\s+|\s*[*&]\s*)([A-Za-z_]\w*)\s*(?:\[[^\]]+\])+\s*(?:[=;,{])"
    )
    function_ranges = [(fn.start_line, fn.end_line) for fn in functions]

    def in_function(line_no: int) -> bool:
        return any(start <= line_no <= end for start, end in function_ranges)

    for line_no, ln in enumerate(lines, start=1):
        if in_function(line_no):
            continue
        m = decl_arr.match(ln)
        if not m:
            continue
        arrays.append(
            ArrayInfo(
                name=m.group(1),
                func="__global__",
                file_rel=file_rel,
                line=line_no,
                anchor=ln.strip(),
                scope="global",
                dimensions=_array_dimensions(ln, m.group(1)),
            )
        )

    for fn in functions:
        sig = _strip_c_comments("\n".join(lines[fn.start_line - 1 : fn.brace_line]))
        for m in param_arr.finditer(sig):
            name = m.group(1)
            arrays.append(
                ArrayInfo(
                    name=name,
                    func=fn.name,
                    file_rel=file_rel,
                    line=fn.brace_line + 1,
                    anchor=lines[fn.brace_line - 1].strip() if 0 <= fn.brace_line - 1 < len(lines) else "{",
                    scope="param",
                    dimensions=_array_dimensions(m.group(0), name),
                )
            )
        # PolyBench-style macro-wrapped parameters are real arrays after
        # preprocessing, but do not contain C bracket declarators for the
        # ordinary parameter regex to discover.  Retain the declared rank and
        # extent expressions directly from the macro invocation.
        for macro in re.finditer(
            r"\b[A-Za-z_][A-Za-z0-9_]*_(\d+)D\s*\(\s*([A-Za-z_]\w*)\s*,([^)]*)\)",
            sig,
        ):
            rank = int(macro.group(1))
            if rank <= 0 or rank > 8:
                continue
            arguments = [value.strip() for value in macro.group(3).split(",")]
            if len(arguments) < rank:
                continue
            arrays.append(
                ArrayInfo(
                    name=macro.group(2),
                    func=fn.name,
                    file_rel=file_rel,
                    line=fn.brace_line + 1,
                    anchor=(
                        lines[fn.brace_line - 1].strip()
                        if 0 <= fn.brace_line - 1 < len(lines)
                        else "{"
                    ),
                    scope="param",
                    dimensions=tuple(arguments[:rank]),
                )
            )
        params_m = re.search(r"\((.*)\)", sig, flags=re.S)
        if params_m:
            for raw_param in params_m.group(1).split(","):
                param = raw_param.strip()
                if "*" not in param and "&" not in param:
                    continue
                param = re.sub(r"\b(?:const|volatile|restrict|static)\b", " ", param)
                param = re.sub(r"\[[^\]]*\]", " ", param)
                ids = re.findall(r"[A-Za-z_]\w*", param)
                if not ids:
                    continue
                name = ids[-1]
                if name in {"int", "float", "double", "char", "void", "short", "long", "unsigned", "signed"}:
                    continue
                arrays.append(
                    ArrayInfo(
                        name=name,
                        func=fn.name,
                        file_rel=file_rel,
                        line=fn.brace_line + 1,
                        anchor=lines[fn.brace_line - 1].strip() if 0 <= fn.brace_line - 1 < len(lines) else "{",
                        scope="param_ptr",
                    )
                )

        for line_no in range(fn.brace_line, fn.end_line + 1):
            if not (1 <= line_no <= len(lines)):
                continue
            ln = lines[line_no - 1]
            m = decl_arr.match(ln)
            if not m:
                continue
            arrays.append(
                ArrayInfo(
                    name=m.group(1),
                    func=fn.name,
                    file_rel=file_rel,
                    line=line_no,
                    anchor=ln.strip(),
                    scope="local",
                    dimensions=_array_dimensions(ln, m.group(1)),
                )
            )

    seen: set[Tuple[str, str, str, int]] = set()
    out: List[ArrayInfo] = []
    for a in arrays:
        key = (a.file_rel, a.func, a.name, a.line)
        if key in seen:
            continue
        seen.add(key)
        out.append(a)
    return out


def discover_source_symbols(kernel_dir: str, dataset_tcl: str) -> Dict[str, Any]:
    sources = parse_dataset_sources(dataset_tcl, kernel_dir)
    files_text: Dict[str, str] = {}
    functions: Dict[str, FunctionInfo] = {}
    loops_by_func: Dict[str, Dict[str, LoopInfo]] = {}
    callsites_by_callee: Dict[str, List[Dict[str, Any]]] = {}
    arrays_by_func: Dict[str, List[ArrayInfo]] = {}
    for rel, fp in sources:
        try:
            txt = _read_text(fp)
        except Exception:
            continue
        files_text[rel] = txt
    constants = _extract_int_constants(files_text)
    from .kg_ast_tree_sitter import parse_target_source_structure

    ast_structure = parse_target_source_structure(kernel_dir, dataset_tcl)
    functions_by_file: Dict[str, List[FunctionInfo]] = {}
    for row in ast_structure.get("functions") or []:
        function = FunctionInfo(
            name=str(row.get("name") or ""),
            file_rel=str(row.get("file_rel") or ""),
            start_line=int(row.get("start_line") or 0),
            brace_line=int(row.get("brace_line") or 0),
            end_line=int(row.get("end_line") or 0),
        )
        if not function.name or not function.file_rel:
            continue
        functions.setdefault(function.name, function)
        functions_by_file.setdefault(function.file_rel, []).append(function)

    for row in ast_structure.get("loops") or []:
        reads = tuple(sorted(str(value) for value in row.get("array_reads") or []))
        writes = tuple(sorted(str(value) for value in row.get("array_writes") or []))
        tripcount_expr = str(row.get("tripcount_expr") or "")
        loop = LoopInfo(
            func=str(row.get("function") or ""),
            label=str(row.get("label") or ""),
            file_rel=str(row.get("file_rel") or ""),
            header_line=int(row.get("header_line") or 0),
            body_begin_line=(
                int(row["body_begin_line"])
                if row.get("body_begin_line") is not None
                else None
            ),
            end_line=int(row.get("end_line") or 0) or None,
            is_labeled=bool(row.get("is_labeled")),
            kind=str(row.get("kind") or "for"),
            depth=int(row.get("depth") or 0),
            tripcount_expr=tripcount_expr,
            tripcount_value=_resolve_tripcount_value(tripcount_expr, constants),
            array_reads=reads,
            array_writes=writes,
            role=_loop_role(
                depth=int(row.get("depth") or 0),
                tripcount_expr=tripcount_expr,
                reads=reads,
                writes=writes,
                body_lines=[str(row.get("body_text") or "")],
            ),
            function_has_dataflow=bool(row.get("function_has_dataflow")),
        )
        if loop.func and loop.label and loop.file_rel and loop.header_line > 0:
            loops_by_func.setdefault(loop.func, {})[loop.label] = loop

    for callee, rows in (
        ast_structure.get("callsites_by_callee") or {}
    ).items():
        callsites_by_callee[str(callee)] = [
            dict(row) for row in rows if isinstance(row, dict)
        ]

    for rel, txt in files_text.items():
        arrays = parse_arrays_from_file(
            txt,
            rel,
            functions_by_file.get(rel, []),
        )
        for array in arrays:
            arrays_by_func.setdefault(array.func, []).append(array)
    return {
        "files_text": files_text,
        "functions": functions,
        "loops_by_func": loops_by_func,
        "callsites_by_callee": callsites_by_callee,
        "arrays_by_func": arrays_by_func,
        "int_constants": constants,
        "function_aliases": parse_tcl_function_aliases(dataset_tcl, kernel_dir),
        "program_parser": ast_structure.get("parser"),
        "program_parser_error_files": ast_structure.get("parse_error_files") or [],
    }


def parse_opt_tcl_directives(text: str, file_rel: str) -> List[TclDirective]:
    out: List[TclDirective] = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        m = _TCL_DIRECTIVE.search(s)
        if not m:
            continue
        kind = m.group(1).lower()
        try:
            toks = shlex.split(s)
        except Exception:
            toks = s.split()
        target = None
        for tok in reversed(toks):
            if tok.startswith("-"):
                continue
            if re.match(r"^[A-Za-z_]\w*(?:/[A-Za-z_]\w*)*$", tok):
                target = tok
                break
        if target:
            out.append(TclDirective(raw=s, kind=kind, target=target, file_rel=file_rel))
    return out


def _candidate_from_kind(kind: str, target: str = "", raw_directive: str = "") -> str:
    kind = kind.lower()
    safe_target = target if re.match(r"^[A-Za-z_]\w*$", str(target or "")) else ""
    raw = str(raw_directive or "")
    ii_m = re.search(r"(?:^|\s)-II\s+(\d+)\b", raw, flags=re.I)
    factor_m = re.search(r"(?:^|\s)-factor\s+(\d+)\b", raw, flags=re.I)
    dim_m = re.search(r"(?:^|\s)-dim\s+(\d+)\b", raw, flags=re.I)
    part_type_m = re.search(r"(?:^|\s)-(?:type\s+)?(cyclic|block|complete)\b", raw, flags=re.I)
    ii = ii_m.group(1) if ii_m else "1"
    factor = factor_m.group(1) if factor_m else "2"
    dim = dim_m.group(1) if dim_m else "1"
    part_type = part_type_m.group(1).lower() if part_type_m else "cyclic"
    storage_type_m = re.search(r"(?:^|\s)-type\s+(ram_[A-Za-z0-9_]+|fifo)\b", raw, flags=re.I)
    storage_impl_m = re.search(r"(?:^|\s)-impl\s+([A-Za-z0-9_]+)\b", raw, flags=re.I)
    storage_type = storage_type_m.group(1).lower() if storage_type_m else "ram_2p"
    storage_impl = storage_impl_m.group(1).lower() if storage_impl_m else "bram"
    resource_core_m = re.search(r"(?:^|\s)-core\s+([A-Za-z0-9_]+)\b", raw, flags=re.I)
    resource_core = resource_core_m.group(1) if resource_core_m else "RAM_1P"
    interface_mode_m = re.search(r"(?:^|\s)-mode\s+([A-Za-z0-9_]+)\b", raw, flags=re.I)
    interface_bundle_m = re.search(r"(?:^|\s)-bundle\s+([A-Za-z_][A-Za-z0-9_]*)\b", raw, flags=re.I)
    interface_mode = interface_mode_m.group(1).lower() if interface_mode_m else "ap_memory"
    interface_bundle = (
        f" bundle={interface_bundle_m.group(1)}" if interface_bundle_m else ""
    )
    mapping = {
        "pipeline": f"#pragma HLS PIPELINE II={ii}",
        "dataflow": "#pragma HLS DATAFLOW",
        "inline": "#pragma HLS INLINE",
        "unroll": f"#pragma HLS UNROLL factor={factor}",
        "array_partition": f"#pragma HLS ARRAY_PARTITION variable={safe_target or 'ARRAY'} {part_type} factor={factor} dim={dim}",
        "array_reshape": f"#pragma HLS ARRAY_RESHAPE variable={safe_target or 'ARRAY'} {part_type} factor={factor} dim={dim}",
        "loop_flatten": "#pragma HLS LOOP_FLATTEN",
        "loop_tripcount": "#pragma HLS LOOP_TRIPCOUNT min=1 max=1024",
        "latency": "#pragma HLS LATENCY min=1 max=1",
        "dependence": f"#pragma HLS DEPENDENCE variable={safe_target or 'ARRAY'} inter false",
        "allocation": "#pragma HLS ALLOCATION operation instances=mul limit=1",
        "bind_storage": f"#pragma HLS BIND_STORAGE variable={safe_target or 'ARRAY'} type={storage_type} impl={storage_impl}",
        "resource": f"#pragma HLS RESOURCE variable={safe_target or 'ARRAY'} core={resource_core}",
        "interface": (
            f"#pragma HLS INTERFACE mode={interface_mode} "
            f"port={safe_target or 'PORT'}{interface_bundle}"
        ),
    }
    return mapping.get(kind, f"#pragma HLS {kind.upper()}")


def _bounded_factor_choices(max_factor: int, raw_directive: str = "") -> List[int]:
    """Expose a compact DSE factor ladder when the caller explicitly enables it."""
    try:
        cap = int(max_factor)
    except Exception:
        cap = 0
    if cap <= 0:
        return []
    factors = {2, 4, 8, 16}
    m = re.search(r"(?:^|\s)-factor\s+(\d+)\b", str(raw_directive or ""), flags=re.I)
    if m:
        try:
            factors.add(int(m.group(1)))
        except ValueError:
            pass
    return sorted(f for f in factors if 1 < f <= cap)


def _candidate_variants_from_kind(
    kind: str,
    target: str = "",
    raw_directive: str = "",
    *,
    unroll_max_factor: int = 0,
    partition_max_factor: int = 0,
) -> List[str]:
    """Return legal candidate pragma variants for a mined slot.

    Historical DSE opt.tcl files often contain only one factor, while unseen
    kernels need a small but useful local search ladder. A positive max factor
    enables that ladder; zero preserves the legacy single-candidate behavior.
    """
    kind_l = str(kind or "").lower()
    safe_target = target if re.match(r"^[A-Za-z_]\w*$", str(target or "")) else ""
    raw = str(raw_directive or "")
    base = _candidate_from_kind(kind_l, target=target, raw_directive=raw)

    if kind_l == "unroll":
        factors = _bounded_factor_choices(unroll_max_factor, raw)
        if not factors:
            return [base]
        return [f"#pragma HLS UNROLL factor={f}" for f in factors]

    if kind_l in {"array_partition", "array_reshape"}:
        factors = _bounded_factor_choices(partition_max_factor, raw)
        if not factors:
            return [base]
        dim_m = re.search(r"(?:^|\s)-dim\s+(\d+)\b", raw, flags=re.I)
        part_type_m = re.search(r"(?:^|\s)-(?:type\s+)?(cyclic|block|complete)\b", raw, flags=re.I)
        dim = dim_m.group(1) if dim_m else "1"
        part_type = part_type_m.group(1).lower() if part_type_m else "cyclic"
        directive = "ARRAY_PARTITION" if kind_l == "array_partition" else "ARRAY_RESHAPE"
        if part_type == "complete":
            complete = f"#pragma HLS {directive} variable={safe_target or 'ARRAY'} complete dim={dim}"
            cyclic = [
                f"#pragma HLS {directive} variable={safe_target or 'ARRAY'} cyclic factor={f} dim={dim}"
                for f in factors
            ]
            return [complete] + cyclic
        return [
            f"#pragma HLS {directive} variable={safe_target or 'ARRAY'} {part_type} factor={f} dim={dim}"
            for f in factors
        ]

    if kind_l == "bind_storage":
        raw_type_m = re.search(r"(?:^|\s)-type\s+(ram_[A-Za-z0-9_]+|fifo)\b", raw, flags=re.I)
        raw_impl_m = re.search(r"(?:^|\s)-impl\s+([A-Za-z0-9_]+)\b", raw, flags=re.I)
        storage_types: List[str] = ["ram_2p", "ram_s2p"]
        if raw_type_m:
            storage_types.append(raw_type_m.group(1).lower())
        storage_types.append("ram_1p")
        impl = raw_impl_m.group(1).lower() if raw_impl_m else "bram"
        out: List[str] = []
        for storage_type in storage_types:
            line = f"#pragma HLS BIND_STORAGE variable={safe_target or 'ARRAY'} type={storage_type} impl={impl}"
            if line not in out:
                out.append(line)
        return out

    return [base]


def _family_from_pragma_line(pragma: str) -> str:
    s = pragma.lower()
    if " array_partition" in s:
        return "array_partition"
    if " array_reshape" in s:
        return "array_reshape"
    if " loop_flatten" in s:
        return "loop_flatten"
    if " loop_tripcount" in s:
        return "loop_tripcount"
    if " pipeline" in s:
        return "pipeline"
    if " unroll" in s:
        return "unroll"
    if " inline" in s:
        return "inline"
    if " dataflow" in s:
        return "dataflow"
    if " latency" in s:
        return "latency"
    if " dependence" in s:
        return "dependence"
    if " allocation" in s:
        return "allocation"
    if " bind_storage" in s:
        return "bind_storage"
    if " resource" in s:
        return "resource"
    if " interface" in s:
        return "interface"
    return s.strip()


def _sort_candidates(cands: Iterable[str]) -> List[str]:
    seen: set[str] = set()
    out: List[str] = []
    priority = ["pipeline", "unroll", "array_partition", "array_reshape", "dataflow", "inline", "loop_flatten", "loop_tripcount", "dependence", "bind_storage", "resource", "interface", "allocation", "latency"]
    scored = []
    for c in cands:
        fam = _family_from_pragma_line(c)
        if fam == "unroll":
            m_factor = re.search(r"\bfactor\s*=\s*(\d+)", c, flags=re.I)
            if m_factor and int(m_factor.group(1)) < 2:
                continue
        rank = priority.index(fam) if fam in priority else 999
        num_rank = 0
        if fam == "pipeline":
            m = re.search(r"\bII\s*=\s*(\d+)", c, flags=re.I)
            num_rank = int(m.group(1)) if m else 999
        elif fam == "unroll":
            m = re.search(r"\bfactor\s*=\s*(\d+)", c, flags=re.I)
            num_rank = int(m.group(1)) if m else 999
        elif fam == "bind_storage":
            m = re.search(r"\btype\s*=\s*([A-Za-z0-9_]+)", c, flags=re.I)
            storage_type = m.group(1).lower() if m else ""
            num_rank = {"ram_2p": 0, "ram_s2p": 1, "ram_1p": 2}.get(storage_type, 9)
        scored.append((rank, fam, num_rank, c))
    for _, _, _, c in sorted(scored):
        if c not in seen:
            out.append(c)
            seen.add(c)
    return out


def _is_synthetic_directive(raw_directive: str) -> bool:
    return str(raw_directive or "").startswith("synthetic_")


def _is_safe_array_pragma_line(lines: List[str], insert_before_line: int, array_info: Optional[ArrayInfo]) -> bool:
    """Array pragmas must be placed in function scope.

    Parameter arrays are represented at the first line inside the function body.
    Local arrays are safe only immediately after a plain declaration. Global or
    header-scope arrays are deliberately excluded because Vitis rejects
    ``#pragma HLS`` outside function scope.
    """
    if array_info is None:
        return False
    if array_info.scope in {"param", "param_ptr", "global_visible"}:
        return True
    if array_info.scope != "local":
        return False
    if int(insert_before_line) != int(array_info.line) + 1:
        return False
    decl_idx = int(array_info.line) - 1
    if decl_idx < 0 or decl_idx >= len(lines):
        return False
    decl = lines[decl_idx].strip()
    if not decl.endswith(";"):
        return False
    if "=" in decl:
        return False
    return True


def _nearby_existing_pragma_families(lines: List[str], insert_before_line: int, *, window: int = 6) -> set[str]:
    start = max(0, insert_before_line - 2)
    end = min(len(lines), insert_before_line + window - 1)
    return {_family_from_pragma_line(ln) for ln in lines[start:end] if _PRAGMA.match(ln)}


def _slot_base_score(*, family: str, site: str, raw_directive: str, loop_info: Optional[LoopInfo], array_info: Optional[ArrayInfo]) -> float:
    score = 0.0
    if not str(raw_directive or "").startswith("synthetic_"):
        score += 100.0
    elif str(raw_directive or "") in {"synthetic_diagnostic_memory", "synthetic_diagnostic_material_memory"}:
        # Preserve report-named memory actions through the static slot cutoff.
        score += 90.0
    elif str(raw_directive or "") == "synthetic_diagnostic_material_loop":
        score += 88.0
    elif str(raw_directive or "") == "synthetic_top_fallback":
        score += 5.0
    else:
        score += 20.0
    if site == "loop_header":
        score += 28.0
    elif site.startswith("code_loop_header"):
        score += 18.0
    elif site == "loop_body_begin" or site.startswith("code_loop_body_begin"):
        score += 12.0
    elif site.startswith("code_array"):
        score += 16.0
    elif site.startswith("function_entry") or site.startswith("code_function_entry"):
        score += 10.0
    if loop_info is not None:
        score += min(12.0, float(loop_info.depth) * 3.0)
        if loop_info.tripcount_expr:
            score += 4.0
        if loop_info.array_reads or loop_info.array_writes:
            score += 6.0
        if family == "unroll" and loop_info.depth >= 1:
            score += 6.0
        if family == "pipeline" and loop_info.kind == "for":
            score += 5.0
        if family == "pipeline" and loop_info.function_has_dataflow:
            score -= 80.0
        if not loop_info.is_labeled:
            score -= 3.0
    if array_info is not None:
        if array_info.scope == "local":
            score += 5.0
        if family in {"array_partition", "array_reshape", "bind_storage"}:
            score += 4.0
    risky = {"dataflow", "dependence", "resource", "allocation"}
    if family in risky and str(raw_directive or "").startswith("synthetic_"):
        score -= 8.0
    return score


def _slot_sort_key(x: Dict[str, Any]) -> Tuple[float, int, str, int, str]:
    return (-float(x.get("score", 0.0)), -int(x.get("freq", 0)), str(x.get("file_rel", "")), int(x.get("insert_before_line") or 0), str(x.get("site", "")))


def _slot_risk(*, family: str, site: str, loop_info: Optional[LoopInfo], array_info: Optional[ArrayInfo]) -> str:
    if family in {"dataflow", "dependence", "resource", "interface", "allocation"}:
        return "high"
    if family in {"array_partition", "array_reshape", "bind_storage"}:
        return "medium" if array_info is not None else "high"
    if family == "unroll" and loop_info is not None and not loop_info.tripcount_expr:
        return "medium"
    if family == "pipeline" and loop_info is not None and loop_info.function_has_dataflow:
        return "high"
    if site == "callsite_before":
        return "medium"
    return "low"


def _slot_source(raw_directive: str) -> Tuple[str, float]:
    raw = str(raw_directive or "")
    if raw == "synthetic_top_fallback":
        return "fallback", 0.25
    if raw.startswith("synthetic_"):
        return "source_code_scan", 0.55
    return "historical_dse", 0.95


def _vitis_report_array_matches(report_name: str, source_name: str) -> bool:
    """Match a source array to a Vitis bank/instance name without fuzzy aliases."""
    report = str(report_name or "").strip().lower()
    source = str(source_name or "").strip().lower()
    if not report or not source:
        return False
    if report == source:
        return True
    return bool(re.fullmatch(rf"{re.escape(source)}_[0-9]+", report))


def _array_access_indices(text: str, array_name: str, operation_line: Optional[int]) -> Tuple[str, ...]:
    if not operation_line:
        return ()
    lines = text.splitlines()
    line_idx = int(operation_line) - 1
    if line_idx < 0 or line_idx >= len(lines):
        return ()
    window = " ".join(lines[max(0, line_idx - 1) : min(len(lines), line_idx + 2)])
    match = re.search(
        rf"\b{re.escape(array_name)}\s*((?:\[[^\]]+\]\s*)+)",
        window,
    )
    if not match:
        return ()
    return tuple(x.strip() for x in re.findall(r"\[([^\]]+)\]", match.group(1)))


def _build_multifile_templates(files_text: Dict[str, str], slot_rows: List[Dict[str, Any]]) -> Tuple[Dict[str, str], List[Dict[str, Any]]]:
    file_to_markers: Dict[str, List[Tuple[int, str]]] = {}
    for s in slot_rows:
        file_to_markers.setdefault(s["file_rel"], []).append((int(s["insert_before_line"]), s["slot_id"]))
    templates: Dict[str, str] = {}
    for file_rel, text in files_text.items():
        lines = text.splitlines()
        markers = sorted(file_to_markers.get(file_rel, []), key=lambda x: (-x[0], x[1]))
        for line_no, sid in markers:
            idx = max(0, min(len(lines), line_no - 1))
            indent = ""
            if idx < len(lines):
                m = re.match(r"^(\s*)", lines[idx])
                indent = m.group(1) if m else ""
            lines.insert(idx, f"{indent}// RAG_SLOT:{sid}")
        templates[file_rel] = "\n".join(lines) + ("\n" if text.endswith("\n") else "")
    slots_out = []
    for s in slot_rows:
        x = dict(s)
        slots_out.append(x)
    return templates, slots_out


def _split_array_dimension_action_instances(
    slot_rows: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Give additive array dimensions distinct action IDs at one code site."""
    expanded: List[Dict[str, Any]] = []
    for slot in slot_rows:
        if str(slot.get("kind") or "").lower() not in {
            "array_partition",
            "array_reshape",
        }:
            expanded.append(slot)
            continue
        candidates = [str(value) for value in slot.get("candidates") or []]
        dimensions = sorted({
            int(match.group(1))
            for candidate in candidates
            for match in [re.search(r"\bdim\s*=\s*(\d+)\b", candidate, re.I)]
            if match
        })
        if len(dimensions) <= 1:
            if dimensions:
                slot["array_instance_dimension"] = dimensions[0]
            expanded.append(slot)
            continue
        original_id = str(slot.get("slot_id") or "")
        dimensionless = [
            candidate
            for candidate in candidates
            if not re.search(r"\bdim\s*=\s*\d+\b", candidate, re.I)
        ]
        for index, dimension in enumerate(dimensions):
            instance = dict(slot)
            instance["slot_id"] = f"{original_id}_D{dimension}"
            instance["physical_slot_id"] = original_id
            instance["array_instance_dimension"] = dimension
            instance["candidates"] = [
                candidate
                for candidate in candidates
                if re.search(rf"\bdim\s*=\s*{dimension}\b", candidate, re.I)
            ] + (dimensionless if index == 0 else [])
            features = dict(instance.get("array_features") or {})
            features["preferred_partition_dims"] = [dimension]
            instance["array_features"] = features
            expanded.append(instance)
    return expanded


def mine_multifile_templates_from_opt_tcl(
    *,
    dsepoint_root: str,
    kernel_id: str,
    kernel_dir: str,
    dataset_tcl: str,
    top_func: str,
    max_dp_dirs: int = 128,
    max_slots: int = 24,
    unroll_max_factor: int = 0,
    partition_max_factor: int = 0,
    diagnostic_memory_bottlenecks: Optional[List[Dict[str, Any]]] = None,
    diagnostic_material_loops: Optional[List[Dict[str, Any]]] = None,
    separate_action_families: bool = False,
    expose_extended_families: bool = False,
    include_historical_dse: bool = True,
) -> Tuple[Dict[str, str], List[Dict[str, Any]], str]:
    """Build a legal target-side action surface.

    ``include_historical_dse=False`` makes the surface depend only on the
    current baseline source and its synthesis diagnostics.  This is the
    leakage-safe path when retrieved DSE information may provide mechanism/QoR
    priors but must not supply a copyable target action.
    """
    source_scan_array_kinds = _SOURCE_SCAN_ARRAY_KINDS + (
        ()
    )
    dp_kernel_dir = (
        None
    )
    opt_files = (
        []
    )

    directives: List[TclDirective] = []
    for p in opt_files:
        try:
            txt = _read_text(p)
        except Exception:
            continue
        try:
            rel = str(p.relative_to(dp_kernel_dir)).replace("\\", "/")
        except Exception:
            rel = p.name
        directives.extend(parse_opt_tcl_directives(txt, rel))

    symbols = discover_source_symbols(kernel_dir, dataset_tcl)
    files_text: Dict[str, str] = symbols["files_text"]
    functions: Dict[str, FunctionInfo] = symbols["functions"]
    loops_by_func: Dict[str, Dict[str, LoopInfo]] = symbols["loops_by_func"]
    callsites_by_callee: Dict[str, List[Dict[str, Any]]] = symbols["callsites_by_callee"]
    arrays_by_func: Dict[str, List[ArrayInfo]] = symbols["arrays_by_func"]
    int_constants: Dict[str, int] = symbols.get("int_constants") or {}
    function_aliases: Dict[str, str] = symbols.get("function_aliases") or {}

    def normalized_function(func_name: str) -> str:
        return str(function_aliases.get(str(func_name or ""), func_name) or "").strip()

    def explicit_function_group(func_name: str) -> List[str]:
        owner = normalized_function(func_name)
        return sorted({
            name
            for name in set(function_aliases) | set(function_aliases.values()) | {func_name}
            if normalized_function(name) == owner
        })

    reduction_preflight_by_function: Dict[str, List[Dict[str, Any]]] = {}
    for match in discover_source_transform_preflight(files_text):
        function = str(match.get("function") or "")
        if function:
            reduction_preflight_by_function.setdefault(function, []).append(match)

    callers_by_callee: Dict[str, set[str]] = {
        callee: {
            str(callsite.get("caller") or "")
            for callsite in callsites
            if str(callsite.get("caller") or "")
        }
        for callee, callsites in callsites_by_callee.items()
    }

    def ancestor_functions(function: str, max_depth: int = 4) -> List[str]:
        ancestors: set[str] = set()
        frontier = {str(function or "")}
        for _ in range(max_depth):
            next_frontier = {
                caller
                for callee in frontier
                for caller in callers_by_callee.get(callee, set())
                if caller and caller != function and caller not in ancestors
            }
            if not next_frontier:
                break
            ancestors.update(next_frontier)
            frontier = next_frontier
        return sorted(ancestors)

    def loop_called_functions(loop_info: Optional[LoopInfo]) -> List[str]:
        if loop_info is None:
            return []
        end_line = int(loop_info.end_line or loop_info.header_line)
        return sorted({
            callee
            for callee, callsites in callsites_by_callee.items()
            for callsite in callsites
            if str(callsite.get("caller") or "") == loop_info.func
            and str(callsite.get("file_rel") or "") == loop_info.file_rel
            and int(loop_info.header_line) <= int(callsite.get("line") or 0) <= end_line
        })

    def nested_loop_count(loop_info: Optional[LoopInfo]) -> int:
        if loop_info is None:
            return 0
        end_line = int(loop_info.end_line or loop_info.header_line)
        return sum(
            1
            for child in loops_by_func.get(loop_info.func, {}).values()
            if child.file_rel == loop_info.file_rel
            and int(child.depth or 0) > int(loop_info.depth or 0)
            and int(loop_info.header_line) < int(child.header_line) <= end_line
        )

    slot_map: Dict[Tuple[str, int, str, str], Dict[str, Any]] = {}

    def add_slot(
        *,
        file_rel: str,
        insert_before_line: int,
        anchor: str,
        location: str,
        kind: str,
        site: str,
        raw_directive: str,
        target: str,
        loop_label: str = "",
        func: str = "",
        loop_info: Optional[LoopInfo] = None,
        array_info: Optional[ArrayInfo] = None,
    ) -> Optional[Dict[str, Any]]:
        candidate_lines = _candidate_variants_from_kind(
            kind,
            target=target,
            raw_directive=raw_directive,
            unroll_max_factor=unroll_max_factor,
            partition_max_factor=partition_max_factor,
        )
        if (
            array_info is not None
            and str(kind or "").lower() in {"array_partition", "array_reshape"}
            and len(array_info.dimensions) > 1
        ):
            # Array dimensions are additive HLS actions.  Source-derived slots
            # therefore need one candidate family per declared dimension before
            # they are split into distinct logical action IDs below.
            candidate_lines = list(dict.fromkeys(
                re.sub(r"\bdim\s*=\s*\d+\b", f"dim={dimension}", candidate)
                for dimension in range(1, len(array_info.dimensions) + 1)
                for candidate in candidate_lines
            ))
        if not candidate_lines:
            return None
        family = _family_from_pragma_line(candidate_lines[0])
        lines = files_text.get(file_rel, "").splitlines()
        existing = _nearby_existing_pragma_families(lines, insert_before_line)
        synthetic = _is_synthetic_directive(raw_directive)

        if family in _LOOP_DIRECTIVE_KINDS and not ("loop" in site or site.startswith("function_entry") or site.startswith("code_function_entry") or site == "top_fallback"):
            return None
        if family in _ARRAY_DIRECTIVE_KINDS and array_info is None and not site.startswith("code_array"):
            return None
        synthetic_dataflow_probe = synthetic and family == "dataflow" and site.startswith("code_function_entry_dataflow")
        synthetic_exact_variable_action = bool(
            synthetic
            and family in {"resource", "interface"}
            and array_info is not None
            and site.startswith("code_array")
        )
        if (
            synthetic
            and family in _RISKY_DIRECTIVE_KINDS
            and not synthetic_dataflow_probe
            and not synthetic_exact_variable_action
        ):
            return None
        if synthetic and family == "bind_storage" and not site.startswith("code_array"):
            return None
        if family in _ARRAY_DIRECTIVE_KINDS:
            if not _is_safe_array_pragma_line(lines, insert_before_line, array_info):
                return None
        if family == "dataflow" and not (site.startswith("function_entry") or site.startswith("code_function_entry")):
            return None
        if family == "inline" and str(location or "") == top_func:
            return None
        if (
            family in {"loop_flatten", "loop_tripcount"}
            and loop_info is not None
            and loop_info.body_begin_line
            and "body" not in site
        ):
            return None
        if family in existing:
            return None
        if "inline" in existing and family in {"pipeline", "dataflow"}:
            return None
        if family == "inline" and ("pipeline" in existing or "dataflow" in existing):
            return None
        if site.startswith("function_entry") and location != top_func and family in {"pipeline", "dataflow"}:
            return None
        if site == "callsite_before" and family in {"pipeline", "dataflow"}:
            return None

        # Array/storage pragmas are variable-specific, and loop pragmas are
        # source-loop-specific. Distinct nested loops can legally share an
        # insertion line after directive replay; merging them creates an
        # inconsistent slot whose location/UID names one loop while its parsed
        # features belong to another.
        if family in _ARRAY_DIRECTIVE_KINDS:
            slot_discriminator = (
                f"{target}|{family}"
            )
        elif family in _LOOP_DIRECTIVE_KINDS:
            loop_scope = f"{func}|{loop_label}" if loop_label else location
            slot_discriminator = (
                f"{loop_scope}|{family}"
            )
        else:
            slot_discriminator = ""
        key = (file_rel, insert_before_line, site, slot_discriminator)
        d = slot_map.get(key)
        if d is None:
            slot_id = f"DP_{len(slot_map):04d}"
            d = {
                "slot_id": slot_id,
                "file_rel": file_rel,
                "insert_before_line": insert_before_line,
                "anchor": anchor.strip()[:200],
                "location": location,
                "kind": kind,
                "site": site,
                "target": target,
                "canonical_target": location,
                "location_aliases": _canonical_aliases(
                    location=location,
                    target=target,
                    top_func=top_func,
                    kernel_id=kernel_id,
                    loop_label=loop_label,
                    func=func,
                ),
                "loop_label": loop_label,
                "loop_uid": canonical_loop_uid(
                    func,
                    loop_label,
                    loop_info.header_line if loop_info is not None else None,
                ),
                "function": func,
                "normalized_function": normalized_function(func),
                "function_aliases": explicit_function_group(func),
                "source_loop_identity": canonical_source_loop_identity(
                    normalized_function(func),
                    file_rel,
                    loop_label,
                    loop_info.header_line if loop_info is not None else None,
                ) if loop_info is not None else {},
                "source_structure_parser": symbols.get("program_parser"),
                "source_structure_parse_error_files": list(
                    symbols.get("program_parser_error_files") or []
                ),
                "caller_functions": sorted(callers_by_callee.get(func, set())),
                "ancestor_functions": ancestor_functions(func),
                "source_transform_preflight": list(
                    reduction_preflight_by_function.get(func, [])
                ),
                "freq": 0,
                "candidates": [],
                "candidate_targets": [],
                "raw_directives": [],
                "score": 0.0,
                "risk": "low",
                "evidence_sources": [],
                "slot_source": "",
                "slot_confidence": 0.0,
                "loop_features": {},
                "array_features": {},
            }
            slot_map[key] = d
        d["freq"] += 1
        for c in candidate_lines:
            if c not in d["candidates"]:
                d["candidates"].append(c)
        if target not in d["candidate_targets"]:
            d["candidate_targets"].append(target)
        for alias in _canonical_aliases(
            location=location,
            target=target,
            top_func=top_func,
            kernel_id=kernel_id,
            loop_label=loop_label,
            func=func,
        ):
            if alias not in d["location_aliases"]:
                d["location_aliases"].append(alias)
        if raw_directive not in d["raw_directives"]:
            d["raw_directives"].append(raw_directive)
        evidence_source = "code_scan" if str(raw_directive or "").startswith("synthetic_") else "dsepoint_opt_tcl"
        if evidence_source not in d["evidence_sources"]:
            d["evidence_sources"].append(evidence_source)
        source_label, source_conf = _slot_source(raw_directive)
        prev_conf = float(d.get("slot_confidence") or 0.0)
        if source_conf >= prev_conf:
            d["slot_source"] = source_label
            d["slot_confidence"] = source_conf
        d["score"] = max(float(d.get("score", 0.0)), _slot_base_score(family=family, site=site, raw_directive=raw_directive, loop_info=loop_info, array_info=array_info))
        d["risk"] = _slot_risk(family=family, site=site, loop_info=loop_info, array_info=array_info)
        if loop_info is not None:
            d["loop_features"] = {
                "header_line": loop_info.header_line,
                "end_line": loop_info.end_line,
                "is_labeled": loop_info.is_labeled,
                "kind": loop_info.kind,
                "depth": loop_info.depth,
                "tripcount_expr": loop_info.tripcount_expr,
                "tripcount_value": loop_info.tripcount_value,
                "array_reads": list(loop_info.array_reads),
                "array_writes": list(loop_info.array_writes),
                "role": loop_info.role,
                "function_has_dataflow": loop_info.function_has_dataflow,
                "called_functions": loop_called_functions(loop_info),
                "nested_loop_count": nested_loop_count(loop_info),
            }
        elif family == "pipeline" and site.startswith("function_entry"):
            function_loops = list(loops_by_func.get(func, {}).values())
            d["loop_features"] = {
                "depth": 0,
                "called_functions": sorted({
                    callee
                    for callee, callsites in callsites_by_callee.items()
                    if any(
                        str(callsite.get("caller") or "") == func
                        for callsite in callsites
                    )
                }),
                "nested_loop_count": len(function_loops),
            }
        if array_info is not None:
            dimension_extents = [
                _resolve_tripcount_value(expression, int_constants)
                for expression in array_info.dimensions
            ]
            d["array_features"] = {
                "name": array_info.name,
                "scope": array_info.scope,
                "decl_line": array_info.line,
                "function": array_info.func,
                "rank": len(array_info.dimensions),
                "dimensions": list(array_info.dimensions),
                "dimension_extents": dimension_extents,
            }
        return d

    def candidate_functions(func_name: str) -> List[str]:
        ordered = [func_name] + explicit_function_group(func_name)
        seen: set[str] = set()
        return [x for x in ordered if x and not (x in seen or seen.add(x))]

    def function_has_dataflow_opportunity(func_name: str) -> bool:
        loops = list(loops_by_func.get(func_name, {}).values())
        top_level_loops = [lp for lp in loops if int(lp.depth or 0) <= 1]
        callsite_count = sum(
            1
            for sites in callsites_by_callee.values()
            for callsite in sites
            if str(callsite.get("caller") or "") == func_name
        )
        # A task-level DATAFLOW region can be formed by independent calls even
        # when the top function has no loop. This is the normal source shape of
        # producer/consumer stream graphs.
        if callsite_count >= 2:
            return True
        if len(top_level_loops) < 2:
            return False
        return any(lp.array_reads or lp.array_writes or lp.tripcount_expr for lp in top_level_loops)

    for td in directives:
        if td.kind == "interface" and True:
            continue
        parts = td.target.split("/")
        func = parts[0]
        sub = parts[1:] if len(parts) > 1 else []

        if td.kind in _ARRAY_DIRECTIVE_KINDS:
            array_name = sub[-1] if sub else func
            candidate_func_names = candidate_functions(func) if sub else candidate_functions(top_func)
            matched_arrays: List[ArrayInfo] = []
            for cf in candidate_func_names:
                matched_arrays.extend([a for a in arrays_by_func.get(cf, []) if a.name == array_name])
            if not matched_arrays:
                for arrs in arrays_by_func.values():
                    matched_arrays.extend([a for a in arrs if a.name == array_name])
            if td.kind == "interface":
                matched_arrays = [
                    arr
                    for arr in matched_arrays
                    if arr.scope in {"param", "param_ptr"}
                ]
            for arr in matched_arrays[:4]:
                insert_line = arr.line + 1 if arr.scope == "local" else max(1, arr.line)
                add_slot(
                    file_rel=arr.file_rel,
                    insert_before_line=insert_line,
                    anchor=arr.anchor,
                    location=arr.func,
                    kind=td.kind,
                    site=f"array_{arr.scope}",
                    raw_directive=td.raw,
                    target=arr.name,
                    func=arr.func,
                    array_info=arr,
                )
            if matched_arrays:
                continue

        if not sub:
            resolved_func = next((f for f in candidate_functions(func) if f in functions), func)
            fn = functions.get(resolved_func)
            if fn:
                text_lines = files_text.get(fn.file_rel, "").splitlines()
                brace_ln = fn.brace_line
                anchor = text_lines[brace_ln - 1].strip() if 0 <= brace_ln - 1 < len(text_lines) else "{"
                add_slot(file_rel=fn.file_rel, insert_before_line=brace_ln + 1, anchor=anchor, location=resolved_func, kind=td.kind, site="function_entry", raw_directive=td.raw, target=td.target, func=resolved_func)
            for cs in callsites_by_callee.get(resolved_func, [])[:3]:
                add_slot(file_rel=cs["file_rel"], insert_before_line=int(cs["line"]), anchor=str(cs["anchor"]), location=f"{cs['caller']}/call:{func}", kind=td.kind, site="callsite_before", raw_directive=td.raw, target=td.target, func=str(cs["caller"]))
            continue

        loop_label = sub[-1]
        resolved_func = next((f for f in candidate_functions(func) if loop_label in loops_by_func.get(f, {})), func)
        lp = loops_by_func.get(resolved_func, {}).get(loop_label)
        if lp:
            text_lines = files_text.get(lp.file_rel, "").splitlines()
            body_scoped = td.kind in _LOOP_DIRECTIVE_KINDS
            body_line = int(lp.body_begin_line or (lp.header_line + 1))
            if body_scoped and 0 <= body_line - 1 < len(text_lines):
                add_slot(file_rel=lp.file_rel, insert_before_line=body_line, anchor=text_lines[body_line - 1].strip(), location=f"{resolved_func}/{loop_label}", kind=td.kind, site="loop_body_begin", raw_directive=td.raw, target=td.target, loop_label=loop_label, func=resolved_func, loop_info=lp)
            elif lp.body_begin_line and 0 <= lp.body_begin_line - 1 < len(text_lines):
                add_slot(file_rel=lp.file_rel, insert_before_line=lp.body_begin_line, anchor=text_lines[lp.body_begin_line - 1].strip(), location=f"{resolved_func}/{loop_label}", kind=td.kind, site="loop_body_begin", raw_directive=td.raw, target=td.target, loop_label=loop_label, func=resolved_func, loop_info=lp)
            elif 0 <= lp.header_line - 1 < len(text_lines):
                add_slot(file_rel=lp.file_rel, insert_before_line=lp.header_line, anchor=text_lines[lp.header_line - 1].strip(), location=f"{resolved_func}/{loop_label}", kind=td.kind, site="loop_header", raw_directive=td.raw, target=td.target, loop_label=loop_label, func=resolved_func, loop_info=lp)
            continue

        if td.kind in _LOOP_DIRECTIVE_KINDS:
            continue

        resolved_func = next((f for f in candidate_functions(func) if f in functions), func)
        fn = functions.get(resolved_func)
        if fn:
            text_lines = files_text.get(fn.file_rel, "").splitlines()
            brace_ln = fn.brace_line
            anchor = text_lines[brace_ln - 1].strip() if 0 <= brace_ln - 1 < len(text_lines) else "{"
            add_slot(file_rel=fn.file_rel, insert_before_line=brace_ln + 1, anchor=anchor, location=resolved_func, kind=td.kind, site="function_entry_fallback", raw_directive=td.raw, target=td.target, func=resolved_func)

    # Add code-derived slots so the planner is not limited to historical design-point targets.
    # These slots carry a lower frequency than mined evidence, so observed design-point slots
    # remain preferred while the LLM can still explore legal source locations.
    called_by_top = {
        callee
        for callee, sites in callsites_by_callee.items()
        if any(
            normalized_function(str(callsite.get("caller") or ""))
            == normalized_function(top_func)
            for callsite in sites
        )
    }
    for fn in functions.values():
        text_lines = files_text.get(fn.file_rel, "").splitlines()
        if not text_lines:
            continue
        brace_ln = fn.brace_line
        anchor = text_lines[brace_ln - 1].strip() if 0 <= brace_ln - 1 < len(text_lines) else "{"
        function_entry_kinds: List[str] = []
        if normalized_function(fn.name) == normalized_function(top_func) and function_has_dataflow_opportunity(fn.name):
            function_entry_kinds.append("dataflow")
        if fn.name != top_func and fn.name in called_by_top:
            function_entry_kinds.append("inline")
        for kind in function_entry_kinds:
            add_slot(
                file_rel=fn.file_rel,
                insert_before_line=brace_ln + 1,
                anchor=anchor,
                location=fn.name,
                kind=kind,
                site=f"code_function_entry_{kind}",
                raw_directive="synthetic_code_scan",
                target=fn.name,
                func=fn.name,
            )

    for func, loops in loops_by_func.items():
        for label, lp in loops.items():
            text_lines = files_text.get(lp.file_rel, "").splitlines()
            if not text_lines:
                continue
            if 0 <= lp.header_line - 1 < len(text_lines):
                for kind in _SOURCE_SCAN_LOOP_KINDS:
                    # Loop pragmas belong inside the loop body. Placing
                    # PIPELINE before a labeled loop can make Vitis interpret
                    # it as a function pipeline and expand unrelated loops.
                    insert_line = int(
                        lp.body_begin_line or (lp.header_line + 1)
                    )
                    if not (0 <= insert_line - 1 < len(text_lines)):
                        continue
                    anchor = text_lines[insert_line - 1].strip()
                    add_slot(
                        file_rel=lp.file_rel,
                        insert_before_line=insert_line,
                        anchor=anchor,
                        location=f"{func}/{label}",
                        kind=kind,
                        site="code_loop_body_begin",
                        raw_directive="synthetic_code_scan",
                        target=f"{func}/{label}",
                        loop_label=label,
                        func=func,
                        loop_info=lp,
                    )

    for func, arrays in arrays_by_func.items():
        for arr in arrays:
            # Local variable pragmas must appear after the declaration; putting
            # them before the declaration makes Vitis report the variable as
            # undeclared. Parameter pragmas still belong at function entry.
            insert_line = arr.line + 1 if arr.scope == "local" else max(1, arr.line)
            for kind in source_scan_array_kinds:
                add_slot(
                    file_rel=arr.file_rel,
                    insert_before_line=insert_line,
                    anchor=arr.anchor,
                    location=func,
                    kind=kind,
                    site=f"code_array_{arr.scope}",
                    raw_directive="synthetic_code_scan",
                    target=arr.name,
                    func=func,
                    array_info=arr,
                )

    def material_loop_source_lines(record: Dict[str, Any]) -> List[int]:
        scope = record.get("scope") or {}
        loop_name = str(scope.get("loop") or record.get("loop") or "")
        out: List[int] = []
        for match in re.finditer(r"VITIS_LOOP_(\d+)_", loop_name):
            try:
                line = int(match.group(1))
            except ValueError:
                continue
            if line not in out:
                out.append(line)
        try:
            source_line = scope.get("source_line")
            if source_line is not None:
                line = int(source_line)
                if line not in out:
                    out.insert(0, line)
        except (TypeError, ValueError):
            pass
        return out

    def material_loop_is_high_impact(record: Dict[str, Any]) -> bool:
        criticality = record.get("top_latency_criticality") or {}
        if str(criticality.get("status") or "").upper() != "MATERIAL":
            return False
        for key in ("impact_upper_bound_ratio", "impact_lower_bound_ratio"):
            try:
                value = criticality.get(key)
                if value is not None and float(value) >= 0.001:
                    return True
            except (TypeError, ValueError):
                continue
        return True

    all_arrays = [arr for arrays in arrays_by_func.values() for arr in arrays]

    for record in diagnostic_material_loops or []:
        if not isinstance(record, dict) or not material_loop_is_high_impact(record):
            continue
        scope = record.get("scope") or {}
        report_function = str(scope.get("function") or "").strip()
        if str(record.get("type") or "") == "high_latency_function_instance":
            function_info = functions.get(report_function)
            if function_info is None:
                continue
            text_lines = files_text.get(function_info.file_rel, "").splitlines()
            brace_line = int(function_info.brace_line)
            if not text_lines or not (0 <= brace_line - 1 < len(text_lines)):
                continue
            anchor = text_lines[brace_line - 1].strip()
            if function_has_dataflow_opportunity(report_function):
                add_slot(
                    file_rel=function_info.file_rel,
                    insert_before_line=brace_line + 1,
                    anchor=anchor,
                    location=report_function,
                    kind="dataflow",
                    site="code_function_entry_dataflow",
                    raw_directive="synthetic_diagnostic_function_hotspot",
                    target=report_function,
                    func=report_function,
                )
            if report_function != top_func:
                add_slot(
                    file_rel=function_info.file_rel,
                    insert_before_line=brace_line + 1,
                    anchor=anchor,
                    location=report_function,
                    kind="inline",
                    site="code_function_entry_inline",
                    raw_directive="synthetic_diagnostic_function_hotspot",
                    target=report_function,
                    func=report_function,
                )
            continue
        report_loop = str(scope.get("loop") or record.get("loop") or "").strip()
        report_file = str(scope.get("source_file") or "").replace("\\", "/").rsplit("/", 1)[-1]
        report_lines = set(material_loop_source_lines(record))

        def label_is_report_member(label: str) -> bool:
            if not label or not report_loop:
                return False
            if label == report_loop:
                return True
            return bool(re.search(rf"(?:^|_){re.escape(label)}(?:_|$)", report_loop))

        matching_loops: List[LoopInfo] = []
        for source_loops in loops_by_func.values():
            for lp in source_loops.values():
                loop_file = str(lp.file_rel or "").replace("\\", "/").rsplit("/", 1)[-1]
                if report_file and loop_file and report_file != loop_file:
                    continue
                exact_source_line = bool(report_lines and int(lp.header_line) in report_lines)
                exact_report_label = bool(
                    not report_lines
                    and label_is_report_member(lp.label)
                    and (not report_function or lp.func == report_function)
                )
                if exact_source_line or exact_report_label:
                    matching_loops.append(lp)

        seen_loop_uids: set[str] = set()
        for lp in sorted(matching_loops, key=lambda item: (item.file_rel, item.header_line, item.depth)):
            function_name = lp.func
            function_info = functions.get(function_name)
            loop_uid = canonical_loop_uid(function_name, lp.label, lp.header_line)
            if function_info is None or loop_uid in seen_loop_uids:
                continue
            seen_loop_uids.add(loop_uid)
            text_lines = files_text.get(function_info.file_rel, "").splitlines()
            function_text = files_text.get(function_info.file_rel, "")
            for kind in ("pipeline", "unroll"):
                insert_line = int(
                    lp.body_begin_line or (lp.header_line + 1)
                )
                if not (0 <= insert_line - 1 < len(text_lines)):
                    continue
                add_slot(
                    file_rel=lp.file_rel,
                    insert_before_line=insert_line,
                    anchor=text_lines[insert_line - 1].strip(),
                    location=f"{function_name}/{lp.label}",
                    kind=kind,
                    site="code_loop_body_begin",
                    raw_directive="synthetic_diagnostic_material_loop",
                    target=f"{function_name}/{lp.label}",
                    loop_label=lp.label,
                    func=function_name,
                    loop_info=lp,
                )
            access_arrays = sorted(set(lp.array_reads) | set(lp.array_writes))
            for array_name in access_arrays:
                matched_arrays = [
                    arr for arr in all_arrays
                    if arr.name == array_name and arr.func in {function_name, "__global__"}
                ]
                for source_array in matched_arrays[:3]:
                    if source_array.scope == "global":
                        array_info = ArrayInfo(
                            name=source_array.name,
                            func=function_name,
                            file_rel=function_info.file_rel,
                            line=function_info.brace_line + 1,
                            anchor=(
                                text_lines[function_info.brace_line - 1].strip()
                                if text_lines and 0 <= function_info.brace_line - 1 < len(text_lines)
                                else "{"
                            ),
                            scope="global_visible",
                            dimensions=source_array.dimensions,
                        )
                    else:
                        array_info = source_array
                    insert_line = array_info.line + 1 if array_info.scope == "local" else max(1, array_info.line)
                    rank = len(array_info.dimensions)
                    preferred_dims = list(range(rank, 0, -1)) if rank else []
                    for kind in source_scan_array_kinds:
                        row = add_slot(
                            file_rel=array_info.file_rel,
                            insert_before_line=insert_line,
                            anchor=array_info.anchor,
                            location=function_name,
                            kind=kind,
                            site=f"code_array_{array_info.scope}",
                            raw_directive="synthetic_diagnostic_material_memory",
                            target=array_info.name,
                            func=function_name,
                            array_info=array_info,
                        )
                        if row is None:
                            continue
                        array_features = row.setdefault("array_features", {})
                        array_features.update({
                            "rank": rank,
                            "dimensions": list(array_info.dimensions),
                            "preferred_partition_dims": preferred_dims,
                            "diagnostic_material_loop_lines": sorted(set(
                                list(array_features.get("diagnostic_material_loop_lines") or [])
                                + [int(lp.header_line)]
                            )),
                        })

    # A report may name a banked global array (for example ``weights_0``)
    # whose declaration cannot legally host an HLS pragma. Materialize the
    # action at the entry of the function that actually accesses the array.
    # This is report-driven and source-validated: no slot is created unless a
    # source array and the diagnostic function can both be resolved exactly.
    for diag in diagnostic_memory_bottlenecks or []:
        if not isinstance(diag, dict) or str(diag.get("type") or "") != "memory_port":
            continue
        criticality = str((diag.get("top_latency_criticality") or {}).get("status") or "UNKNOWN").upper()
        if criticality == "LOW":
            continue
        report_array = str(diag.get("array") or "").strip()
        scope = diag.get("scope") or {}
        function_name = str(scope.get("function") or "").strip()
        function_info = functions.get(function_name)
        if not report_array or function_info is None:
            continue
        matched_arrays = [
            arr
            for arr in all_arrays
            if _vitis_report_array_matches(report_array, arr.name)
            and (arr.func in {function_name, "__global__"})
        ]
        if not matched_arrays:
            continue
        operation_line = (diag.get("source") or {}).get("operation_line")
        function_text = files_text.get(function_info.file_rel, "")
        for source_array in matched_arrays:
            if source_array.scope == "global":
                array_info = ArrayInfo(
                    name=source_array.name,
                    func=function_name,
                    file_rel=function_info.file_rel,
                    line=function_info.brace_line + 1,
                    anchor=(
                        function_text.splitlines()[function_info.brace_line - 1].strip()
                        if function_text and 0 <= function_info.brace_line - 1 < len(function_text.splitlines())
                        else "{"
                    ),
                    scope="global_visible",
                    dimensions=source_array.dimensions,
                )
            else:
                array_info = source_array
            insert_line = array_info.line + 1 if array_info.scope == "local" else max(1, array_info.line)
            access_indices = _array_access_indices(function_text, array_info.name, operation_line)
            rank = len(array_info.dimensions) or len(access_indices)
            preferred_dims = list(range(rank, 0, -1))
            for kind in source_scan_array_kinds:
                row = add_slot(
                    file_rel=array_info.file_rel,
                    insert_before_line=insert_line,
                    anchor=array_info.anchor,
                    location=function_name,
                    kind=kind,
                    site=f"code_array_{array_info.scope}",
                    raw_directive="synthetic_diagnostic_memory",
                    target=array_info.name,
                    func=function_name,
                    array_info=array_info,
                )
                if row is None:
                    continue
                array_features = row.setdefault("array_features", {})
                array_features.update({
                    "rank": rank,
                    "dimensions": list(array_info.dimensions),
                    "diagnostic_report_names": sorted(set(
                        list(array_features.get("diagnostic_report_names") or []) + [report_array]
                    )),
                    "diagnostic_access_indices": list(access_indices),
                    "preferred_partition_dims": preferred_dims,
                })
                diagnostic_target = {
                    "report_array": report_array,
                    "source_array": array_info.name,
                    "loop_uid": scope.get("loop_uid"),
                    "operation_line": operation_line,
                    "criticality": criticality,
                }
                if diagnostic_target not in row.setdefault("diagnostic_memory_targets", []):
                    row["diagnostic_memory_targets"].append(diagnostic_target)
                if kind in {"array_partition", "array_reshape"}:
                    directive = "ARRAY_PARTITION" if kind == "array_partition" else "ARRAY_RESHAPE"
                    for dim in range(1, rank + 1):
                        example = (
                            f"#pragma HLS {directive} variable={array_info.name} "
                            f"cyclic factor=2 dim={dim}"
                        )
                        if example not in row["candidates"]:
                            row["candidates"].append(example)

    # Ensure at least one top-function slot exists.
    has_top_slot = any(str(v.get("location", "")) == top_func for v in slot_map.values())
    if (not has_top_slot) and top_func in functions:
        fn = functions[top_func]
        text_lines = files_text.get(fn.file_rel, "").splitlines()
        brace_ln = fn.brace_line
        anchor = text_lines[brace_ln - 1].strip() if 0 <= brace_ln - 1 < len(text_lines) else "{"
        add_slot(file_rel=fn.file_rel, insert_before_line=brace_ln + 1, anchor=anchor, location=top_func, kind="inline", site="top_fallback", raw_directive="synthetic_top_fallback", target=top_func, func=top_func)

    slot_rows = [s for s in slot_map.values() if s.get("candidates")]
    for s in slot_rows:
        s["candidates"] = _sort_candidates(s["candidates"])
    slot_rows.sort(key=_slot_sort_key)
    n_slots_before_static_pool = len(slot_rows)
    n_slots_after_static_pool = len(slot_rows)

    slot_rows = _split_array_dimension_action_instances(slot_rows)

    templates_by_file, slots = _build_multifile_templates(files_text, slot_rows)

    dbg = {
        "slot_source_policy": (
            "source_report_only"
        ),
        "dp_kernel_dir": "",
        "n_opt_files": len(opt_files),
        "opt_files": [str(p.relative_to(dp_kernel_dir)).replace("\\", "/") for p in opt_files[:100]],
        "n_directives": len(directives),
        "source_files": sorted(list(files_text.keys())),
        "functions": sorted(list(functions.keys()))[:200],
        "n_slots_before_static_pool": n_slots_before_static_pool,
        "n_slots_after_static_pool": n_slots_after_static_pool,
        "n_slots": len(slots),
        "slots": slots,
    }
    return templates_by_file, slots, json.dumps(dbg, indent=2, ensure_ascii=False)
