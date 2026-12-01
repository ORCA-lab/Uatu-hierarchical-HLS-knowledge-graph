from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .designpoint_mine import parse_dataset_sources
from .kg_program import _dataset_tcl_for_kernel, _edge, _find_kernel_dirs, _node, _span_node, _top_func_from_tcl
from .kg_schema import KGId, short_hash, slug, write_jsonl


_PRAGMA_RE = re.compile(r"^\s*#\s*pragma\s+HLS\b", re.I)
_CALL_SKIP = {
    "if",
    "for",
    "while",
    "switch",
    "return",
    "sizeof",
}
_AST_NODE_TYPES = {
    "compound_statement",
    "declaration",
    "expression_statement",
    "if_statement",
    "return_statement",
    "assignment_expression",
    "binary_expression",
    "unary_expression",
    "update_expression",
}


@dataclass
class ParsedSource:
    parser: Any
    tree: Any
    source: bytes
    text: str
    file_rel: str
    path: Path


def _load_cpp_parser() -> Any:
    try:
        from tree_sitter import Language, Parser
        import tree_sitter_cpp
    except Exception as exc:
        raise RuntimeError(
            "tree-sitter program KG requires optional packages: "
            "pip install tree-sitter tree-sitter-cpp"
        ) from exc

    try:
        language = Language(tree_sitter_cpp.language())
    except TypeError:
        language = tree_sitter_cpp.language()

    parser = Parser()
    if hasattr(parser, "language"):
        parser.language = language
    else:
        parser.set_language(language)
    return parser


def _node_text(node: Any, source: bytes, limit: int = 240) -> str:
    raw = source[node.start_byte:node.end_byte].decode("utf-8", errors="ignore")
    raw = re.sub(r"\s+", " ", raw).strip()
    return raw[:limit]


def _line(node: Any) -> int:
    return int(node.start_point[0]) + 1


def _end_line(node: Any) -> int:
    return int(node.end_point[0]) + 1


def _walk(node: Any) -> Iterable[Any]:
    yield node
    for child in getattr(node, "named_children", []) or []:
        yield from _walk(child)


def _children(node: Any) -> List[Any]:
    return list(getattr(node, "named_children", []) or [])


def _find_first(node: Any, types: set[str]) -> Optional[Any]:
    for n in _walk(node):
        if n.type in types:
            return n
    return None


def _identifier_texts(node: Any, source: bytes) -> List[str]:
    out: List[str] = []
    for n in _walk(node):
        if n.type in {"identifier", "field_identifier"}:
            out.append(_node_text(n, source))
    return out


def _declarator_name(node: Any, source: bytes) -> str:
    if node.type in {"identifier", "field_identifier"}:
        return _node_text(node, source)
    inner = node.child_by_field_name("declarator")
    if inner is not None:
        got = _declarator_name(inner, source)
        if got:
            return got
    for child in _children(node):
        if child.type in {"parameter_list", "parameter_declaration"}:
            continue
        got = _declarator_name(child, source)
        if got:
            return got
    return ""


def _function_name(fn_node: Any, source: bytes) -> str:
    declarator = fn_node.child_by_field_name("declarator")
    if declarator is None:
        declarator = _find_first(fn_node, {"function_declarator"})
    if declarator is None:
        return ""
    return _declarator_name(declarator, source)


def _loop_label(loop_node: Any, source: bytes) -> str:
    line_start = source.rfind(b"\n", 0, loop_node.start_byte) + 1
    prefix = source[line_start:loop_node.start_byte].decode("utf-8", errors="ignore")
    m = re.search(r"([A-Za-z_]\w*)\s*:\s*$", prefix)
    if m:
        return m.group(1)
    parent = getattr(loop_node, "parent", None)
    if parent is not None and parent.type == "labeled_statement":
        for child in list(getattr(parent, "children", []) or []):
            if child.type == "statement_identifier":
                return _node_text(child, source)
            if child.type == "identifier":
                return _node_text(child, source)
    return ""


def _loop_key(loop_node: Any, source: bytes) -> str:
    label = _loop_label(loop_node, source)
    if label:
        return label
    return f"line_{_line(loop_node)}"


def _loop_kind(loop_node: Any) -> str:
    if loop_node.type == "for_statement":
        return "for"
    if loop_node.type == "while_statement":
        return "while"
    if loop_node.type == "do_statement":
        return "do"
    return loop_node.type


def _nearest_ancestor(node: Any, types: set[str]) -> Optional[Any]:
    cur = getattr(node, "parent", None)
    while cur is not None:
        if cur.type in types:
            return cur
        cur = getattr(cur, "parent", None)
    return None


def _loop_depth(loop_node: Any) -> int:
    depth = 0
    cur = getattr(loop_node, "parent", None)
    while cur is not None:
        if cur.type in {"for_statement", "while_statement", "do_statement"}:
            depth += 1
        cur = getattr(cur, "parent", None)
    return depth


def _loop_tripcount_expr(loop_node: Any, source: bytes) -> str:
    condition = loop_node.child_by_field_name("condition")
    if condition is not None:
        return _node_text(condition, source)
    return ""


def _base_identifier(node: Any, source: bytes) -> str:
    if node.type in {"identifier", "field_identifier"}:
        return _node_text(node, source)
    for child in _children(node):
        got = _base_identifier(child, source)
        if got:
            return got
    return ""


def _subscript_base(node: Any, source: bytes) -> str:
    arg = node.child_by_field_name("argument")
    if arg is not None:
        return _base_identifier(arg, source)
    children = _children(node)
    if children:
        return _base_identifier(children[0], source)
    return ""


def _is_write_access(node: Any) -> bool:
    parent = getattr(node, "parent", None)
    if parent is None:
        return False
    if parent.type == "assignment_expression":
        left = parent.child_by_field_name("left")
        return left is not None and left.start_byte <= node.start_byte and node.end_byte <= left.end_byte
    if parent.type == "update_expression":
        return True
    return _is_write_access(parent) if parent.type == "subscript_expression" else False


def _call_name(node: Any, source: bytes) -> str:
    fn = node.child_by_field_name("function")
    if fn is None:
        children = _children(node)
        fn = children[0] if children else None
    if fn is None:
        return ""
    ids = _identifier_texts(fn, source)
    if not ids:
        return ""
    name = ids[-1]
    return "" if name in _CALL_SKIP else name


def _ast_node_id(kernel_id: str, file_rel: str, node: Any) -> str:
    return f"ast::{slug(kernel_id)}::{slug(file_rel)}:{_line(node)}:{node.start_point[1]}:{slug(node.type)}:{short_hash([node.start_byte, node.end_byte, node.type], 8)}"


def _array_access_id(kernel_id: str, function: str, file_rel: str, array_name: str, node: Any) -> str:
    return f"array_access::{slug(kernel_id)}::{slug(function)}::{slug(array_name)}::{slug(file_rel)}:{_line(node)}:{node.start_point[1]}:{short_hash([node.start_byte, node.end_byte], 8)}"


def _pragma_id(kernel_id: str, file_rel: str, line: int, raw: str) -> str:
    return f"pragma::{slug(kernel_id)}::{slug(file_rel)}:{int(line)}:{short_hash(raw, 8)}"


def _parse_sources(parser: Any, sources: List[Tuple[str, Path]]) -> List[ParsedSource]:
    parsed: List[ParsedSource] = []
    for file_rel, path in sources:
        text = path.read_text(encoding="utf-8", errors="ignore")
        source = text.encode("utf-8", errors="ignore")
        tree = parser.parse(source)
        parsed.append(ParsedSource(parser=parser, tree=tree, source=source, text=text, file_rel=file_rel, path=path))
    return parsed


def parse_target_source_structure(
    kernel_dir: str,
    dataset_tcl: str,
) -> Dict[str, Any]:
    """Parse current target structure without constructing or consulting a KG."""
    parser = _load_cpp_parser()
    sources = parse_dataset_sources(dataset_tcl, kernel_dir)
    parsed_sources = _parse_sources(parser, sources)
    functions: List[Dict[str, Any]] = []
    function_nodes: List[Tuple[ParsedSource, Any, str]] = []
    known_functions: set[str] = set()
    parse_error_files: List[str] = []

    for parsed in parsed_sources:
        if bool(getattr(parsed.tree.root_node, "has_error", False)):
            parse_error_files.append(parsed.file_rel)
        for node in _walk(parsed.tree.root_node):
            if node.type != "function_definition":
                continue
            name = _function_name(node, parsed.source)
            if not name:
                continue
            body = node.child_by_field_name("body")
            brace_line = _line(body) if body is not None else _line(node)
            functions.append({
                "name": name,
                "file_rel": parsed.file_rel,
                "start_line": _line(node),
                "brace_line": brace_line,
                "end_line": _end_line(node),
            })
            function_nodes.append((parsed, node, name))
            known_functions.add(name)

    loops: List[Dict[str, Any]] = []
    callsites: Dict[str, List[Dict[str, Any]]] = {}
    for parsed, function_node, function_name in function_nodes:
        function_text = parsed.source[
            function_node.start_byte:function_node.end_byte
        ].decode("utf-8", errors="ignore")
        function_has_dataflow = bool(
            re.search(r"#\s*pragma\s+HLS\s+DATAFLOW\b", function_text, re.I)
        )
        for node in _walk(function_node):
            if node is function_node:
                continue
            if node.type in {"for_statement", "while_statement", "do_statement"}:
                label = _loop_label(node, parsed.source)
                source_line = _line(node)
                body = node.child_by_field_name("body")
                condition = _loop_tripcount_expr(node, parsed.source)
                bound_match = re.search(
                    r"(?:<=|<|>=|>)\s*([A-Za-z_][A-Za-z0-9_]*|\d+)",
                    condition,
                )
                tripcount_expr = (
                    str(bound_match.group(1)) if bound_match else condition
                )
                reads: set[str] = set()
                writes: set[str] = set()
                for child in _walk(node):
                    if child.type != "subscript_expression":
                        continue
                    name = _subscript_base(child, parsed.source)
                    if not name:
                        continue
                    reads.add(name)
                    if _is_write_access(child):
                        writes.add(name)
                loops.append({
                    "function": function_name,
                    "label": label or f"loop_L{source_line}",
                    "file_rel": parsed.file_rel,
                    "header_line": source_line,
                    "body_begin_line": (
                        _line(body) + 1
                        if body is not None and body.type == "compound_statement"
                        else _line(body) if body is not None else None
                    ),
                    "end_line": _end_line(node),
                    "is_labeled": bool(label),
                    "kind": _loop_kind(node),
                    "depth": _loop_depth(node),
                    "tripcount_expr": tripcount_expr,
                    "array_reads": sorted(reads),
                    "array_writes": sorted(writes),
                    "body_text": _node_text(node, parsed.source, limit=2000),
                    "function_has_dataflow": function_has_dataflow,
                })
            elif node.type == "call_expression":
                callee = _call_name(node, parsed.source)
                if not callee or callee not in known_functions or callee == function_name:
                    continue
                callsites.setdefault(callee, []).append({
                    "caller": function_name,
                    "file_rel": parsed.file_rel,
                    "line": _line(node),
                    "anchor": _node_text(node, parsed.source),
                })

    if not functions:
        raise RuntimeError(
            "tree-sitter did not discover any target functions; refusing regex fallback"
        )
    return {
        "parser": "tree_sitter_cpp",
        "source_files": [rel for rel, _ in sources],
        "functions": functions,
        "loops": loops,
        "callsites_by_callee": callsites,
        "parse_error_files": sorted(set(parse_error_files)),
    }


def _ast_parent_node_type(node: Any) -> bool:
    return node.type in _AST_NODE_TYPES


def build_program_kg_tree_sitter(
    baseline_root: Path | None,
    out_dir: Path,
    *,
    max_kernels: int = 0,
    task_records: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, int]:
    """Build the baseline program layer, optionally from a frozen task manifest.

    ``task_records`` avoids inferring kernel identities from an on-disk tree.
    This is required for the clean benchmark, whose canonical task IDs and
    baseline directories are intentionally independent of their scale-tier
    layout.
    """
    parser = _load_cpp_parser()
    out = Path(out_dir)
    nodes: Dict[str, Dict[str, Any]] = {}
    edges: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    program_index: Dict[str, Any] = {"kernels": {}, "parser": "tree_sitter_cpp"}

    def add_node(row: Dict[str, Any]) -> None:
        nodes.setdefault(str(row["node_id"]), row)

    def add_edge(row: Dict[str, Any]) -> None:
        key = (
            str(row["src"]),
            str(row["dst"]),
            str(row["type"]),
            str((row.get("properties") or {}).get("relation", "")),
        )
        edges.setdefault(key, row)

    if task_records is None:
        if baseline_root is None:
            raise ValueError("baseline_root is required without task_records")
        task_specs = [
            (kernel_id, kernel_dir, _dataset_tcl_for_kernel(kernel_dir), "")
            for kernel_id, kernel_dir in _find_kernel_dirs(baseline_root)
        ]
    else:
        task_specs = []
        for record in task_records:
            kernel_id = str(record.get("kernel_id") or "")
            kernel_dir = Path(str(record.get("baseline_source") or ""))
            dataset_tcl = Path(str(record.get("dataset_tcl") or ""))
            top_func = str(record.get("top_func") or "")
            if not kernel_id or not kernel_dir.is_dir() or not dataset_tcl.is_file() or not top_func:
                raise ValueError(f"invalid frozen program task record: {record!r}")
            task_specs.append((kernel_id, kernel_dir, dataset_tcl, top_func))
        duplicate_ids = [
            kernel_id for kernel_id in {spec[0] for spec in task_specs}
            if sum(spec[0] == kernel_id for spec in task_specs) != 1
        ]
        if duplicate_ids:
            raise ValueError(f"duplicate frozen program task IDs: {sorted(duplicate_ids)}")

    n_kernels = 0
    for kernel_id, kernel_dir, dataset_tcl, declared_top_func in task_specs:
        if max_kernels and n_kernels >= max_kernels:
            break
        n_kernels += 1
        top_func = declared_top_func or _top_func_from_tcl(dataset_tcl)
        kernel_node = KGId.kernel(kernel_id)
        add_node(_node(
            kernel_node,
            "Kernel",
            {
                "kernel_id": kernel_id,
                "top_func": top_func,
                "kernel_dir": str(kernel_dir),
                "dataset_tcl": str(dataset_tcl),
                "parser": "tree_sitter_cpp",
            },
            {"source": "baseline", "kernel_dir": str(kernel_dir), "dataset_tcl": str(dataset_tcl)},
        ))

        sources = parse_dataset_sources(str(dataset_tcl), str(kernel_dir))
        parsed_sources = _parse_sources(parser, sources)
        program_index["kernels"][kernel_id] = {
            "kernel_node": kernel_node,
            "top_func": top_func,
            "kernel_dir": str(kernel_dir),
            "source_files": [rel for rel, _ in sources],
            "functions": [],
            "parser": "tree_sitter_cpp",
        }

        functions: Dict[Tuple[str, int, int], Tuple[str, str]] = {}
        loop_nodes_by_ast: Dict[Tuple[str, int, int], str] = {}
        array_lookup: Dict[Tuple[str, str], str] = {}

        for ps in parsed_sources:
            file_node = KGId.source_file(kernel_id, ps.file_rel)
            add_node(_node(
                file_node,
                "SourceFile",
                {
                    "kernel_id": kernel_id,
                    "file_rel": ps.file_rel,
                    "path": str(ps.path),
                    "suffix": ps.path.suffix.lower(),
                    "parser": "tree_sitter_cpp",
                },
                {"source": "baseline_source", "file": ps.file_rel, "parser": "tree_sitter_cpp"},
            ))
            add_edge(_edge(kernel_node, file_node, "CONTAINS", {"relation": "has_source_file"}))

            for fn_node in _walk(ps.tree.root_node):
                if fn_node.type != "function_definition":
                    continue
                name = _function_name(fn_node, ps.source)
                if not name:
                    continue
                functions[(ps.file_rel, fn_node.start_byte, fn_node.end_byte)] = (name, KGId.function(kernel_id, name))
                program_index["kernels"][kernel_id]["functions"].append(name)
                fn_kg = KGId.function(kernel_id, name)
                span = _span_node(kernel_id, ps.file_rel, _line(fn_node), _end_line(fn_node), "function")
                add_node(span)
                add_node(_node(
                    fn_kg,
                    "Function",
                    {
                        "kernel_id": kernel_id,
                        "name": name,
                        "file_rel": ps.file_rel,
                        "line_start": _line(fn_node),
                        "brace_line": _line(fn_node),
                        "line_end": _end_line(fn_node),
                        "is_top": bool(top_func and name == top_func),
                        "parser": "tree_sitter_cpp",
                    },
                    {"source": "tree_sitter_cpp", "file": ps.file_rel, "line_start": _line(fn_node), "line_end": _end_line(fn_node)},
                ))
                add_edge(_edge(kernel_node, fn_kg, "CONTAINS", {"relation": "has_function"}))
                add_edge(_edge(file_node, fn_kg, "CONTAINS", {"relation": "defines_function"}))
                add_edge(_edge(fn_kg, span["node_id"], "CONTAINS", {"relation": "has_codespan"}))
                add_edge(_edge(file_node, fn_kg, "AST_PARENT", {"relation": "source_file_function"}))

        for ps in parsed_sources:
            for fn_key, (func_name, fn_kg) in list(functions.items()):
                fn_file, fn_start, fn_end = fn_key
                if fn_file != ps.file_rel:
                    continue
                fn_ast = None
                for n in _walk(ps.tree.root_node):
                    if n.type == "function_definition" and n.start_byte == fn_start and n.end_byte == fn_end:
                        fn_ast = n
                        break
                if fn_ast is None:
                    continue

                for ast in _walk(fn_ast):
                    if ast is fn_ast:
                        continue
                    parent_id = fn_kg
                    cur = getattr(ast, "parent", None)
                    while cur is not None and cur is not fn_ast:
                        if cur.type in {"for_statement", "while_statement", "do_statement"}:
                            key = (ps.file_rel, cur.start_byte, cur.end_byte)
                            parent_id = loop_nodes_by_ast.get(key, parent_id)
                            break
                        if _ast_parent_node_type(cur):
                            parent_id = _ast_node_id(kernel_id, ps.file_rel, cur)
                            break
                        cur = getattr(cur, "parent", None)

                    if ast.type in {"for_statement", "while_statement", "do_statement"}:
                        loop_key = _loop_key(ast, ps.source)
                        loop_kg = KGId.loop(kernel_id, func_name, loop_key)
                        loop_nodes_by_ast[(ps.file_rel, ast.start_byte, ast.end_byte)] = loop_kg
                        span = _span_node(kernel_id, ps.file_rel, _line(ast), _end_line(ast), "loop")
                        add_node(span)
                        add_node(_node(
                            loop_kg,
                            "Loop",
                            {
                                "kernel_id": kernel_id,
                                "function": func_name,
                                "loop_key": loop_key,
                                "label": _loop_label(ast, ps.source),
                                "file_rel": ps.file_rel,
                                "line_start": _line(ast),
                                "line_end": _end_line(ast),
                                "body_begin_line": _line(ast),
                                "is_labeled": bool(_loop_label(ast, ps.source)),
                                "kind": _loop_kind(ast),
                                "depth": _loop_depth(ast),
                                "tripcount_expr": _loop_tripcount_expr(ast, ps.source),
                                "parser": "tree_sitter_cpp",
                            },
                            {"source": "tree_sitter_cpp", "file": ps.file_rel, "line_start": _line(ast), "line_end": _end_line(ast)},
                        ))
                        add_edge(_edge(fn_kg, loop_kg, "CONTAINS", {"relation": "has_loop"}))
                        add_edge(_edge(loop_kg, span["node_id"], "CONTAINS", {"relation": "has_codespan"}))
                        add_edge(_edge(parent_id, loop_kg, "AST_PARENT", {"relation": "ast_parent"}))
                        outer = _nearest_ancestor(ast, {"for_statement", "while_statement", "do_statement"})
                        if outer is not None:
                            outer_key = (ps.file_rel, outer.start_byte, outer.end_byte)
                            outer_id = loop_nodes_by_ast.get(outer_key)
                            if outer_id:
                                add_edge(_edge(outer_id, loop_kg, "LOOP_NESTED_IN", {"relation": "outer_contains_inner"}))

                    elif ast.type == "call_expression":
                        callee = _call_name(ast, ps.source)
                        if not callee:
                            continue
                        call_kg = KGId.callsite(kernel_id, func_name, callee, ps.file_rel, _line(ast))
                        add_node(_node(
                            call_kg,
                            "CallSite",
                            {
                                "kernel_id": kernel_id,
                                "caller": func_name,
                                "callee": callee,
                                "file_rel": ps.file_rel,
                                "line": _line(ast),
                                "anchor": _node_text(ast, ps.source),
                                "parser": "tree_sitter_cpp",
                            },
                            {"source": "tree_sitter_cpp", "file": ps.file_rel, "line_start": _line(ast), "line_end": _end_line(ast)},
                        ))
                        add_edge(_edge(fn_kg, call_kg, "CONTAINS", {"relation": "has_callsite"}))
                        add_edge(_edge(call_kg, KGId.function(kernel_id, callee), "CALLS"))
                        add_edge(_edge(parent_id, call_kg, "AST_PARENT", {"relation": "ast_parent"}))

                    elif ast.type == "subscript_expression":
                        arr_name = _subscript_base(ast, ps.source)
                        if not arr_name:
                            continue
                        arr_kg = array_lookup.get((func_name, arr_name))
                        if not arr_kg:
                            arr_kg = KGId.array(kernel_id, func_name, arr_name, "accessed")
                            array_lookup[(func_name, arr_name)] = arr_kg
                            add_node(_node(
                                arr_kg,
                                "Array",
                                {
                                    "kernel_id": kernel_id,
                                    "function": func_name,
                                    "name": arr_name,
                                    "scope": "accessed",
                                    "file_rel": ps.file_rel,
                                    "line": _line(ast),
                                    "anchor": arr_name,
                                    "parser": "tree_sitter_cpp",
                                },
                                {"source": "tree_sitter_cpp", "file": ps.file_rel, "line_start": _line(ast)},
                            ))
                            add_edge(_edge(fn_kg, arr_kg, "CONTAINS", {"relation": "has_array"}))
                        acc_kg = _array_access_id(kernel_id, func_name, ps.file_rel, arr_name, ast)
                        access_mode = "write" if _is_write_access(ast) else "read"
                        add_node(_node(
                            acc_kg,
                            "ArrayAccess",
                            {
                                "kernel_id": kernel_id,
                                "function": func_name,
                                "array_name": arr_name,
                                "file_rel": ps.file_rel,
                                "line": _line(ast),
                                "column": int(ast.start_point[1]),
                                "access_mode": access_mode,
                                "expr": _node_text(ast, ps.source),
                                "parser": "tree_sitter_cpp",
                            },
                            {"source": "tree_sitter_cpp", "file": ps.file_rel, "line_start": _line(ast), "line_end": _end_line(ast)},
                        ))
                        add_edge(_edge(parent_id, acc_kg, "AST_PARENT", {"relation": "ast_parent"}))
                        loop = _nearest_ancestor(ast, {"for_statement", "while_statement", "do_statement"})
                        src = fn_kg
                        if loop is not None:
                            src = loop_nodes_by_ast.get((ps.file_rel, loop.start_byte, loop.end_byte), fn_kg)
                        if access_mode == "write":
                            add_edge(_edge(src, arr_kg, "WRITES", {"array": arr_name}))
                            add_edge(_edge(acc_kg, arr_kg, "WRITES", {"array": arr_name}))
                        else:
                            add_edge(_edge(src, arr_kg, "READS", {"array": arr_name}))
                            add_edge(_edge(acc_kg, arr_kg, "READS", {"array": arr_name}))

                    elif _ast_parent_node_type(ast):
                        ast_kg = _ast_node_id(kernel_id, ps.file_rel, ast)
                        add_node(_node(
                            ast_kg,
                            "AstNode",
                            {
                                "kernel_id": kernel_id,
                                "file_rel": ps.file_rel,
                                "function": func_name,
                                "ast_type": ast.type,
                                "line_start": _line(ast),
                                "line_end": _end_line(ast),
                                "column": int(ast.start_point[1]),
                                "text": _node_text(ast, ps.source),
                                "parser": "tree_sitter_cpp",
                            },
                            {"source": "tree_sitter_cpp", "file": ps.file_rel, "line_start": _line(ast), "line_end": _end_line(ast)},
                        ))
                        add_edge(_edge(parent_id, ast_kg, "AST_PARENT", {"relation": "ast_parent"}))

        for ps in parsed_sources:
            lines = ps.text.splitlines()
            for idx, line in enumerate(lines, start=1):
                if not _PRAGMA_RE.match(line):
                    continue
                prag_kg = _pragma_id(kernel_id, ps.file_rel, idx, line.strip())
                add_node(_node(
                    prag_kg,
                    "Pragma",
                    {
                        "kernel_id": kernel_id,
                        "file_rel": ps.file_rel,
                        "line": idx,
                        "raw": line.strip(),
                        "parser": "line_scan_after_tree_sitter",
                    },
                    {"source": "baseline_source", "file": ps.file_rel, "line_start": idx},
                ))
                nearest: Tuple[int, str] | None = None
                for node_id, row in nodes.items():
                    if row.get("type") not in {"Function", "Loop", "Array"}:
                        continue
                    props = row.get("properties") or {}
                    if props.get("kernel_id") != kernel_id or props.get("file_rel") != ps.file_rel:
                        continue
                    line_start = int(props.get("line_start") or props.get("line") or 0)
                    if line_start > idx and (nearest is None or line_start < nearest[0]):
                        nearest = (line_start, node_id)
                file_node = KGId.source_file(kernel_id, ps.file_rel)
                add_edge(_edge(file_node, prag_kg, "AST_PARENT", {"relation": "source_file_pragma"}))
                if nearest:
                    add_edge(_edge(prag_kg, nearest[1], "NEXT_SYNTAX", {"line_distance": nearest[0] - idx}))
                    add_edge(_edge(prag_kg, nearest[1], "BINDS_TO", {"line_distance": nearest[0] - idx}))

        program_index["kernels"][kernel_id]["functions"] = sorted(set(program_index["kernels"][kernel_id]["functions"]))

    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "program_nodes.jsonl", nodes.values())
    write_jsonl(out / "program_edges.jsonl", edges.values())
    (out / "program_index.json").write_text(json.dumps(program_index, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")

    meta_path = out / "kg_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        meta = {}
    meta["program_graph"] = {
        "nodes": len(nodes),
        "edges": len(edges),
        "kernels": n_kernels,
        "parser": "tree_sitter_cpp",
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    return {"nodes": len(nodes), "edges": len(edges), "kernels": n_kernels, "parser": "tree_sitter_cpp"}
