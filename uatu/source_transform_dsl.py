from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple


ALLOWED_SOURCE_TRANSFORM_KINDS = {
    "none",
    "loop_interchange",
    "loop_tiling",
    "local_buffering",
    "producer_consumer_dataflow",
    "reduction_tree",
    "function_inline_boundary",
}

EXECUTABLE_SOURCE_TRANSFORM_KINDS = {
    "loop_interchange",
    "loop_tiling",
    "local_buffering",
    "reduction_tree",
}

RESERVED_FUNCTION_NAMES = {"if", "for", "while", "switch", "catch"}

FUNC_RE = re.compile(
    r"""
    ^[ \t]*
    (?P<prefix>[A-Za-z_~][\w:\<\>\s\*&,\[\]]*?)
    \b(?P<name>[A-Za-z_]\w*)
    \s*
    \(
        (?P<params>[^;{}]*)
    \)
    \s*
    \{
    """,
    re.X | re.S | re.M,
)

LOOP_RE = re.compile(
    r"""
    (?P<label>[A-Za-z_]\w*\s*:\s*)?
    \bfor\s*
    \(
        \s*(?:(?:int|long|size_t|unsigned\s+int|unsigned)\s+)?
        (?P<var>[A-Za-z_]\w*)\s*=\s*(?P<init>[^;{}]+?)\s*;
        \s*(?P=var)\s*<\s*(?P<bound>[^;{}]+?)\s*;
        \s*(?:
            (?P=var)\s*\+\+
            |\+\+\s*(?P=var)
            |(?P=var)\s*\+=\s*(?P<step>\d+)
        )\s*
    \)
    \s*\{
    """,
    re.X | re.S,
)

ARRAY_ACCESS_RE = re.compile(r"\b([A-Za-z_]\w*)\s*((?:\[[^\]]+\]\s*)+)")
ACCUM_RE = re.compile(
    r"^\s*(?P<lhs>[A-Za-z_]\w*(?:\s*\[[^\]]+\]\s*)+)\s*\+=\s*(?P<rhs>.+?)\s*;\s*$",
    re.S,
)
ASSIGN_RE = re.compile(
    r"^\s*(?P<lhs>[A-Za-z_]\w*(?:\s*\[[^\]]+\]\s*)+)\s*=\s*(?P<rhs>.+?)\s*;\s*$",
    re.S,
)
STORE_ASSIGN_LINE_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<array>[A-Za-z_]\w*)\s*\[\s*(?P<index>[^\]]+)\s*\]\s*=\s*(?P<rhs>.+?)\s*;\s*$"
)
IDENT_RE = re.compile(r"\b[A-Za-z_]\w*\b")
SAFE_ID_RE = re.compile(r"^[A-Za-z_]\w*$")


@dataclass(frozen=True)
class FunctionRegion:
    name: str
    body_start: int
    body_end: int


@dataclass(frozen=True)
class LoopRegion:
    label: str
    var: str
    init: str
    bound: str
    step: int
    full_start: int
    body_start: int
    body_end: int
    full_end: int
    line: int


@dataclass(frozen=True)
class ReductionNest:
    function: str
    loops: Tuple[LoopRegion, LoopRegion, LoopRegion]
    lhs: str
    rhs: str
    output_vars: Tuple[str, ...]
    reduction_var: str
    full_start: int
    full_end: int
    line: int


def discover_source_transform_preflight(
    code_overrides: Dict[str, str],
) -> List[Dict[str, Any]]:
    """Return source-confirmed reduction regions accepted by the DSL matcher."""
    matches: List[Dict[str, Any]] = []
    for file_rel, source in code_overrides.items():
        stripped = strip_comments_keep_layout(source)
        for function in _find_functions(stripped):
            for nest in _find_reduction_nests(source, stripped, function):
                matches.append({
                    "kind": "reduction_tree",
                    "file_rel": file_rel,
                    "function": function.name,
                    "line": nest.line,
                    "loop_order": [loop.var for loop in nest.loops],
                    "reduction_variable": nest.reduction_var,
                })
    return matches


@dataclass(frozen=True)
class FixedLaneStore:
    array: str
    stride: str
    lane: int
    rhs: str
    start: int
    end: int
    indent: str


@dataclass(frozen=True)
class FixedLaneStoreGroup:
    array: str
    stride: str
    lanes: Tuple[int, ...]
    stores: Tuple[FixedLaneStore, ...]
    element_type: str
    buffer_name: str


def source_transform_plan_audit(plan: Any) -> Dict[str, Any]:
    normalized = normalize_source_transform_plan(plan)
    kind = normalized["kind"]
    valid = bool(normalized["valid"])
    return {
        "present": kind != "none",
        "kind": kind if kind in ALLOWED_SOURCE_TRANSFORM_KINDS else "invalid",
        "valid": valid,
        "executor_available": kind in EXECUTABLE_SOURCE_TRANSFORM_KINDS,
        "reason": normalized["reason"],
        "targets": normalized["targets"],
        "parameters": normalized["parameters"],
        "legality_checks": normalized["legality_checks"],
    }


def normalize_source_transform_plan(plan: Any) -> Dict[str, Any]:
    if not isinstance(plan, dict):
        return {
            "kind": "none",
            "targets": [],
            "parameters": [],
            "legality_checks": [],
            "valid": True,
            "reason": "no source transform plan",
        }
    kind = str(plan.get("kind") or "none").strip()
    targets = plan.get("targets") or []
    parameters = plan.get("parameters") or []
    legality_checks = plan.get("legality_checks") or []
    valid = True
    reason = "source transform plan accepted for static validation"
    if kind not in ALLOWED_SOURCE_TRANSFORM_KINDS:
        valid = False
        reason = f"unsupported source transform kind: {kind}"
    if not isinstance(targets, list) or not all(isinstance(x, str) and x.strip() for x in targets):
        valid = False
        reason = "source transform targets must be a non-empty string list" if kind != "none" else "no source transform requested"
    if kind == "none":
        valid = isinstance(targets, list) and isinstance(parameters, list) and isinstance(legality_checks, list)
        return {
            "kind": "none",
            "targets": [],
            "parameters": [],
            "legality_checks": [],
            "valid": bool(valid),
            "reason": "no source transform requested",
        }
    if not isinstance(parameters, list):
        valid = False
        reason = "source transform parameters must be a list"
        parameters = []
    if not isinstance(legality_checks, list) or not all(isinstance(x, str) and x.strip() for x in legality_checks):
        valid = False
        reason = "non-none source transform requires explicit legality_checks"
    return {
        "kind": kind,
        "targets": [str(x).strip() for x in targets if str(x).strip()] if isinstance(targets, list) else [],
        "parameters": [x for x in parameters if isinstance(x, dict)] if isinstance(parameters, list) else [],
        "legality_checks": [str(x).strip() for x in legality_checks if str(x).strip()] if isinstance(legality_checks, list) else [],
        "valid": bool(valid),
        "reason": reason,
    }


def execute_source_transform_plan(
    code_overrides: Dict[str, str],
    plan: Any,
    *,
    action_graph: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Execute a conservative source-transform DSL plan on in-memory sources.

    The executor intentionally supports only transforms whose preconditions can
    be checked locally. Unsupported or unmatched plans are logged as audits and
    leave the source unchanged; CSim/HLS validation remains the acceptance gate
    for changed candidates.
    """
    normalized = normalize_source_transform_plan(plan)
    audit = source_transform_plan_audit(normalized)
    kind = normalized["kind"]
    before_hash = _hash_code_map(code_overrides)
    manifest: Dict[str, Any] = {
        "dsl_version": "generic_source_transform_dsl_v1",
        "kind": kind,
        "targets": normalized["targets"],
        "parameters": normalized["parameters"],
        "legality_checks": normalized["legality_checks"],
        "candidate_family": f"dsl_{kind}" if kind != "none" else None,
        "changed_files": [],
        "transformed_regions": [],
        "static_checks": [],
        "executor_available": kind in EXECUTABLE_SOURCE_TRANSFORM_KINDS,
    }

    if kind == "none" or not normalized["valid"]:
        manifest["reason"] = normalized["reason"]
        return _result(code_overrides, audit, manifest, changed=False, before_hash=before_hash)

    if kind not in EXECUTABLE_SOURCE_TRANSFORM_KINDS:
        audit = dict(audit)
        audit["executor_available"] = False
        audit["reason"] = (
            "source transform kind is schema-valid but not executed by the conservative static executor"
        )
        manifest["reason"] = audit["reason"]
        manifest["static_checks"].append({
            "kind": kind,
            "status": "not_executed",
            "reason": audit["reason"],
        })
        return _result(code_overrides, audit, manifest, changed=False, before_hash=before_hash)

    targets = _target_constraints(normalized["targets"], action_graph or [])
    factor = _bounded_factor(_parameter_value(normalized["parameters"], {"factor", "unroll_factor", "tile_factor"}), default=4)
    rewritten = dict(code_overrides)
    changed_files: List[str] = []
    transformed_regions: List[Dict[str, Any]] = []
    static_checks: List[Dict[str, Any]] = []

    for file_rel, source in code_overrides.items():
        new_source, file_regions, file_checks = _execute_on_source(
            source,
            file_rel=file_rel,
            kind=kind,
            targets=targets,
            factor=factor,
        )
        static_checks.extend(file_checks)
        if new_source != source:
            rewritten[file_rel] = new_source
            changed_files.append(file_rel)
            transformed_regions.extend(file_regions)
            break

    manifest["changed_files"] = changed_files
    manifest["transformed_regions"] = transformed_regions
    manifest["static_checks"] = static_checks
    if not changed_files:
        manifest["reason"] = "no source region matched the conservative static legality checks"
        audit = dict(audit)
        audit["reason"] = manifest["reason"]
    else:
        manifest["reason"] = "source transform applied; candidate must pass CSim/HLS before scoring"
        audit = dict(audit)
        audit["reason"] = manifest["reason"]
        audit["changed"] = True
    return _result(rewritten, audit, manifest, changed=bool(changed_files), before_hash=before_hash)


def _result(
    code_overrides: Dict[str, str],
    audit: Dict[str, Any],
    manifest: Dict[str, Any],
    *,
    changed: bool,
    before_hash: str,
) -> Dict[str, Any]:
    after_hash = _hash_code_map(code_overrides)
    manifest = {
        key: value
        for key, value in manifest.items()
        if value not in (None, "", [], {})
    }
    manifest["changed"] = bool(changed)
    manifest["sha_before"] = before_hash
    manifest["sha_after"] = after_hash
    audit = dict(audit)
    audit["changed"] = bool(changed)
    audit["signature"] = _source_transform_signature(manifest)
    return {
        "code_overrides": code_overrides,
        "audit": audit,
        "manifest": manifest,
        "changed": bool(changed),
        "signature": audit["signature"] if changed else "",
    }


def _execute_on_source(
    source: str,
    *,
    file_rel: str,
    kind: str,
    targets: Dict[str, Set[str]],
    factor: int,
) -> Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]:
    stripped = strip_comments_keep_layout(source)
    functions = list(_find_functions(stripped))
    out_checks: List[Dict[str, Any]] = []
    for function in functions:
        if targets["functions"] and function.name not in targets["functions"]:
            continue
        nests = _find_reduction_nests(source, stripped, function)
        matched_reduction_target = False
        if not nests:
            out_checks.append({
                "file_rel": file_rel,
                "function": function.name,
                "status": "no_legal_reduction_nest",
                "reason": "no perfect three-level loop nest with a single array += reduction was found",
            })
        else:
            for nest in nests:
                if not _loop_matches_targets(function.name, nest.loops[0], targets["loop_uids"]):
                    continue
                matched_reduction_target = True
                if kind == "loop_interchange":
                    replacement, check = _rewrite_loop_interchange(nest)
                elif kind == "loop_tiling":
                    replacement, check = _rewrite_loop_tiling(nest, factor=factor)
                else:
                    replacement, check = _rewrite_reduction_tree(nest, factor=factor, transform_kind=kind)
                check.update({
                    "file_rel": file_rel,
                    "function": function.name,
                    "line": nest.line,
                    "kind": kind,
                })
                out_checks.append(check)
                if not replacement:
                    continue
                new_source = source[: nest.full_start] + replacement + source[nest.full_end :]
                region = {
                    "file_rel": file_rel,
                    "function": function.name,
                    "line": nest.line,
                    "label": nest.loops[0].label,
                    "kind": kind,
                    "loop_order_before": [loop.var for loop in nest.loops],
                    "loop_order_after": _canonical_loop_order(nest),
                    "reduction_var": nest.reduction_var,
                    "output_vars": list(nest.output_vars),
                    "factor": factor if kind in {"loop_tiling", "local_buffering", "reduction_tree"} else None,
                }
                return new_source, [{k: v for k, v in region.items() if v not in (None, "", [], {})}], out_checks
        if kind == "local_buffering":
            buffered_source, buffered_regions, buffered_checks = _rewrite_fixed_lane_store_buffering(
                source,
                stripped,
                file_rel=file_rel,
                function=function,
                loop_uids=targets["loop_uids"],
            )
            out_checks.extend(buffered_checks)
            if buffered_source != source:
                return buffered_source, buffered_regions, out_checks
        elif targets["loop_uids"] and not matched_reduction_target and nests:
            out_checks.append({
                "file_rel": file_rel,
                "function": function.name,
                "status": "target_not_matched",
                "reason": "legal reduction nests exist, but none matched the requested loop target",
            })
    return source, [], out_checks


def _rewrite_loop_interchange(nest: ReductionNest) -> Tuple[str, Dict[str, Any]]:
    ordered = _ordered_loops(nest)
    if [loop.var for loop in ordered] == [loop.var for loop in nest.loops]:
        return "", {
            "status": "not_changed",
            "reason": "loop nest already has output loops outside the reduction loop",
            "loop_order": [loop.var for loop in nest.loops],
        }
    stmt = f"{_indent(3)}{nest.lhs} += {nest.rhs};"
    replacement = _render_nested_loops(ordered, stmt)
    return replacement, {
        "status": "passed",
        "reason": "perfect reduction nest can be reordered because the reduction variable is absent from output indexes",
        "loop_order_before": [loop.var for loop in nest.loops],
        "loop_order_after": [loop.var for loop in ordered],
    }


def _rewrite_loop_tiling(
    nest: ReductionNest,
    *,
    factor: int,
) -> Tuple[str, Dict[str, Any]]:
    ordered = _ordered_loops(nest)
    outer0, outer1, reduction = ordered
    loop_vars = {loop.var for loop in ordered}
    if any(
        _identifier_used(loop.init + " " + loop.bound, other)
        for loop in (outer0, outer1)
        for other in loop_vars
    ):
        return "", {
            "status": "failed",
            "reason": "output-loop bounds are not rectangular and independent",
        }
    used = loop_vars | set(IDENT_RE.findall(nest.lhs + " " + nest.rhs))
    tile0 = _unique_name(f"{outer0.var}_tile", used)
    used.add(tile0)
    tile1 = _unique_name(f"{outer1.var}_tile", used)
    lines = [
        f"for (int {tile0} = {outer0.init}; {tile0} < {outer0.bound}; {tile0} += {factor}) {{",
        f"{_indent(1)}for (int {tile1} = {outer1.init}; {tile1} < {outer1.bound}; {tile1} += {factor}) {{",
        f"{_indent(2)}for (int {outer0.var} = {tile0}; {outer0.var} < {outer0.bound} && {outer0.var} < {tile0} + {factor}; {outer0.var}++) {{",
        f"{_indent(3)}for (int {outer1.var} = {tile1}; {outer1.var} < {outer1.bound} && {outer1.var} < {tile1} + {factor}; {outer1.var}++) {{",
        f"{_indent(4)}for (int {reduction.var} = {reduction.init}; {reduction.var} < {reduction.bound}; {reduction.var}++) {{",
        f"{_indent(5)}{nest.lhs} += {nest.rhs};",
        f"{_indent(4)}}}",
        f"{_indent(3)}}}",
        f"{_indent(2)}}}",
        f"{_indent(1)}}}",
        "}",
    ]
    return "\n".join(lines), {
        "status": "passed",
        "reason": "perfect rectangular output loops can be tiled without reordering the reduction",
        "factor": factor,
        "loop_order": [loop.var for loop in ordered],
    }


def _rewrite_reduction_tree(
    nest: ReductionNest,
    *,
    factor: int,
    transform_kind: str,
) -> Tuple[str, Dict[str, Any]]:
    ordered = _ordered_loops(nest)
    if len(ordered) != 3 or ordered[-1].var != nest.reduction_var:
        return "", {
            "status": "failed",
            "reason": "unable to identify two output loops plus one innermost reduction loop",
        }
    scalar_type = _infer_scalar_type(nest.lhs, nest.rhs)
    lane = _unique_name("rag_lane", {loop.var for loop in ordered} | set(IDENT_RE.findall(nest.lhs + " " + nest.rhs)))
    chunk = _unique_name(f"{nest.reduction_var}_blk", {loop.var for loop in ordered} | {lane})
    partial = _unique_name("rag_partial", set(IDENT_RE.findall(nest.lhs + " " + nest.rhs)) | {lane, chunk})
    red_loop = ordered[-1]
    rhs_with_chunk = _replace_identifier(nest.rhs, red_loop.var, f"({chunk} + {lane})")
    lines = [
        f"{_indent(2)}{scalar_type} {partial}[{factor}];",
        f"{_indent(2)}#pragma HLS ARRAY_PARTITION variable={partial} complete dim=1",
        f"{_indent(2)}rag_{red_loop.var}_init: for (int {lane} = 0; {lane} < {factor}; {lane}++) {{",
        f"{_indent(3)}#pragma HLS UNROLL",
        f"{_indent(3)}{partial}[{lane}] = ({scalar_type})0;",
        f"{_indent(2)}}}",
        f"{_indent(2)}rag_{red_loop.var}_chunks: for (int {chunk} = {red_loop.init}; {chunk} < {red_loop.bound}; {chunk} += {factor}) {{",
        f"{_indent(3)}#pragma HLS PIPELINE II=1",
        f"{_indent(3)}rag_{red_loop.var}_lanes: for (int {lane} = 0; {lane} < {factor}; {lane}++) {{",
        f"{_indent(4)}#pragma HLS UNROLL",
        f"{_indent(4)}if (({chunk} + {lane}) < {red_loop.bound}) {{",
        f"{_indent(5)}{partial}[{lane}] += {rhs_with_chunk};",
        f"{_indent(4)}}}",
        f"{_indent(3)}}}",
        f"{_indent(2)}}}",
        f"{_indent(2)}rag_{red_loop.var}_reduce: for (int {lane} = 0; {lane} < {factor}; {lane}++) {{",
        f"{_indent(3)}#pragma HLS UNROLL",
        f"{_indent(3)}{nest.lhs} += {partial}[{lane}];",
        f"{_indent(2)}}}",
    ]
    replacement = _render_nested_loops(ordered[:2], "\n".join(lines))
    return replacement, {
        "status": "passed",
        "reason": (
            "perfect array reduction nest rewritten as local partial sums; reassociation is accepted only if CSim passes"
        ),
        "transform_kind": transform_kind,
        "factor": factor,
        "loop_order_before": [loop.var for loop in nest.loops],
        "loop_order_after": [loop.var for loop in ordered[:2]] + [f"{red_loop.var}_chunk", "lane"],
    }


def _find_reduction_nests(
    original: str,
    stripped: str,
    function: FunctionRegion,
) -> List[ReductionNest]:
    nests: List[ReductionNest] = []
    pos = function.body_start
    while pos < function.body_end:
        outer = _parse_loop(stripped, pos, function.body_end, require_clean_prefix=False, original=original)
        if outer is None:
            break
        middle = _only_child_loop(stripped, outer, original)
        inner = _only_child_loop(stripped, middle, original) if middle is not None else None
        if middle is not None and inner is not None and _body_has_only_statement(stripped, inner):
            stmt = original[inner.body_start : inner.body_end].strip()
            match = ACCUM_RE.match(_strip_pragma_lines(strip_comments_keep_layout(stmt)).strip())
            if match:
                lhs = _compact_expr(match.group("lhs"))
                rhs = _compact_expr(match.group("rhs"))
                loop_vars = tuple(loop.var for loop in (outer, middle, inner))
                analysis = _analyze_reduction(lhs, rhs, loop_vars)
                if analysis:
                    nests.append(
                        ReductionNest(
                            function=function.name,
                            loops=(outer, middle, inner),
                            lhs=lhs,
                            rhs=rhs,
                            output_vars=analysis[0],
                            reduction_var=analysis[1],
                            full_start=outer.full_start,
                            full_end=outer.full_end,
                            line=outer.line,
                        )
                    )
        pos = max(outer.full_end, outer.full_start + 1)
    return nests


def _rewrite_fixed_lane_store_buffering(
    source: str,
    stripped: str,
    *,
    file_rel: str,
    function: FunctionRegion,
    loop_uids: Set[str],
) -> Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]:
    checks: List[Dict[str, Any]] = []
    used = set(IDENT_RE.findall(source))
    pos = function.body_start
    while pos < function.body_end:
        loop = _parse_loop(stripped, pos, function.body_end, require_clean_prefix=False, original=source)
        if loop is None:
            break
        pos = max(loop.full_end, loop.full_start + 1)
        if not _loop_matches_targets(function.name, loop, loop_uids):
            continue
        check_base = {
            "file_rel": file_rel,
            "function": function.name,
            "line": loop.line,
            "label": loop.label,
            "kind": "local_buffering",
            "transform_subkind": "fixed_lane_store_buffering",
        }
        if _compact_expr(loop.init) != "0":
            checks.append({
                **check_base,
                "status": "failed",
                "reason": "fixed-lane store buffering only handles zero-based loops",
            })
            continue
        if not _simple_static_expr(loop.bound):
            checks.append({
                **check_base,
                "status": "failed",
                "reason": "loop bound is not a simple static expression usable for local buffer sizing",
            })
            continue
        groups, reason = _find_fixed_lane_store_groups(source, stripped, loop, used)
        if not groups:
            checks.append({
                **check_base,
                "status": "no_legal_fixed_lane_store_group",
                "reason": reason,
            })
            continue
        checks.append({
            **check_base,
            "status": "passed",
            "reason": "fixed-lane strided stores can be redirected to local banked buffers with loop-after copy-out",
            "arrays": [group.array for group in groups],
            "lanes": {group.array: list(group.lanes) for group in groups},
        })
        loop_source = source[loop.full_start : loop.full_end]
        replacements: List[Tuple[int, int, str]] = []
        for group in groups:
            for store in group.stores:
                newline = "\n" if store.end > store.start and source[store.end - 1] == "\n" else ""
                replacement = (
                    f"{store.indent}{group.buffer_name}[{store.lane}][{loop.var}] = {store.rhs.strip()};"
                    f"{newline}"
                )
                replacements.append((store.start - loop.full_start, store.end - loop.full_start, replacement))
        for start, end, replacement in sorted(replacements, reverse=True):
            loop_source = loop_source[:start] + replacement + loop_source[end:]
        indent = _line_indent_at(source, loop.full_start)
        declarations = _render_fixed_lane_buffer_declarations(groups, loop, indent)
        copy_out = _render_fixed_lane_copy_out(groups, loop, indent, used)
        new_source = source[: loop.full_start] + declarations + loop_source + copy_out + source[loop.full_end :]
        region = {
            "file_rel": file_rel,
            "function": function.name,
            "line": loop.line,
            "label": loop.label,
            "kind": "local_buffering",
            "transform_subkind": "fixed_lane_store_buffering",
            "loop_var": loop.var,
            "loop_bound": loop.bound,
            "arrays": [
                {
                    "name": group.array,
                    "stride": group.stride,
                    "lanes": list(group.lanes),
                    "buffer": group.buffer_name,
                    "element_type": group.element_type,
                }
                for group in groups
            ],
        }
        return new_source, [region], checks
    if loop_uids:
        checks.append({
            "file_rel": file_rel,
            "function": function.name,
            "status": "target_not_matched",
            "kind": "local_buffering",
            "transform_subkind": "fixed_lane_store_buffering",
            "reason": "no loop in this function matched the requested loop target",
        })
    return source, [], checks


def _find_fixed_lane_store_groups(
    source: str,
    stripped: str,
    loop: LoopRegion,
    used: Set[str],
) -> Tuple[List[FixedLaneStoreGroup], str]:
    body = source[loop.body_start : loop.body_end]
    stripped_body = stripped[loop.body_start : loop.body_end]
    grouped: Dict[Tuple[str, str], List[FixedLaneStore]] = {}
    offset = 0
    for line in body.splitlines(keepends=True):
        stripped_line = strip_comments_keep_layout(line).rstrip("\n")
        match = STORE_ASSIGN_LINE_RE.match(stripped_line)
        line_start = loop.body_start + offset
        line_end = line_start + len(line)
        offset += len(line)
        if not match:
            continue
        parsed = _parse_fixed_lane_store_index(match.group("index"), loop.var)
        if parsed is None:
            continue
        lane, stride = parsed
        store = FixedLaneStore(
            array=match.group("array"),
            stride=stride,
            lane=lane,
            rhs=_compact_expr(match.group("rhs")),
            start=line_start,
            end=line_end,
            indent=match.group("indent"),
        )
        grouped.setdefault((store.array, store.stride), []).append(store)
    if not grouped:
        return [], "no one-line assignments of the form array[lane*stride + loop_var] = expr were found"

    out: List[FixedLaneStoreGroup] = []
    rejection_reasons: List[str] = []
    for (array, stride), stores in sorted(grouped.items()):
        lanes = tuple(sorted(store.lane for store in stores))
        if len(set(lanes)) != len(lanes):
            rejection_reasons.append(f"{array}: duplicate lane stores")
            continue
        if len(lanes) < 2 or len(lanes) > 16:
            rejection_reasons.append(f"{array}: lane count {len(lanes)} is outside the conservative 2..16 range")
            continue
        if lanes != tuple(range(lanes[-1] + 1)):
            rejection_reasons.append(f"{array}: lanes are not contiguous from zero")
            continue
        element_type = _infer_array_element_type(source, array)
        if not element_type:
            rejection_reasons.append(f"{array}: unable to infer array element type")
            continue
        masked_body = _mask_ranges(
            stripped_body,
            [(store.start - loop.body_start, store.end - loop.body_start) for store in stores],
        )
        if re.search(rf"\b{re.escape(array)}\s*\[", masked_body):
            rejection_reasons.append(f"{array}: array is also referenced inside the loop body")
            continue
        buffer_name = _unique_name(f"rag_{array}_lanebuf", used)
        used.add(buffer_name)
        out.append(
            FixedLaneStoreGroup(
                array=array,
                stride=stride,
                lanes=lanes,
                stores=tuple(sorted(stores, key=lambda item: item.start)),
                element_type=element_type,
                buffer_name=buffer_name,
            )
        )
    if not out:
        return [], "; ".join(rejection_reasons) if rejection_reasons else "no fixed-lane store groups passed safety checks"
    return out, "matched fixed-lane store groups"


def _parse_fixed_lane_store_index(index_expr: str, loop_var: str) -> Optional[Tuple[int, str]]:
    expr = re.sub(r"\s+", "", index_expr)
    var = re.escape(loop_var)
    atom = r"[A-Za-z_]\w*|\d+"
    patterns = [
        rf"(?P<lane>\d+)\*(?P<stride>{atom})\+{var}",
        rf"(?P<stride>{atom})\*(?P<lane>\d+)\+{var}",
        rf"{var}\+(?P<lane>\d+)\*(?P<stride>{atom})",
        rf"{var}\+(?P<stride>{atom})\*(?P<lane>\d+)",
    ]
    for pattern in patterns:
        match = re.fullmatch(pattern, expr)
        if not match:
            continue
        try:
            lane = int(match.group("lane"))
        except (TypeError, ValueError):
            return None
        stride = match.group("stride")
        if lane < 0 or not _simple_static_expr(stride):
            return None
        return lane, stride
    return None


def _render_fixed_lane_buffer_declarations(
    groups: Sequence[FixedLaneStoreGroup],
    loop: LoopRegion,
    indent: str,
) -> str:
    lines: List[str] = []
    for group in groups:
        lines.append(f"{indent}{group.element_type} {group.buffer_name}[{len(group.lanes)}][{loop.bound}];")
        lines.append(f"{indent}#pragma HLS ARRAY_PARTITION variable={group.buffer_name} complete dim=1")
    return "\n".join(lines) + "\n" if lines else ""


def _render_fixed_lane_copy_out(
    groups: Sequence[FixedLaneStoreGroup],
    loop: LoopRegion,
    indent: str,
    used: Set[str],
) -> str:
    lines: List[str] = []
    for group in groups:
        idx_var = _unique_name(f"rag_{loop.var}", used)
        used.add(idx_var)
        lane_var = _unique_name("rag_lane", used)
        used.add(lane_var)
        label = _unique_name(f"rag_{group.array}_copy", used)
        used.add(label)
        lines.extend([
            f"{indent}{label}_{loop.var}: for (int {idx_var} = 0; {idx_var} < {loop.bound}; {idx_var}++) {{",
            f"{indent}    #pragma HLS PIPELINE II=1",
            f"{indent}    {label}_lane: for (int {lane_var} = 0; {lane_var} < {len(group.lanes)}; {lane_var}++) {{",
            f"{indent}        #pragma HLS UNROLL",
            (
                f"{indent}        {group.array}[{lane_var}*{group.stride} + {idx_var}] = "
                f"{group.buffer_name}[{lane_var}][{idx_var}];"
            ),
            f"{indent}    }}",
            f"{indent}}}",
        ])
    return "\n" + "\n".join(lines) + "\n" if lines else ""


def _mask_ranges(text: str, ranges: Sequence[Tuple[int, int]]) -> str:
    chars = list(text)
    for start, end in ranges:
        for idx in range(max(0, start), min(len(chars), end)):
            if chars[idx] != "\n":
                chars[idx] = " "
    return "".join(chars)


def _infer_array_element_type(source: str, array: str) -> str:
    array_re = re.escape(array)
    pattern = re.compile(
        rf"(?P<type>(?:const\s+|volatile\s+|static\s+|unsigned\s+|signed\s+)*"
        rf"[A-Za-z_]\w*(?:\s*<[^;\n()]*>)?(?:\s*[*&])?)\s+"
        rf"{array_re}\s*(?:\[[^\]]*\])+"
    )
    matches = list(pattern.finditer(source))
    if not matches:
        return ""
    element_type = _compact_expr(matches[0].group("type"))
    if element_type in RESERVED_FUNCTION_NAMES:
        return ""
    return element_type


def _simple_static_expr(expr: str) -> bool:
    compact = re.sub(r"\s+", "", str(expr or ""))
    if not compact:
        return False
    atom = r"(?:[A-Za-z_]\w*|\d+)"
    return bool(re.fullmatch(rf"{atom}(?:[\+\-\*/]{atom})*", compact))


def _analyze_reduction(lhs: str, rhs: str, loop_vars: Sequence[str]) -> Optional[Tuple[Tuple[str, ...], str]]:
    lhs_indices = " ".join(_array_index_exprs(lhs))
    lhs_vars = {var for var in loop_vars if _identifier_used(lhs_indices, var)}
    rhs_vars = {var for var in loop_vars if _identifier_used(rhs, var)}
    reduction_vars = [var for var in loop_vars if var not in lhs_vars and var in rhs_vars]
    if len(reduction_vars) != 1:
        return None
    output_vars = tuple(var for var in loop_vars if var != reduction_vars[0])
    if not all(var in lhs_vars for var in output_vars):
        return None
    lhs_array = _array_name(lhs)
    rhs_arrays = [name for name, _ in _array_accesses(rhs)]
    if lhs_array and lhs_array in rhs_arrays:
        return None
    return output_vars, reduction_vars[0]


def _only_child_loop(stripped: str, parent: Optional[LoopRegion], original: str) -> Optional[LoopRegion]:
    if parent is None:
        return None
    child = _parse_loop(stripped, parent.body_start, parent.body_end, require_clean_prefix=True, original=original)
    if child is None:
        return None
    if not _skippable_region(stripped, parent.body_start, child.full_start):
        return None
    if not _skippable_region(stripped, child.full_end, parent.body_end):
        return None
    return child


def _body_has_only_statement(stripped: str, loop: LoopRegion) -> bool:
    body = stripped[loop.body_start : loop.body_end]
    body = _strip_pragma_lines(body).strip()
    return bool(ACCUM_RE.match(body) or ASSIGN_RE.match(body))


def _parse_loop(
    stripped: str,
    start: int,
    limit: int,
    *,
    require_clean_prefix: bool,
    original: str,
) -> Optional[LoopRegion]:
    match = LOOP_RE.search(stripped, start, limit)
    if not match:
        return None
    if require_clean_prefix and not _skippable_region(stripped, start, match.start()):
        return None
    open_brace = match.end() - 1
    try:
        close_brace = find_matching(stripped, open_brace, "{", "}")
    except ValueError:
        return None
    if close_brace > limit:
        return None
    step = int(match.group("step") or "1")
    if step != 1:
        return None
    raw_label = match.group("label") or ""
    label = raw_label.split(":", 1)[0].strip() if raw_label else ""
    return LoopRegion(
        label=label,
        var=match.group("var"),
        init=_compact_expr(match.group("init")),
        bound=_compact_expr(match.group("bound")),
        step=step,
        full_start=match.start(),
        body_start=open_brace + 1,
        body_end=close_brace,
        full_end=close_brace + 1,
        line=1 + original.count("\n", 0, match.start()),
    )


def _find_functions(stripped: str) -> Iterable[FunctionRegion]:
    for match in FUNC_RE.finditer(stripped):
        name = match.group("name")
        if name in RESERVED_FUNCTION_NAMES:
            continue
        open_brace = match.end() - 1
        try:
            close_brace = find_matching(stripped, open_brace, "{", "}")
        except ValueError:
            continue
        yield FunctionRegion(name=name, body_start=open_brace + 1, body_end=close_brace)


def strip_comments_keep_layout(text: str) -> str:
    def repl(match: re.Match[str]) -> str:
        return "".join("\n" if ch == "\n" else " " for ch in match.group(0))

    text = re.sub(r"/\*.*?\*/", repl, text, flags=re.S)
    return re.sub(r"//[^\n]*", repl, text)


def find_matching(text: str, open_pos: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    for idx in range(open_pos, len(text)):
        ch = text[idx]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return idx
    raise ValueError(f"unmatched {open_ch} at byte offset {open_pos}")


def _skippable_region(text: str, start: int, end: int) -> bool:
    region = _strip_pragma_lines(text[start:end]).strip()
    if not region:
        return True
    return bool(re.fullmatch(r"[A-Za-z_]\w*\s*:", region))


def _strip_pragma_lines(text: str) -> str:
    return "\n".join(
        "" if re.match(r"^\s*#\s*pragma\b", line) else line
        for line in text.splitlines()
    )


def _ordered_loops(nest: ReductionNest) -> Tuple[LoopRegion, LoopRegion, LoopRegion]:
    by_var = {loop.var: loop for loop in nest.loops}
    return tuple(by_var[var] for var in _canonical_loop_order(nest))  # type: ignore[return-value]


def _canonical_loop_order(nest: ReductionNest) -> List[str]:
    return [var for var in nest.output_vars if var != nest.reduction_var] + [nest.reduction_var]


def _render_nested_loops(loops: Sequence[LoopRegion], inner: str) -> str:
    lines: List[str] = []
    for depth, loop in enumerate(loops):
        lines.append(f"{_indent(depth)}for (int {loop.var} = {loop.init}; {loop.var} < {loop.bound}; {loop.var}++) {{")
    for line in inner.splitlines():
        lines.append(f"{_indent(len(loops))}{line}" if line.strip() else "")
    for depth in reversed(range(len(loops))):
        lines.append(f"{_indent(depth)}}}")
    return "\n".join(lines)


def _array_name(expr: str) -> str:
    match = ARRAY_ACCESS_RE.search(expr)
    return match.group(1) if match else ""


def _array_accesses(expr: str) -> List[Tuple[str, List[str]]]:
    out: List[Tuple[str, List[str]]] = []
    for match in ARRAY_ACCESS_RE.finditer(expr):
        indexes = [x.strip() for x in re.findall(r"\[([^\]]+)\]", match.group(2))]
        out.append((match.group(1), indexes))
    return out


def _array_index_exprs(expr: str) -> List[str]:
    indexes: List[str] = []
    for _, item_indexes in _array_accesses(expr):
        indexes.extend(item_indexes)
    return indexes


def _identifier_used(expr: str, name: str) -> bool:
    return bool(re.search(rf"\b{re.escape(name)}\b", expr))


def _replace_identifier(expr: str, name: str, replacement: str) -> str:
    return re.sub(rf"\b{re.escape(name)}\b", replacement, expr)


def _compact_expr(expr: str) -> str:
    return " ".join(str(expr or "").strip().split())


def _infer_scalar_type(lhs: str, rhs: str) -> str:
    text = lhs + " " + rhs
    if "ap_fixed" in text:
        return "ap_fixed<16, 5>"
    return "data_t"


def _target_constraints(targets: Sequence[str], action_graph: List[Dict[str, Any]]) -> Dict[str, Set[str]]:
    functions: Set[str] = set()
    loop_uids: Set[str] = set()
    graph_by_id = {
        str(item.get("bottleneck_id") or ""): item
        for item in action_graph or []
        if isinstance(item, dict)
    }
    for raw in targets or []:
        target = str(raw or "").strip()
        if not target:
            continue
        if target in graph_by_id:
            bottleneck = graph_by_id[target].get("bottleneck") or {}
            func = str(bottleneck.get("function") or "").strip()
            loop_uid = str(bottleneck.get("loop_uid") or "").strip()
            if func:
                functions.add(func)
            if loop_uid:
                loop_uids.add(loop_uid)
            continue
        if target.startswith("function:"):
            func = target.split(":", 1)[1].strip()
            if SAFE_ID_RE.match(func):
                functions.add(func)
            continue
        if target.startswith("loop_uid:"):
            uid = target.split(":", 1)[1].strip()
            if uid:
                loop_uids.add(uid)
                maybe_func = uid.split("|", 1)[0].strip()
                if SAFE_ID_RE.match(maybe_func):
                    functions.add(maybe_func)
            continue
        if "|" in target:
            loop_uids.add(target)
            maybe_func = target.split("|", 1)[0].strip()
            if SAFE_ID_RE.match(maybe_func):
                functions.add(maybe_func)
            continue
        if SAFE_ID_RE.match(target) and not re.fullmatch(r"B\d+", target):
            functions.add(target)
    return {"functions": functions, "loop_uids": loop_uids}


def _loop_matches_targets(function_name: str, loop: LoopRegion, loop_uids: Set[str]) -> bool:
    if not loop_uids:
        return True
    for uid in loop_uids:
        raw = str(uid or "").strip()
        if not raw:
            continue
        parts = [part.strip() for part in raw.split("|") if part.strip()]
        first = parts[0] if parts else ""
        if "|" in raw and SAFE_ID_RE.match(first) and first != function_name:
            continue
        label_targets = [
            part.split(":", 1)[1].strip()
            for part in parts
            if part.startswith("label:") and part.split(":", 1)[1].strip()
        ]
        line_targets = [
            part.split(":", 1)[1].strip()
            for part in parts
            if part.startswith("line:") and part.split(":", 1)[1].strip()
        ]
        if label_targets and loop.label in label_targets:
            return True
        if line_targets and str(loop.line) in line_targets:
            return True
        if loop.label and re.search(rf"\blabel:{re.escape(loop.label)}\b", raw):
            return True
        if re.search(rf"\bline:{loop.line}\b", raw):
            return True
        if loop.label and re.search(rf"\b{re.escape(loop.label)}\b", raw):
            return True
        if str(loop.line) in raw:
            return True
    return False


def _parameter_value(parameters: Sequence[Dict[str, Any]], names: Set[str]) -> Optional[str]:
    for item in parameters or []:
        name = str(item.get("name") or "").strip().lower()
        if name in names:
            return str(item.get("value") or "").strip()
    return None


def _bounded_factor(value: Optional[str], *, default: int) -> int:
    try:
        factor = int(str(value or "").strip())
    except (TypeError, ValueError):
        factor = default
    if factor <= 2:
        return 2
    if factor <= 4:
        return 4
    return 8


def _unique_name(prefix: str, used: Set[str]) -> str:
    if prefix not in used:
        return prefix
    idx = 0
    while f"{prefix}_{idx}" in used:
        idx += 1
    return f"{prefix}_{idx}"


def _indent(level: int) -> str:
    return "    " * level


def _line_indent_at(text: str, pos: int) -> str:
    line_start = text.rfind("\n", 0, pos) + 1
    match = re.match(r"[ \t]*", text[line_start:pos])
    return match.group(0) if match else ""


def _hash_code_map(code_map: Dict[str, str]) -> str:
    payload = json.dumps(code_map, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _source_transform_signature(manifest: Dict[str, Any]) -> str:
    payload = {
        "kind": manifest.get("kind"),
        "targets": manifest.get("targets"),
        "parameters": manifest.get("parameters"),
        "changed_files": manifest.get("changed_files"),
        "transformed_regions": manifest.get("transformed_regions"),
        "sha_after": manifest.get("sha_after"),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")).hexdigest()
