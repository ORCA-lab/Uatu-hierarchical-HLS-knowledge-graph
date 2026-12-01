from __future__ import annotations

import json
import hashlib
import math
import re
import shlex
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .designpoint_mine import canonical_loop_uid
from .ollama_client import OllamaClient
from .plan_llm import (
    _extract_json,
    _fills_list_to_dict,
    _kg_card_slot_binding,
    _kg_card_qor_evidence,
    _kg_neighbor_slot_binding,
    _kg_semantic_qor_slot_binding,
    _pragma_lines_from_value,
    _pragma_family,
    _parse_slot_pragma_lines,
    _stronger_binding,
    _target_side_qor_gate,
    extract_evidence_cards)
from .prompts.goal_prompts import get_mid_goal_prompt_module
_CUMULATIVE_QOR_R4_2_RESIDUAL_FRONTIER_MODE = "cumulative_qor_r4_2_residual_frontier"
_CUMULATIVE_QOR_R4_3_CALLEE_RISK_MODE = "cumulative_qor_r4_3_callee_risk"
_CUMULATIVE_QOR_R4_5_EVIDENCE_BINDING_MODE = "cumulative_qor_r4_5_evidence_binding"
_CUMULATIVE_QOR_R4_6_SOURCE_BOUNDED_SURFACE_MODE = (
    "cumulative_qor_r4_6_source_bounded_surface"
)
_CUMULATIVE_QOR_R4_7_CAUSAL_BUNDLE_BINDING_MODE = (
    "cumulative_qor_r4_7_causal_bundle_binding"
)
_CUMULATIVE_QOR_R4_8_STRUCTURED_EVIDENCE_BINDING_MODE = (
    "cumulative_qor_r4_8_structured_evidence_binding"
)


def _family_from_text(text: str) -> str:
    s = str(text or "").strip().lower()
    if s.startswith("#"):
        s = re.sub(r"^\s*#\s*pragma\s+hls\s+", "", s)
    if s.startswith("set_directive_"):
        s = s[len("set_directive_"):]
    for fam in (
        "array_partition",
        "array_reshape",
        "bind_storage",
        "bind_op",
        "loop_flatten",
        "loop_tripcount",
    ):
        if s.startswith(fam):
            return fam
    if s.startswith("array "):
        return "array_partition"
    if s.startswith("loop "):
        return "loop_flatten"
    return re.split(r"[\s_-]+", s, maxsplit=1)[0] if s else ""


def _family_covering_syntax_examples(
    examples: Sequence[str],
    allowed_families: Optional[Sequence[str]] = None,
    *,
    max_examples: int = 4,
) -> List[str]:
    """Compact examples without hiding any represented action family."""
    unique = list(dict.fromkeys(str(value) for value in examples if str(value)))
    by_family: Dict[str, List[str]] = {}
    for example in unique:
        family = _family_from_text(example)
        if family:
            by_family.setdefault(family, []).append(example)
    family_order = list(dict.fromkeys(
        str(family).strip().lower()
        for family in (allowed_families or [])
        if str(family).strip().lower() in by_family
    ))
    family_order.extend(family for family in by_family if family not in family_order)
    selected = [by_family[family][0] for family in family_order]
    limit = max(max_examples, len(selected))

    def numeric_value(example: str, family: str) -> int:
        if family == "pipeline":
            value = _pragma_int_arg(example, "II")
            return int(value or 1)
        if family in {"unroll", "array_partition", "array_reshape"}:
            value = _pragma_factor_arg(example)
            if value is not None:
                return int(value)
            return 0
        return 0

    def high_representatives(family: str, values: List[str]) -> List[str]:
        if family == "pipeline":
            with_ii = sorted(
                values,
                key=lambda item: (numeric_value(item, family), item),
            )
            capped_high = [
                item for item in with_ii if 1 < numeric_value(item, family) <= 32
            ]
            high = capped_high[-1:] or with_ii[-1:]
            low = with_ii[1:2] if len(with_ii) > 1 else []
            return list(dict.fromkeys(high + low))
        if family in {"unroll", "array_partition", "array_reshape"}:
            ordered = sorted(
                values,
                key=lambda item: (numeric_value(item, family), item),
            )
            return list(dict.fromkeys(ordered[-1:] + ordered[1:2]))
        return []

    for family in family_order:
        for example in high_representatives(family, by_family[family]):
            if len(selected) >= limit:
                break
            if example not in selected:
                selected.append(example)
    selected.extend(example for example in unique if example not in selected)
    return selected[:limit]


def _extract_evidence_directives(evidence: str) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for m in re.finditer(r"\bset_directive_([A-Za-z_][A-Za-z0-9_]*)\b([^\n;]*)", evidence or ""):
        kind = m.group(1).lower()
        tail = m.group(2).strip()
        toks = [t for t in re.split(r"\s+", tail) if t]
        target = ""
        for tok in reversed(toks):
            if tok.startswith("-"):
                continue
            if re.match(r"^[A-Za-z_]\w*(?:/[A-Za-z_]\w*)*$", tok):
                target = tok
                break
        if target:
            out.append({"family": kind, "target": target, "raw": m.group(0).strip()})
    dedup: List[Dict[str, str]] = []
    seen = set()
    for d in out:
        key = (d["family"], d["target"], d["raw"])
        if key not in seen:
            dedup.append(d)
            seen.add(key)
    return dedup[:40]


def _slot_evidence_score(slot: Dict[str, Any], evidence_directives: List[Dict[str, str]]) -> float:
    aliases = {str(x).strip() for x in slot.get("location_aliases", []) if str(x).strip()}
    aliases.add(str(slot.get("location", "")).strip())
    aliases.add(str(slot.get("target", "")).strip())
    loop_label = str(slot.get("loop_label", "")).strip()
    if loop_label:
        aliases.add(loop_label)
    families = {_family_from_text(c) for c in slot.get("candidates", [])}
    score = 0.0
    for d in evidence_directives:
        target = d.get("target", "")
        fam = d.get("family", "")
        target_tail = target.split("/")[-1] if target else ""
        target_match = target in aliases or (target_tail and target_tail in aliases)
        family_match = fam in families or (fam == "loop_flatten" and "loop_flatten" in families)
        if target_match and family_match:
            score += 5.0
        elif target_match:
            score += 1.0
    return score


def _norm01(value: Any, scale: float) -> float:
    try:
        v = float(value or 0.0)
    except Exception:
        v = 0.0
    if scale <= 0:
        return 0.0
    return max(0.0, min(1.0, v / scale))


def _slot_qor_score(row: Dict[str, Any]) -> float:
    if row.get("kg_positive_qor"):
        return 1.0
    # Weak KG/text matches are useful diagnostics, but they are not QoR support.
    # Keep them below the protected/retrieved-QoR tier.
    weak = max(
        _norm01(row.get("kg_evidence_match_score"), 16.0),
        _norm01(row.get("evidence_match_score"), 8.0),
    )
    if weak > 0.0:
        return min(0.45, 0.45 * weak)
    return max(
        _norm01(row.get("kg_evidence_match_score"), 12.0),
        _norm01(row.get("evidence_match_score"), 5.0),
    )


def _slot_static_score(row: Dict[str, Any]) -> float:
    # Static proxy only: no risk term. Historical DSE and high structural scores
    # are useful priors when no direct QoR evidence is available.
    base = _norm01(row.get("slot_score"), 160.0)
    kind = str(row.get("kind") or "").lower()
    is_array_slot = kind in {"array_partition", "array_reshape", "bind_storage", "resource", "dependence"}
    if str(row.get("slot_source") or "") == "historical_dse":
        base = min(1.0, base + 0.15)
    loc = str(row.get("location") or "").lower()
    role = str((row.get("loop_features") or {}).get("role") or "").lower()
    if not is_array_slot and any(tok in loc for tok in ("dim_out", "output", "out_", "_out", "write", "store")):
        base = min(1.0, base + 0.20)
    if not is_array_slot and ("write" in role or "update" in role):
        base = min(1.0, base + 0.10)
    return base


def _slot_bottleneck_score(row: Dict[str, Any]) -> float:
    """Static prior for slots likely to affect the latency bottleneck."""
    lf = row.get("loop_features") or {}
    af = row.get("array_features") or {}
    role = str(lf.get("role") or "").lower()
    loc = str(row.get("location") or row.get("loop_label") or "").lower()
    kind = str(row.get("kind") or "").lower()
    fams = {_family_from_text(c) for c in row.get("candidates", []) if _family_from_text(c)}
    trip = _static_loop_tripcount(row)
    score = 0.0

    loop_action = bool(fams & {"pipeline", "unroll", "loop_flatten"}) or kind in {"pipeline", "unroll", "loop_flatten"}
    memory_action = bool(fams & {"array_partition", "array_reshape", "bind_storage", "resource", "dependence"}) or kind in {
        "array_partition",
        "array_reshape",
        "bind_storage",
        "resource",
        "dependence",
    }

    if loop_action:
        if any(tok in role for tok in ("compute", "accumulate", "reduction", "update")):
            score += 2.0
        if any(tok in loc for tok in ("compute", "mac", "gemm", "k2mm", "mul", "accum")):
            score += 1.0
        if trip is not None:
            if trip <= 16:
                score += 0.7
            elif trip <= 64:
                score += 1.1
            else:
                score += 0.4
        elif str(lf.get("tripcount_expr") or "").strip():
            score += 0.3
        if any(tok in role for tok in ("memory_copy", "load", "store", "init")):
            score -= 1.5

    if memory_action:
        if af.get("name") or af.get("scope") == "param":
            score += 0.8
        if _strong_qor_row(row):
            score += 1.2
        if any(tok in loc for tok in ("load", "store", "copy", "init")) and not _strong_qor_row(row):
            score -= 0.6

    if _slot_side_path_level(row) == "side_path" and not _strong_qor_row(row):
        score -= 1.5
    return round(max(0.0, min(4.0, score)), 4)


def _slot_risk_tags(row: Dict[str, Any]) -> List[str]:
    loc = str(row.get("location") or row.get("loop_label") or "").lower()
    func = _slot_function_name(row).lower()
    lf = row.get("loop_features") or {}
    role = str(lf.get("role") or "").lower()
    site = str(row.get("site") or "").lower()
    trip_expr = str(lf.get("tripcount_expr") or "").strip()
    trip = _static_loop_tripcount(row)
    try:
        depth = int(lf.get("depth") or 0)
    except (TypeError, ValueError):
        depth = 0
    tags: List[str] = []

    if site.startswith(("function_entry", "code_function_entry", "top_fallback")):
        tags.append("function_entry")
    if (func in {"main", "top", "chstone_main"} or func.endswith("_main")) and depth <= 1:
        tags.append("outer_or_top_loop")
    if "/loop1" in loc and (trip is None or trip > 64):
        tags.append("outer_or_top_loop")
    if trip is None and trip_expr:
        tags.append("symbolic_tripcount")
    elif trip is not None and trip > 64:
        tags.append("large_tripcount")
    if any(tok in role for tok in ("read_heavy", "memory_bound", "load", "store")):
        tags.append("memory_bound_loop")
    if any(tok in loc for tok in ("lprd", "load", "read", "store")):
        tags.append("memory_bound_loop")
    if (trip is None or (trip is not None and trip > 64)) and any(
        tok in role
        for tok in (
            "accumulate",
            "compute",
            "memory_copy",
            "read",
            "write",
            "update",
            "load",
            "store",
        )
    ):
        tags.append("symbolic_or_large_compute_pipeline")
    return sorted(set(tags))


def _as_positive_int(value: Any) -> Optional[int]:
    try:
        parsed = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _pipeline_compile_risk(slot: Dict[str, Any]) -> Dict[str, Any]:
    """Estimate HLS compile-size risk for making a loop PIPELINE II=1.

    This is a general scheduling-risk policy, not a target-selection gate:
    high-risk actions stay legal but should be explored only as explicit probes.
    """
    pipeline = (slot.get("baseline_effective_state") or {}).get("pipeline") or {}
    trip = _static_loop_tripcount(slot)
    if trip is None:
        trip = _as_positive_int(pipeline.get("tripcount"))
    lf = slot.get("loop_features") or {}
    try:
        depth = int(lf.get("depth") or slot.get("loop_depth") or 0)
    except (TypeError, ValueError):
        depth = 0
    access_arrays = _loop_access_arrays(slot)
    if not access_arrays:
        card = slot.get("current_target_causal_action_card") or {}
        access_arrays = {str(x) for x in (card.get("access_arrays") or []) if str(x)}
    tags = set(slot.get("risk_tags") or _slot_risk_tags(slot))
    callee_risk = slot.get("callee_expansion_risk") or {}
    propagated_callee_risk = bool(callee_risk.get("propagated"))
    called_functions = {
        str(value).strip()
        for value in (lf.get("called_functions") or [])
        if str(value).strip()
    }
    try:
        nested_loop_count = int(lf.get("nested_loop_count") or 0)
    except (TypeError, ValueError):
        nested_loop_count = 0
    score = 0
    reasons: List[str] = []
    if trip is None:
        score += 1
        reasons.append("unknown_or_symbolic_tripcount")
    elif trip > 256:
        score += 1
        reasons.append("tripcount_gt_256")
    elif trip > 64:
        score += 1
        reasons.append("tripcount_gt_64")
    elif trip > 32:
        reasons.append("medium_tripcount_33_to_64")
    if "outer_or_top_loop" in tags or depth <= 1:
        score += 1
        reasons.append("outer_or_top_loop")
    elif depth > 1:
        score += 1
        reasons.append("nested_loop_context")
    access_count = len(access_arrays)
    expansion = slot.get("descendant_expansion") or {}
    expansion_bound = _as_positive_int(
        expansion.get("implicit_full_expansion_upper_bound")
    )
    expansion_known = bool(expansion.get("statically_bounded"))
    bounded_nested_expansion = bool(
        nested_loop_count > 0
        and expansion_known
        and expansion_bound is not None
        and expansion_bound <= 256
    )
    source_confirmed_expansion_risk = bool(
        nested_loop_count > 0 and not bounded_nested_expansion
    )
    if source_confirmed_expansion_risk:
        score += 2
        reasons.append("source_confirmed_nested_loop_body")
        reasons.append("unbounded_or_large_implicit_descendant_expansion")
    elif bounded_nested_expansion:
        score += 1
        reasons.append("statically_bounded_implicit_descendant_expansion")
    if called_functions:
        score += 1
        reasons.append("source_confirmed_callee_call")
    if access_count >= 4:
        score += 2
        reasons.append("multi_array_access_count_ge_4")
    elif access_count >= 2:
        score += 1
        reasons.append("multi_array_access_count_ge_2")
    if pipeline.get("pipelined") is False:
        score += 1
        reasons.append("baseline_reported_unpipelined")
    if "symbolic_or_large_compute_pipeline" in tags:
        score += 1
        reasons.append("symbolic_or_large_compute_pipeline")
    if "memory_bound_loop" in tags:
        score += 1
        reasons.append("memory_bound_loop")
    if propagated_callee_risk:
        reasons.append("callee_expansion_risk_propagated")
    risk = (
        "high"
        if propagated_callee_risk or score >= 3
        else "medium"
        if score >= 1
        else "low"
    )
    complex_unknown_body = bool(
        trip is None
        and (
            called_functions
            or access_count >= 2
            or "outer_or_top_loop" in tags
            or "memory_bound_loop" in tags
        )
    )
    pipeline_family_probe_only = bool(
        propagated_callee_risk
        or source_confirmed_expansion_risk
        or complex_unknown_body
    )
    safer_ii = (
        []
        if pipeline_family_probe_only
        else [2, 4]
        if risk == "high"
        else [1, 2, 4]
        if risk == "medium"
        else [1]
    )
    policy = slot.get("mechanism_relaxation_policy") or {}
    if (
        slot.get("source_bounded_parameter_surface")
        and bounded_nested_expansion
        and not propagated_callee_risk
    ):
        relaxed_ii = [
            int(value)
            for value in (policy.get("pipeline_ii_choices") or [])
            if str(value).isdigit() and 1 < int(value) <= 32
        ]
        safer_ii = sorted(set(safer_ii + relaxed_ii))
    return {
        key: value
        for key, value in {
            "risk": risk,
            "score": score,
            "reasons": sorted(set(reasons)),
            "tripcount": trip,
            "loop_depth": depth,
            "access_array_count": access_count,
            "nested_loop_count": nested_loop_count,
            "implicit_full_expansion_upper_bound": expansion_bound,
            "implicit_full_expansion_statically_bounded": expansion_known,
            "bounded_nested_expansion": bounded_nested_expansion,
            "called_functions": sorted(called_functions),
            "source_confirmed_expansion_risk": source_confirmed_expansion_risk,
            "ii1_minimal_core_allowed": risk != "high",
            "ii1_allowed_variant": "compile_risk_probe" if risk == "high" else "minimal_core_or_probe",
            "pipeline_family_probe_only": pipeline_family_probe_only,
            "complex_unknown_body": complex_unknown_body,
            "callee_expansion_risk_propagated": propagated_callee_risk,
            "risky_callees": list(callee_risk.get("risky_callees") or []),
            "pipeline_allowed_variant": "compile_risk_probe" if pipeline_family_probe_only else "minimal_core_or_probe",
            "safer_pipeline_ii_choices": safer_ii,
            "policy": (
                "PIPELINE may fully expand descendant loops. A statically bounded descendant expansion up to 256 "
                "operations remains selectable; unknown or larger expansion and propagated risky callees are probe-only. "
                "II changes scheduling cadence but does not remove descendant expansion."
            ),
        }.items()
        if value not in (None, "", [], {})
    }


def _propagate_callee_expansion_risk(
    rows: Sequence[Dict[str, Any]],
    expansion_risk_records: Optional[Sequence[Dict[str, Any]]] = None,
) -> None:
    """Propagate existing nested-expansion risk through source-confirmed calls."""
    _annotate_descendant_expansion(rows)
    calls_by_function: Dict[str, set[str]] = {}
    risky_functions: set[str] = set()
    for row in rows:
        function = str(row.get("function") or "").strip()
        loop_features = row.get("loop_features") or {}
        if not function or not loop_features:
            continue
        calls_by_function.setdefault(function, set()).update(
            str(callee).strip()
            for callee in (loop_features.get("called_functions") or [])
            if str(callee).strip()
        )
        if _pipeline_compile_risk(row).get("pipeline_family_probe_only"):
            risky_functions.add(function)

    for record in expansion_risk_records or []:
        if str(record.get("type") or "") != "pipeline_implied_complete_unroll_risk":
            continue
        scope = record.get("scope") or {}
        source_file = str(
            scope.get("source_file")
            or (record.get("source") or {}).get("file")
            or ""
        ).replace("\\", "/")
        source_line = _as_positive_int(
            scope.get("source_line")
            or (record.get("source") or {}).get("operation_line")
        )
        if not source_file or source_line is None:
            continue
        for row in rows:
            loop_features = row.get("loop_features") or {}
            row_file = str(row.get("file_rel") or "").replace("\\", "/")
            header_line = _as_positive_int(loop_features.get("header_line"))
            end_line = _as_positive_int(loop_features.get("end_line"))
            function = str(row.get("function") or "").strip()
            if (
                function
                and header_line is not None
                and end_line is not None
                and (
                    row_file == source_file
                    or source_file.endswith("/" + row_file)
                )
                and header_line <= source_line <= end_line
            ):
                risky_functions.add(function)

    changed = True
    while changed:
        changed = False
        for function, callees in calls_by_function.items():
            if function not in risky_functions and callees & risky_functions:
                risky_functions.add(function)
                changed = True

    for row in rows:
        called = {
            str(callee).strip()
            for callee in ((row.get("loop_features") or {}).get("called_functions") or [])
            if str(callee).strip()
        }
        risky_callees = sorted(called & risky_functions)
        if risky_callees:
            row["callee_expansion_risk"] = {
                "propagated": True,
                "risky_callees": risky_callees,
            }


def _annotate_descendant_expansion(rows: Sequence[Dict[str, Any]]) -> None:
    """Record a conservative source-only bound for PIPELINE's implicit expansion."""
    loop_rows = [row for row in rows if row.get("loop_features")]
    for parent in loop_rows:
        parent_features = parent.get("loop_features") or {}
        parent_header = _as_positive_int(parent_features.get("header_line"))
        parent_end = _as_positive_int(parent_features.get("end_line"))
        parent_depth = _as_positive_int(parent_features.get("depth")) or 0
        if parent_header is None or parent_end is None:
            continue
        descendants: List[Dict[str, Any]] = []
        for child in loop_rows:
            if child is parent:
                continue
            child_features = child.get("loop_features") or {}
            child_header = _as_positive_int(child_features.get("header_line"))
            child_depth = _as_positive_int(child_features.get("depth")) or 0
            if (
                child_header is not None
                and child_depth > parent_depth
                and _source_file_basename(child.get("file_rel"))
                == _source_file_basename(parent.get("file_rel"))
                and _slot_function_name(child) == _slot_function_name(parent)
                and parent_header < child_header <= parent_end
            ):
                descendants.append(child)
        if not descendants:
            continue
        depth_maxima: Dict[int, int] = {}
        unknown = False
        for child in descendants:
            child_features = child.get("loop_features") or {}
            depth = _as_positive_int(child_features.get("depth")) or 0
            trip = _static_loop_tripcount(child)
            if trip is None:
                unknown = True
                continue
            depth_maxima[depth] = max(depth_maxima.get(depth, 1), trip)
        bound = 1
        for trip in depth_maxima.values():
            bound *= trip
            if bound > 1_000_000:
                break
        parent["descendant_expansion"] = {
            "descendant_loop_count": len(descendants),
            "statically_bounded": bool(not unknown and depth_maxima),
            "implicit_full_expansion_upper_bound": (
                bound if not unknown and depth_maxima else None
            ),
        }


def _annotate_bounded_parallelism_memory_support(
    rows: Sequence[Dict[str, Any]],
) -> None:
    """Prove high-factor loop and banking bounds from the current source only."""
    arrays: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for row in rows:
        if not (_row_candidate_families(row) & {"array_partition", "array_reshape"}):
            continue
        function = _slot_function_name(row)
        variable = _slot_allowed_variable(row)
        if function and variable:
            arrays.setdefault((function, variable), []).append(row)

    for row in rows:
        features = row.get("loop_features") or {}
        if "unroll" not in _row_candidate_families(row) or not features:
            continue
        tripcount = _static_loop_tripcount(row)
        nested = int(features.get("nested_loop_count") or 0)
        called = [str(value) for value in features.get("called_functions") or [] if str(value)]
        callee_risk = row.get("callee_expansion_risk") or {}
        if (
            tripcount is None
            or tripcount < 8
            or nested != 0
            or called
            or callee_risk.get("propagated")
        ):
            continue
        function = _slot_function_name(row)
        compatible: List[Dict[str, Any]] = []
        for variable in _loop_access_arrays(row):
            for memory_row in arrays.get((function, variable), []):
                memory_features = memory_row.get("array_features") or {}
                extents = [
                    int(value)
                    for value in memory_features.get("dimension_extents") or []
                    if isinstance(value, int) and value > 0
                ]
                if not extents:
                    continue
                instance_dimension = int(memory_row.get("array_instance_dimension") or 0)
                if instance_dimension > 0:
                    extent = (
                        extents[instance_dimension - 1]
                        if instance_dimension <= len(extents)
                        else 0
                    )
                    dimensions = [instance_dimension] if extent >= 8 else []
                else:
                    dimensions = [
                        index
                        for index, extent in enumerate(extents, start=1)
                        if extent >= 8
                    ]
                    extent = max(extents)
                if not dimensions:
                    continue
                max_factor = min(16, int(tripcount), int(extent))
                if max_factor < 8:
                    continue
                memory_row["source_bounded_banking_max_factor"] = max(
                    int(memory_row.get("source_bounded_banking_max_factor") or 0),
                    max_factor,
                )
                compatible.append({
                    "variable": variable,
                    "slot_id": memory_row.get("slot_id"),
                    "dimensions": dimensions,
                    "max_factor": max_factor,
                })
        if compatible:
            row["source_bounded_parallelism_support"] = {
                "max_factor": max(item["max_factor"] for item in compatible),
                "compatible_memory_actions": compatible,
                "predicate": "static_leaf_loop_and_static_bankable_array_extent",
            }


def _risk_level_rank(level: Any) -> int:
    return {"low": 0, "medium": 1, "high": 2}.get(str(level or "").lower(), -1)


def _pragma_factor_arg(line: str) -> Optional[int]:
    m = re.search(r"\bfactor\s*=\s*(\d+)\b", str(line or ""), re.IGNORECASE)
    if not m:
        return None
    return _as_positive_int(m.group(1))


def _bounded_probe_unroll_factors(
    max_unroll: int,
    trip: Optional[int],
    *,
    prefer: Tuple[int, ...] = (2, 4),
) -> List[int]:
    limit = max_unroll if max_unroll > 0 else 0
    if trip is not None and trip > 0:
        limit = min(limit, trip) if limit > 0 else trip
    if limit <= 0:
        limit = max(prefer)
    out: List[int] = []
    for factor in prefer:
        if factor <= limit and factor not in out:
            out.append(factor)
    if not out and limit >= 2:
        out.append(2)
    return out


def _unroll_compile_risk(slot: Dict[str, Any]) -> Dict[str, Any]:
    """Estimate HLS compile-size risk for full or high-factor UNROLL.

    The action remains legal; the policy only controls whether the LLM should
    place it in the primary/minimal path or in an explicit compile-risk probe.
    """
    policy = slot.get("mechanism_relaxation_policy") or {}
    if not policy:
        try:
            policy = _slot_relaxation_policy(slot)
        except Exception:
            policy = {}
    diagnostic = slot.get("diagnostic_evidence") or ((slot.get("evidence") or {}).get("diagnostic_evidence") or {})
    trip = _static_loop_tripcount(slot)
    if trip is None:
        pipeline = (slot.get("baseline_effective_state") or {}).get("pipeline") or {}
        trip = _as_positive_int(pipeline.get("tripcount"))
    lf = slot.get("loop_features") or {}
    try:
        depth = int(lf.get("depth") or slot.get("loop_depth") or 0)
    except (TypeError, ValueError):
        depth = 0
    try:
        nested_loop_count = int(lf.get("nested_loop_count") or 0)
    except (TypeError, ValueError):
        nested_loop_count = 0
    descendant_expansion = slot.get("descendant_expansion") or {}
    descendant_bound = _as_positive_int(
        descendant_expansion.get("implicit_full_expansion_upper_bound")
    )
    bounded_nested_expansion = bool(
        nested_loop_count > 0
        and descendant_expansion.get("statically_bounded")
        and descendant_bound is not None
        and descendant_bound <= 256
    )
    source_confirmed_expansion_risk = bool(
        nested_loop_count > 0 and not bounded_nested_expansion
    )
    callee_risk = slot.get("callee_expansion_risk") or {}
    propagated_callee_risk = bool(callee_risk.get("propagated"))
    access_arrays = _loop_access_arrays(slot)
    if not access_arrays:
        card = slot.get("current_target_causal_action_card") or {}
        access_arrays = {str(x) for x in (card.get("access_arrays") or []) if str(x)}
    access_count = len(access_arrays)
    tags = set(slot.get("risk_tags") or _slot_risk_tags(slot))
    max_unroll = _as_positive_int(policy.get("max_unroll_factor")) or 0
    full_unroll_allowed = bool(policy.get("full_unroll_allowed"))
    raw_candidates = slot.get("candidates") or slot.get("candidate_pragmas") or slot.get("syntax_examples") or []
    exposed_factors = [
        factor
        for factor in (_pragma_factor_arg(str(candidate)) for candidate in raw_candidates)
        if factor is not None
    ]
    exposed_max_factor = max(exposed_factors) if exposed_factors else 0
    effective_max_factor = max(max_unroll, exposed_max_factor)
    exposes_factorless = any(
        _family_from_text(str(candidate)) == "unroll" and _pragma_factor_arg(str(candidate)) is None
        for candidate in raw_candidates
    )
    complete_like = bool(
        diagnostic.get("complete_unroll_risk")
        or full_unroll_allowed
        or exposes_factorless
        or (trip is not None and effective_max_factor >= trip and trip > 1)
    )

    score = 0
    reasons: List[str] = []
    if diagnostic.get("complete_unroll_risk"):
        score += 3
        reasons.append("diagnostic_complete_unroll_risk")
    if complete_like:
        if trip is None:
            score += 3
            reasons.append("full_unroll_unknown_or_symbolic_tripcount")
        elif trip > 16:
            score += 3
            reasons.append("full_unroll_tripcount_gt_16")
        elif trip > 8:
            score += 2
            reasons.append("full_unroll_tripcount_gt_8")
        else:
            score += 1
            reasons.append("full_unroll_small_tripcount")
    if effective_max_factor >= 16:
        score += 2
        reasons.append("high_unroll_factor_ge_16")
    elif effective_max_factor >= 8:
        score += 1
        reasons.append("high_unroll_factor_ge_8")
    if trip is None and effective_max_factor > 0:
        score += 2
        reasons.append("bounded_unroll_unknown_or_symbolic_tripcount")
    elif trip is not None and effective_max_factor >= trip and trip > 8:
        score += 2
        reasons.append("maximal_unroll_factor_reaches_tripcount")
    if depth <= 1:
        score += 1
        reasons.append("outer_or_top_loop")
    elif depth > 1:
        score += 1
        reasons.append("nested_loop_context")
    if access_count >= 4:
        score += 2
        reasons.append("multi_array_access_count_ge_4")
    elif access_count >= 2:
        score += 1
        reasons.append("multi_array_access_count_ge_2")
    if "symbolic_or_large_compute_pipeline" in tags:
        score += 1
        reasons.append("symbolic_or_large_compute_loop")
    if "memory_bound_loop" in tags or diagnostic.get("memory_port_supported"):
        score += 1
        reasons.append("memory_bound_loop")
    if source_confirmed_expansion_risk:
        score += 2
        reasons.append("source_confirmed_nested_loop_body")
    if propagated_callee_risk:
        reasons.append("callee_expansion_risk_propagated")

    risk = "high" if score >= 3 else ("medium" if score >= 1 else "low")
    safer_factors = _bounded_probe_unroll_factors(effective_max_factor, trip)
    bounded_factor16 = bool(
        slot.get("source_bounded_parameter_surface")
        and trip is not None
        and 1 < trip <= 16
        and (
            nested_loop_count == 0
            or (
                descendant_expansion.get("statically_bounded")
                and descendant_bound is not None
                and 16 * descendant_bound <= 256
            )
        )
    )
    if bounded_factor16 and effective_max_factor >= 16 and 16 not in safer_factors:
        safer_factors.append(16)
    bounded_high_factor_primary = bool(
        bounded_factor16
        and not source_confirmed_expansion_risk
        and not propagated_callee_risk
    )
    unroll_family_probe_only = bool(
        (source_confirmed_expansion_risk or propagated_callee_risk)
        and not safer_factors
    )
    allowed_variant = (
        "minimal_core_or_probe"
        if bounded_high_factor_primary
        else "compile_risk_probe"
        if risk == "high" or unroll_family_probe_only
        else "minimal_core_or_probe"
    )
    return {
        key: value
        for key, value in {
            "risk": risk,
            "score": score,
            "reasons": sorted(set(reasons)),
            "tripcount": trip,
            "loop_depth": depth,
            "nested_loop_count": nested_loop_count,
            "access_array_count": access_count,
            "implicit_full_expansion_upper_bound": descendant_bound,
            "implicit_full_expansion_statically_bounded": bool(
                descendant_expansion.get("statically_bounded")
            ),
            "bounded_nested_expansion": bounded_nested_expansion,
            "max_unroll_factor": effective_max_factor,
            "full_unroll_allowed_by_envelope": full_unroll_allowed,
            "factorless_unroll_exposed": exposes_factorless,
            "full_unroll_minimal_core_allowed": (
                bounded_high_factor_primary
                or (risk != "high" and not unroll_family_probe_only)
            ),
            "maximal_unroll_minimal_core_allowed": (
                bounded_high_factor_primary
                or (risk != "high" and not unroll_family_probe_only)
            ),
            "high_factor_minimal_core_allowed": (
                bounded_high_factor_primary
                or (risk != "high" and not unroll_family_probe_only)
            ),
            "source_confirmed_expansion_risk": source_confirmed_expansion_risk,
            "bounded_body_replication_risk": bool(
                source_confirmed_expansion_risk or propagated_callee_risk
            ),
            "callee_expansion_risk_propagated": propagated_callee_risk,
            "risky_callees": list(callee_risk.get("risky_callees") or []),
            "unroll_family_probe_only": unroll_family_probe_only,
            "allowed_variant": allowed_variant,
            "safer_unroll_factors": safer_factors,
            "bounded_factor16_by_static_source": bounded_factor16,
            "bounded_high_factor_primary_allowed": bounded_high_factor_primary,
            "policy": (
                "Full, factorless, or maximal/high-factor UNROLL remains legal. Use high factors in the primary "
                "configuration only when bounded_high_factor_primary_allowed is true; otherwise keep them as "
                "compile-risk probes and prefer bounded factor=2/4 with memory support first."
            ),
        }.items()
        if value not in (None, "", [], {})
    }


def _loop_flatten_compile_risk(slot: Dict[str, Any]) -> Dict[str, Any]:
    """Keep legal flatten visible while isolating expansion-prone probes."""
    schedule_risk = _pipeline_compile_risk(slot)
    probe_only = bool(
        schedule_risk.get("callee_expansion_risk_propagated")
        or schedule_risk.get("complex_unknown_body")
    )
    return {
        key: value
        for key, value in {
            "risk": schedule_risk.get("risk"),
            "score": schedule_risk.get("score"),
            "reasons": schedule_risk.get("reasons") or [],
            "tripcount": schedule_risk.get("tripcount"),
            "loop_depth": schedule_risk.get("loop_depth"),
            "access_array_count": schedule_risk.get("access_array_count"),
            "nested_loop_count": schedule_risk.get("nested_loop_count"),
            "called_functions": schedule_risk.get("called_functions") or [],
            "complex_unknown_body": schedule_risk.get("complex_unknown_body"),
            "callee_expansion_risk_propagated": schedule_risk.get(
                "callee_expansion_risk_propagated"
            ),
            "risky_callees": schedule_risk.get("risky_callees") or [],
            "structural_probe_only": probe_only,
            "allowed_variant": (
                "compile_risk_probe" if probe_only else "minimal_core_or_probe"
            ),
        }.items()
        if value not in (None, "", [], {})
    }


def _slot_compile_risk_payload(
    slot: Dict[str, Any],
    direct_families: List[str],
    candidate_families: Optional[set[str]] = None,
) -> Dict[str, Any]:
    direct = {str(x) for x in (direct_families or []) if str(x)}
    candidates = {str(x) for x in (candidate_families or set()) if str(x)}
    families: Dict[str, Dict[str, Any]] = {}
    if "pipeline" in direct or "pipeline" in candidates or str(slot.get("kind") or "") == "pipeline":
        families["pipeline"] = _pipeline_compile_risk(slot)
    if "unroll" in direct or "unroll" in candidates or str(slot.get("kind") or "") == "unroll":
        families["unroll"] = _unroll_compile_risk(slot)
    if (
        "loop_flatten" in direct
        or "loop_flatten" in candidates
        or str(slot.get("kind") or "") == "loop_flatten"
    ):
        families["loop_flatten"] = _loop_flatten_compile_risk(slot)
    if not families:
        return {}
    primary_family = max(
        families,
        key=lambda name: (_risk_level_rank(families[name].get("risk")), families[name].get("score") or 0),
    )
    primary = dict(families[primary_family])
    if len(families) == 1:
        primary["family"] = primary_family
        return {
            key: value
            for key, value in primary.items()
            if value not in (None, "", [], {})
        }
    primary.update({
        "family": "mixed",
        "families": families,
        "policy": (
            "Apply compile_risk by action family. These fields describe expected compile/resource risk; the active "
            "generation policy decides whether risk is a hard probe-only gate or an advisory ranking feature. "
            "Structural legality and the slot parameter envelope remain hard constraints."
        ),
    })
    return {
        key: value
        for key, value in primary.items()
        if value not in (None, "", [], {})
    }


def _prompt_json_char_len(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")))


def _prompt_prune_empty(value: Any) -> Any:
    if isinstance(value, dict):
        compact = {
            key: _prompt_prune_empty(item)
            for key, item in value.items()
            if item not in (None, "", [], {})
        }
        return {
            key: item
            for key, item in compact.items()
            if item not in (None, "", [], {})
        }
    if isinstance(value, list):
        return [_prompt_prune_empty(item) for item in value if item not in (None, "", [], {})]
    return value


def _graph_referenced_slot_ids(graph: Any) -> set[str]:
    out: set[str] = set()
    if not isinstance(graph, list):
        return out
    for group in graph:
        if not isinstance(group, dict):
            continue
        closure = group.get("legal_action_closure") or {}
        if not isinstance(closure, dict):
            continue
        for actions in closure.values():
            if not isinstance(actions, list):
                continue
            for action in actions:
                if isinstance(action, dict) and str(action.get("slot_id") or "").strip():
                    out.add(str(action.get("slot_id")).strip())
    return out


def _target_bundle_slot_roles(graph: Any) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    if not isinstance(graph, list):
        return out
    for group in graph:
        if not isinstance(group, dict):
            continue
        actionability = group.get("actionability") or {}
        role_slot_ids = actionability.get("target_bundle_role_slot_ids") or {}
        if not isinstance(role_slot_ids, dict):
            role_slot_ids = {}
        if not role_slot_ids:
            for bundle in group.get("target_causal_bundles") or []:
                if isinstance(bundle, dict):
                    for role, slot_ids in (
                        bundle.get("role_slot_ids") or {}
                    ).items():
                        role_slot_ids.setdefault(str(role), [])
                        role_slot_ids[str(role)].extend(slot_ids or [])
        for role, slot_ids in role_slot_ids.items():
            for slot_id in slot_ids or []:
                sid = str(slot_id or "").strip()
                if not sid:
                    continue
                out.setdefault(sid, [])
                clean_role = str(role or "").strip()
                if clean_role and clean_role not in out[sid]:
                    out[sid].append(clean_role)
    return out


def _preserve_target_bundle_top_candidates(
    candidates: Any,
    graph: Any,
    *,
    non_bundle_limit: int,
) -> List[Dict[str, Any]]:
    rows = [row for row in (candidates or []) if isinstance(row, dict)]
    bundle_roles = _target_bundle_slot_roles(graph)
    if not bundle_roles:
        return rows[:non_bundle_limit]
    by_slot = {
        str(row.get("slot_id") or ""): row
        for row in rows
        if str(row.get("slot_id") or "")
    }
    out: List[Dict[str, Any]] = []
    for sid in bundle_roles:
        existing = by_slot.get(sid) or {}
        out.append(_prompt_prune_empty({
            "slot_id": sid,
            "source": existing.get("source") or "target_causal_bundle",
        }))
    bundle_ids = set(bundle_roles)
    for row in rows:
        sid = str(row.get("slot_id") or "")
        if not sid or sid in bundle_ids:
            continue
        out.append(row)
        if len(out) >= len(bundle_ids) + non_bundle_limit:
            break
    return out


def _synchronize_graph_slots(
    context: Dict[str, Any],
    slot_catalog: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Keep the compact graph, legal slots, and actionability in one contract."""
    ctx = dict(context)
    graph = list(ctx.get("bottleneck_action_graph") or [])
    catalog = {
        str(slot.get("slot_id") or "").strip(): slot
        for slot in slot_catalog
        if isinstance(slot, dict) and str(slot.get("slot_id") or "").strip()
    }
    graph_slot_ids = _graph_referenced_slot_ids(graph)
    current_slots = [
        slot
        for slot in (ctx.get("slot_candidates") or [])
        if isinstance(slot, dict)
    ]
    current_ids = {
        str(slot.get("slot_id") or "").strip()
        for slot in current_slots
    }
    current_slots.extend(
        catalog[slot_id]
        for slot_id in sorted(graph_slot_ids - current_ids)
        if slot_id in catalog
    )
    legal_slot_ids = {
        str(slot.get("slot_id") or "").strip()
        for slot in current_slots
        if str(slot.get("slot_id") or "").strip()
    }

    for group in graph:
        closure = group.get("legal_action_closure") or {}
        legal_actions: List[Dict[str, Any]] = []
        for bucket, actions in list(closure.items()):
            if not isinstance(actions, list):
                continue
            closure[bucket] = [
                action
                for action in actions
                if isinstance(action, dict)
                and str(action.get("slot_id") or "").strip() in legal_slot_ids
            ]
            legal_actions.extend(
                action
                for action in closure[bucket]
                if action.get("extension_eligible") is not False
            )
        group["legal_action_closure"] = {
            bucket: actions for bucket, actions in closure.items() if actions
        }
        visible_group_slot_ids = {
            str(action.get("slot_id") or "")
            for actions in group["legal_action_closure"].values()
            for action in actions
            if isinstance(action, dict) and str(action.get("slot_id") or "")
        }
        bundles = _filter_target_causal_bundles(
            group.get("target_causal_bundles") or [],
            visible_group_slot_ids,
            limit=2,
        )
        if bundles:
            group["target_causal_bundles"] = bundles
        else:
            group.pop("target_causal_bundles", None)
        executable_transforms = [
            option
            for option in (group.get("source_transform_options") or [])
            if isinstance(option, dict) and option.get("source_preflight")
        ]
        if executable_transforms:
            group["source_transform_options"] = executable_transforms
        else:
            group.pop("source_transform_options", None)
        actionability = dict(group.get("actionability") or {})
        anchor_slot_ids = [
            str(slot_id)
            for slot_id in (actionability.get("anchor_slot_ids") or [])
            if str(slot_id) in legal_slot_ids
        ]
        actionability.update({
            "actionable": bool(legal_actions or executable_transforms),
            "anchor_eligible": bool(anchor_slot_ids or executable_transforms),
            "anchor_slot_ids": anchor_slot_ids,
            "anchor_transform_kinds": [
                str(option.get("kind") or "") for option in executable_transforms
            ],
            "supported_action_count": len(legal_actions),
        })
        group["actionability"] = actionability

    ctx["bottleneck_action_graph"] = graph
    ctx["slot_candidates"] = current_slots
    return ctx


def _compact_prompt_baseline_diagnostics(diag: Any) -> Dict[str, Any]:
    if not isinstance(diag, dict):
        return {}
    metrics = ((diag.get("function_metrics") or {}).get("metrics") or {})

    def compact_record(item: Dict[str, Any]) -> Dict[str, Any]:
        return _prompt_prune_empty({
            key: item.get(key)
            for key in (
                "type",
                "related_types",
                "loop",
                "loop_uid",
                "function",
                "source_file",
                "source_lines",
                "array",
                "related_arrays",
                "operation",
                "achieved_ii",
                "target_ii",
                "constraint_ii",
                "latency_max",
                "tripcount",
                "pipelined",
                "impact_ratio",
                "criticality_status",
                "candidate_mechanisms",
                "confidence",
            )
            if item.get(key) not in (None, "", [], {})
        })

    return _prompt_prune_empty({
        "available": diag.get("available"),
        "function_metrics": {
            "metrics": {
                key: metrics.get(key)
                for key in (
                    "latency_min",
                    "latency_max",
                    "transaction_interval_min",
                    "transaction_interval_max",
                    "bram_18k",
                    "dsp",
                    "lut",
                    "ff",
                    "uram",
                )
                if metrics.get(key) not in (None, "", [], {})
            }
        },
        "bottlenecks": [
            compact_record(item)
            for item in (diag.get("bottlenecks") or [])[:8]
            if isinstance(item, dict)
        ],
        "arrays_with_port_pressure": (diag.get("arrays_with_port_pressure") or [])[:8],
        "loops_with_ii_gap": [
            compact_record(item)
            for item in (diag.get("loops_with_ii_gap") or [])[:8]
            if isinstance(item, dict)
        ],
        "top_latency_criticality_policy": diag.get("top_latency_criticality_policy") or {},
        "effective_baseline_summary": diag.get("effective_baseline_summary") or {},
        "prompt_policy": diag.get("prompt_policy") or "",
    })


def _minimal_prompt_baseline_diagnostics(diag: Any) -> Dict[str, Any]:
    if not isinstance(diag, dict):
        return {}
    metrics = ((diag.get("function_metrics") or {}).get("metrics") or {})
    return _prompt_prune_empty({
        "available": diag.get("available"),
        "function_metrics": {
            "metrics": {
                key: metrics.get(key)
                for key in (
                    "latency_max",
                    "transaction_interval_max",
                    "bram_18k",
                    "dsp",
                    "lut",
                    "ff",
                    "uram",
                )
                if metrics.get(key) not in (None, "", [], {})
            }
        },
    })


def _compact_prompt_slot_candidate(slot: Dict[str, Any]) -> Dict[str, Any]:
    evidence = slot.get("evidence") or {}
    diagnostic = evidence.get("diagnostic_evidence") or {}
    gate = diagnostic.get("criticality_gate") or {}
    baseline = slot.get("baseline_effective_state") or {}
    pipeline = baseline.get("pipeline") or {}
    partition = baseline.get("array_partition") or {}
    compact_diagnostic = {
        key: diagnostic.get(key)
        for key in (
            "support_score",
            "risk_score",
            "memory_port_supported",
            "memory_access_path_supported",
            "memory_evidence_status",
            "loop_schedule_supported",
            "loop_parallelism_supported",
            "complete_unroll_risk",
        )
        if diagnostic.get(key) not in (None, "", [], {})
    }
    if diagnostic.get("limiting_factors"):
        compact_diagnostic["limiting_factors"] = (diagnostic.get("limiting_factors") or [])[:5]
    if diagnostic.get("causal_families_supported"):
        compact_diagnostic["causal_families_supported"] = (diagnostic.get("causal_families_supported") or [])[:5]
    if gate:
        compact_diagnostic["criticality_gate"] = {
            key: gate.get(key)
            for key in ("status", "hard_reject", "reason", "impact_upper_bound_ratio")
            if gate.get(key) not in (None, "", [], {})
        }
    return _prompt_prune_empty({
        "slot_id": slot.get("slot_id"),
        "kind": slot.get("kind"),
        "file_rel": slot.get("file_rel"),
        "location": slot.get("location"),
        "target": slot.get("target"),
        "physical_slot_id": slot.get("physical_slot_id"),
        "array_instance_dimension": slot.get("array_instance_dimension"),
        "function_group": slot.get("function_group"),
        "loop_label": slot.get("loop_label"),
        "loop_uid": slot.get("loop_uid"),
        "source_line": slot.get("source_line"),
        "loop_role": slot.get("loop_role"),
        "loop_depth": slot.get("loop_depth"),
        "tripcount_class": slot.get("tripcount_class"),
        "risk_tags": (slot.get("risk_tags") or [])[:5],
        "slot_role": slot.get("slot_role"),
        "syntax_examples": (slot.get("syntax_examples") or [])[:3],
        "compile_risk_probe_examples": (
            slot.get("compile_risk_probe_examples") or []
        )[:2],
        "pragma_space": {
            key: (slot.get("pragma_space") or {}).get(key)
            for key in (
                "allowed_families",
                "allowed_variable",
                "array_dim_choices",
                "preferred_partition_dims",
                "diagnostic_access_indices",
            )
            if (slot.get("pragma_space") or {}).get(key) not in (None, "", [], {})
        },
        "mechanism_relaxation_policy": slot.get("mechanism_relaxation_policy") or {},
        "same_target_direct_qor_actions": (
            slot.get("same_target_direct_qor_actions") or []
        )[:4],
        "baseline_effective_state": {
            "pipeline": {
                key: pipeline.get(key)
                for key in (
                    "present",
                    "report_observed",
                    "target_ii",
                    "achieved_ii",
                    "latency_max",
                    "iteration_latency",
                    "tripcount",
                    "pipelined",
                )
                if pipeline.get(key) not in (None, "", [], {})
            },
            "array_partition": {
                key: partition.get(key)
                for key in ("present", "type", "factor", "dim", "variable")
                if partition.get(key) not in (None, "", [], {})
            },
            "dominated_families": baseline.get("dominated_families") or [],
        },
        "evidence": {
            "kg_positive_qor": evidence.get("kg_positive_qor"),
            "kg_source_positive_qor": evidence.get("kg_source_positive_qor"),
            "kg_binding_confidence": evidence.get("kg_binding_confidence"),
            "kg_evidence_ids": (evidence.get("kg_evidence_ids") or [])[:4],
            "selection_score": evidence.get("selection_score"),
            "bottleneck_score": evidence.get("bottleneck_score"),
            "diagnostic_evidence": compact_diagnostic,
            "protected_reason": evidence.get("protected_reason"),
        },
        "diagnostic_memory_targets": (slot.get("diagnostic_memory_targets") or [])[:1],
    })


def _compact_prompt_compile_risk(risk: Any) -> Dict[str, Any]:
    if not isinstance(risk, dict):
        return {}
    families = risk.get("families") or {}
    compact_families = {
        family: _compact_prompt_compile_risk(value)
        for family, value in families.items()
        if isinstance(value, dict)
    } if isinstance(families, dict) else {}
    return _prompt_prune_empty({
        "family": risk.get("family"),
        "risk": risk.get("risk"),
        "score": risk.get("score"),
        "reasons": (risk.get("reasons") or [])[:6],
        "tripcount": risk.get("tripcount"),
        "loop_depth": risk.get("loop_depth"),
        "access_array_count": risk.get("access_array_count"),
        "nested_loop_count": risk.get("nested_loop_count"),
        "implicit_full_expansion_upper_bound": risk.get(
            "implicit_full_expansion_upper_bound"
        ),
        "implicit_full_expansion_statically_bounded": risk.get(
            "implicit_full_expansion_statically_bounded"
        ),
        "bounded_nested_expansion": risk.get("bounded_nested_expansion"),
        "called_functions": risk.get("called_functions") or [],
        "ii1_minimal_core_allowed": risk.get("ii1_minimal_core_allowed"),
        "ii1_allowed_variant": risk.get("ii1_allowed_variant"),
        "pipeline_family_probe_only": risk.get("pipeline_family_probe_only"),
        "unroll_family_probe_only": risk.get("unroll_family_probe_only"),
        "source_confirmed_expansion_risk": risk.get(
            "source_confirmed_expansion_risk"
        ),
        "structural_probe_only": risk.get("structural_probe_only"),
        "complex_unknown_body": risk.get("complex_unknown_body"),
        "callee_expansion_risk_propagated": risk.get(
            "callee_expansion_risk_propagated"
        ),
        "risky_callees": risk.get("risky_callees") or [],
        "pipeline_allowed_variant": risk.get("pipeline_allowed_variant"),
        "safer_pipeline_ii_choices": risk.get("safer_pipeline_ii_choices"),
        "max_unroll_factor": risk.get("max_unroll_factor"),
        "full_unroll_allowed_by_envelope": risk.get("full_unroll_allowed_by_envelope"),
        "factorless_unroll_exposed": risk.get("factorless_unroll_exposed"),
        "full_unroll_minimal_core_allowed": risk.get("full_unroll_minimal_core_allowed"),
        "maximal_unroll_minimal_core_allowed": risk.get("maximal_unroll_minimal_core_allowed"),
        "high_factor_minimal_core_allowed": risk.get("high_factor_minimal_core_allowed"),
        "bounded_factor16_by_static_source": risk.get(
            "bounded_factor16_by_static_source"
        ),
        "bounded_high_factor_primary_allowed": risk.get(
            "bounded_high_factor_primary_allowed"
        ),
        "allowed_variant": risk.get("allowed_variant"),
        "safer_unroll_factors": risk.get("safer_unroll_factors"),
        "families": compact_families,
    })


def _compact_parameter_envelope(envelope: Any) -> Dict[str, Any]:
    if not isinstance(envelope, dict):
        return {}
    out: Dict[str, Any] = {}
    if envelope.get("compile_risk_selection"):
        out["compile_risk_selection"] = str(
            envelope["compile_risk_selection"]
        )
    for key in (
        "pipeline_ii_choices",
        "compile_risk_probe_only_factors",
        "array_dimension_choices",
        "preferred_array_dimensions",
        "array_partition_type_choices",
    ):
        value = envelope.get(key)
        if value:
            out[key] = value
    for key in (
        "max_unroll_factor",
        "primary_max_unroll_factor",
        "array_partition_max_factor",
    ):
        value = envelope.get(key)
        try:
            intval = int(value)
        except (TypeError, ValueError):
            continue
        if intval > 0:
            out[key] = intval
    for key in (
        "pipeline_ii1_probe_only",
        "full_unroll_allowed",
        "complete_array_partition_allowed",
    ):
        if envelope.get(key) is True:
            out[key] = True
    return out


def _action_exceeds_anchor_risk_budget(action: Dict[str, Any]) -> bool:
    """Return true only when a slot exposes no bounded parameter choice."""
    risk = action.get("compile_risk") or {}
    action_families = {
        str(value).strip().lower()
        for value in (
            list(action.get("canonical_families") or [])
            + [action.get("canonical_family"), action.get("kind")]
            + list(action.get("direct_action_families") or [])
        )
        if str(value or "").strip()
    }
    family_risks = [
        value
        for value in (risk.get("families") or {}).values()
        if isinstance(value, dict)
    ]
    risk_records = [risk] + family_risks
    if "pipeline" in action_families and any(
        record.get("safer_pipeline_ii_choices") for record in risk_records
    ):
        return False
    if "unroll" in action_families and any(
        record.get("safer_unroll_factors") for record in risk_records
    ):
        return False
    return any(
        str(record.get("risk") or "").lower() == "high"
        for record in risk_records
    )


def _compact_prompt_action(action: Dict[str, Any]) -> Dict[str, Any]:
    risk = _compact_prompt_compile_risk(action.get("compile_risk") or {})
    return _prompt_prune_empty({
        "slot_id": action.get("slot_id"),
        "kind": action.get("kind"),
        "canonical_family": action.get("canonical_family"),
        "canonical_families": action.get("canonical_families") or [],
        "canonical_family_source": action.get("canonical_family_source"),
        "slot_kind": action.get("slot_kind"),
        "location": action.get("location"),
        "source_loop_identity": action.get("source_loop_identity") or {},
        "source_confirmed_nested_loop": action.get("source_confirmed_nested_loop"),
        "nested_loop_count": action.get("nested_loop_count"),
        "role": action.get("role"),
        "direct_action_families": action.get("direct_action_families") or [],
        "allowed_variable": action.get("allowed_variable"),
        "physical_slot_id": action.get("physical_slot_id"),
        "array_instance_dimension": action.get("array_instance_dimension"),
        "source_backing_array_for_report_name": action.get("source_backing_array_for_report_name"),
        "report_name_exact_array": action.get("report_name_exact_array"),
        "alias_evidence": action.get("alias_evidence"),
        "access_arrays": (action.get("access_arrays") or [])[:5],
        "loop_depth": action.get("loop_depth"),
        "parameter_envelope": _compact_parameter_envelope(
            action.get("parameter_envelope") or {}
        ),
        "compile_risk": risk,
        "support_score": action.get("support_score"),
        "memory_evidence_status": action.get("memory_evidence_status"),
        "match_reasons": (action.get("match_reasons") or [])[:4],
        "evidence_tier": action.get("evidence_tier"),
        "exact_loop_match": action.get("exact_loop_match"),
        "extension_eligible": action.get("extension_eligible"),
        "rag_priors": (action.get("rag_priors") or [])[:3],
        "rag_dependencies": action.get("rag_dependencies") or [],
        "rag_supports": action.get("rag_supports") or [],
        "anchor_ranking": action.get("anchor_ranking") or {},
    })


def _compact_complete_prompt_action(action: Dict[str, Any]) -> Dict[str, Any]:
    """Reference one canonical slot without repeating slot-owned metadata."""
    risk = _compact_prompt_compile_risk(action.get("compile_risk") or {})
    risk_summary = {
        key: risk.get(key)
        for key in (
            "risk",
            "pipeline_family_probe_only",
            "structural_probe_only",
            "callee_expansion_risk_propagated",
            "risky_callees",
            "pipeline_allowed_variant",
            "safer_pipeline_ii_choices",
            "bounded_nested_expansion",
            "implicit_full_expansion_upper_bound",
            "allowed_variant",
            "safer_unroll_factors",
            "bounded_factor16_by_static_source",
            "bounded_high_factor_primary_allowed",
        )
        if risk.get(key) not in (None, "", [], {})
    }
    envelope = action.get("parameter_envelope") or {}
    return _prompt_prune_empty({
        "slot_id": action.get("slot_id"),
        "kind": action.get("kind"),
        "physical_slot_id": action.get("physical_slot_id"),
        "array_instance_dimension": action.get("array_instance_dimension"),
        "source_loop_identity": action.get("source_loop_identity") or {},
        "source_confirmed_nested_loop": action.get("source_confirmed_nested_loop"),
        "nested_loop_count": action.get("nested_loop_count"),
        "evidence_tier": action.get("evidence_tier"),
        "exact_loop_match": action.get("exact_loop_match"),
        "extension_eligible": action.get("extension_eligible"),
        "rag_priors": (action.get("rag_priors") or [])[:2],
        "rag_dependencies": action.get("rag_dependencies") or [],
        "rag_supports": action.get("rag_supports") or [],
        "source_backing_array_for_report_name": action.get(
            "source_backing_array_for_report_name"
        ),
        "report_name_exact_array": action.get("report_name_exact_array"),
        "parameter_envelope": _compact_parameter_envelope(envelope),
        "compile_risk": risk_summary,
    })


def _prompt_action_priority(
    action: Dict[str, Any],
) -> Tuple[float, int, int, int, int, int, float, str]:
    tier_rank = {
        "report_backed": 0,
        "source_backed": 1,
        "unknown_probe": 2,
    }.get(str(action.get("evidence_tier") or ""), 3)
    kind = str(
        action.get("canonical_family")
        or action.get("kind")
        or ""
    ).lower()
    memory_family_rank = {
        "array_partition": 0,
        "array_reshape": 1,
        "bind_storage": 2,
        "resource": 3,
        "interface": 4,
    }.get(kind, 2)
    families = {
        str(value).lower()
        for value in (action.get("direct_action_families") or action.get("families") or [])
    }
    try:
        loop_depth = int(action.get("loop_depth") or 0)
    except (TypeError, ValueError):
        loop_depth = 0
    return (
        -float((action.get("anchor_ranking") or {}).get("score") or 0.0),
        0 if action.get("exact_loop_match") else 1,
        tier_rank,
        0 if action.get("source_backing_array_for_report_name") else 1,
        memory_family_rank,
        -loop_depth if "unroll" in families else 0,
        -float(action.get("support_score") or 0.0),
        str(action.get("slot_id") or ""),
    )


def _target_causal_bundle_candidates(
    closure: Dict[str, Any],
    *,
    parent_impact_ratio: float,
    max_bundles: int = 4,
) -> List[Dict[str, Any]]:
    """Group target-derived primitives by source loop without choosing pragmas."""

    def supported_actions(bucket: str) -> List[Dict[str, Any]]:
        return [
            action
            for action in (closure.get(bucket) or [])
            if isinstance(action, dict)
            and action.get("extension_eligible") is not False
            and str(action.get("slot_id") or "")
        ]

    def loop_key(action: Dict[str, Any]) -> Tuple[str, str, int, str]:
        identity = action.get("source_loop_identity") or {}
        try:
            line = int(identity.get("line") or 0)
        except (TypeError, ValueError):
            line = 0
        return (
            str(identity.get("file") or ""),
            str(identity.get("function") or ""),
            line,
            str(identity.get("label") or action.get("location") or ""),
        )

    loop_actions: Dict[Tuple[str, str, int, str], Dict[str, List[Dict[str, Any]]]] = {}
    for role, bucket in (
        ("schedule", "schedule_actions"),
        ("parallelism", "parallelism_actions"),
        ("structure_alternative", "structure_actions"),
    ):
        for action in supported_actions(bucket):
            key = loop_key(action)
            if not any(key):
                continue
            loop_actions.setdefault(key, {}).setdefault(role, []).append(action)

    memory_actions = (
        supported_actions("bandwidth_actions")
        + supported_actions("interface_actions")
    )
    candidates: List[Tuple[float, Dict[str, Any]]] = []
    for key, roles in loop_actions.items():
        schedule = roles.get("schedule") or []
        parallelism = roles.get("parallelism") or []
        structure = roles.get("structure_alternative") or []
        if not (schedule or parallelism):
            continue

        compute_actions = schedule + parallelism
        access_arrays = sorted({
            str(array)
            for action in compute_actions
            for array in (action.get("access_arrays") or [])
            if str(array)
        })
        memory_support = [
            action
            for action in memory_actions
            if any(
                _memory_name_matches(str(action.get("allowed_variable") or ""), array)
                or _memory_name_matches(array, str(action.get("allowed_variable") or ""))
                for array in access_arrays
            )
        ]

        def memory_support_key(action: Dict[str, Any]) -> Tuple[int, int, int, Tuple[float, int, int, int, int, int, float, str]]:
            variable = str(action.get("allowed_variable") or "").lower()
            exact_access = any(
                _memory_name_matches(variable, array)
                or _memory_name_matches(array, variable)
                for array in access_arrays
            )
            local_like = variable.startswith("buff_") or variable.startswith("tmp")
            family = str(
                action.get("canonical_family")
                or action.get("kind")
                or ""
            ).lower()
            family_rank = {
                "array_partition": 0,
                "array_reshape": 1,
                "bind_storage": 2,
                "resource": 3,
                "interface": 4,
            }.get(family, 5)
            return (
                0 if exact_access else 1,
                0 if local_like else 1,
                family_rank,
                _prompt_action_priority(action),
            )

        memory_support.sort(key=memory_support_key)
        memory_support_limit = 8 if len(access_arrays) >= 3 else 6
        memory_support = memory_support[:memory_support_limit]
        reasons = {
            str(reason)
            for action in compute_actions
            for reason in (action.get("match_reasons") or [])
            if str(reason)
        }
        exact = any(action.get("exact_loop_match") for action in compute_actions)
        descendant = bool(
            reasons
            & {
                "reported_source_contained_direct_descendant_loop",
                "reported_source_contained_descendant_loop",
            }
        )
        expansion_risk = any(
            (action.get("compile_risk") or {}).get(
                "source_confirmed_expansion_risk"
            )
            for action in compute_actions
        )
        has_schedule = bool(schedule)
        has_parallelism = bool(parallelism)
        has_memory = bool(memory_support)
        score = (
            4.0 * has_schedule
            + 3.0 * has_parallelism
            + min(4.0, 0.5 * float(len(memory_support)))
            + 1.5 * (has_schedule and has_parallelism and has_memory)
            + 0.75 * exact
            + 0.5 * descendant
            - 1.5 * expansion_risk
        )
        role_slot_ids = {
            role: list(dict.fromkeys(
                str(action.get("slot_id")) for action in actions
            ))
            for role, actions in (
                ("schedule", schedule),
                ("parallelism", parallelism),
                ("memory_support", memory_support),
                ("structure_alternative", structure),
            )
            if actions
        }
        composition_relations: List[Dict[str, Any]] = []
        if has_schedule and has_parallelism:
            composition_relations.append({
                "from_role": "parallelism",
                "to_role": "schedule",
                "relation": "compatible_companion",
                "condition": "same_target_loop_and_each_action_is_independently_legal",
            })
        if has_parallelism and has_memory:
            composition_relations.append({
                "from_role": "parallelism",
                "to_role": "memory_support",
                "relation": "may_require_support",
                "condition": "parallel_access_demand_exceeds_available_memory_ports",
            })
        if has_schedule and has_memory:
            composition_relations.append({
                "from_role": "schedule",
                "to_role": "memory_support",
                "relation": "may_require_support",
                "condition": "pipeline_ii_is_limited_by_memory_port_contention",
            })
        if structure and has_schedule:
            composition_relations.append({
                "from_role": "structure_alternative",
                "to_role": "schedule",
                "relation": "alternative_or_enabler",
                "condition": "use_only_when_structure_legality_checks_are_satisfied",
            })
        candidates.append((score, {
            "source_loop": {
                name: value
                for name, value in zip(("file", "function", "line", "label"), key)
                if value not in (None, "", 0)
            },
            "binding": (
                "exact_report_loop"
                if exact
                else "source_contained_descendant"
                if descendant
                else "source_loop"
            ),
            "parent_impact_ratio": round(max(0.0, float(parent_impact_ratio or 0.0)), 6),
            "role_slot_ids": role_slot_ids,
            "composition_relations": composition_relations,
            "access_arrays": access_arrays[:8],
            "implicit_expansion_risk": expansion_risk,
            "ranking_score": round(score, 3),
            "authorship_policy": (
                "Target source/report compatibility only. The LLM independently chooses the final "
                "families, subset, and parameters; no DSE action or parameter is encoded."
            ),
        }))

    candidates.sort(key=lambda item: (
        -item[0],
        str((item[1].get("source_loop") or {}).get("file") or ""),
        int((item[1].get("source_loop") or {}).get("line") or 0),
        str((item[1].get("source_loop") or {}).get("label") or ""),
    ))
    bundles: List[Dict[str, Any]] = []
    for index, (_, candidate) in enumerate(candidates[:max_bundles]):
        bundles.append({"bundle_id": f"TCB{index:02d}", **candidate})
    return bundles


def _rerank_target_causal_bundles(
    graph: List[Dict[str, Any]],
    *,
    max_bundles_per_group: int = 2,
) -> None:
    """Promote source loops independently confirmed by another report node."""

    def identity_key(value: Dict[str, Any]) -> Tuple[str, int, str]:
        try:
            line = int(value.get("line") or 0)
        except (TypeError, ValueError):
            line = 0
        return (
            str(value.get("function") or ""),
            line,
            str(value.get("label") or ""),
        )

    exact_report_loops = {
        identity_key(action.get("source_loop_identity") or {})
        for group in graph
        for actions in (group.get("legal_action_closure") or {}).values()
        for action in actions or []
        if isinstance(action, dict)
        and action.get("exact_loop_match")
        and any(identity_key(action.get("source_loop_identity") or {}))
    }
    for group in graph:
        bundles = [
            dict(bundle)
            for bundle in (group.get("target_causal_bundles") or [])
            if isinstance(bundle, dict)
        ]
        for bundle in bundles:
            report_member = identity_key(bundle.get("source_loop") or {}) in exact_report_loops
            bundle["report_member_binding"] = report_member
            if report_member and bundle.get("binding") == "source_contained_descendant":
                bundle["ranking_score"] = round(
                    float(bundle.get("ranking_score") or 0.0) + 1.0,
                    3,
                )
        bundles.sort(key=lambda bundle: (
            -float(bundle.get("ranking_score") or 0.0),
            int((bundle.get("source_loop") or {}).get("line") or 0),
            str((bundle.get("source_loop") or {}).get("label") or ""),
        ))
        selected: List[Dict[str, Any]] = []
        for index, bundle in enumerate(bundles[:max_bundles_per_group]):
            bundle["bundle_id"] = f"TCB{index:02d}"
            selected.append(bundle)
        group["target_causal_bundles"] = selected


def _bundle_role_slot_ids(group: Dict[str, Any]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for bundle in group.get("target_causal_bundles") or []:
        if not isinstance(bundle, dict):
            continue
        bundle_id = str(bundle.get("bundle_id") or "")
        for role, slot_ids in (bundle.get("role_slot_ids") or {}).items():
            clean_role = str(role or "").strip()
            if not clean_role:
                continue
            for slot_id in slot_ids or []:
                sid = str(slot_id or "").strip()
                if not sid:
                    continue
                out.setdefault(clean_role, [])
                if sid not in out[clean_role]:
                    out[clean_role].append(sid)
                if bundle_id:
                    out.setdefault(f"bundle:{bundle_id}", [])
                    if sid not in out[f"bundle:{bundle_id}"]:
                        out[f"bundle:{bundle_id}"].append(sid)
    return out


def _synchronize_target_bundle_actionability(
    graph: List[Dict[str, Any]],
) -> None:
    for group in graph or []:
        role_slot_ids = _bundle_role_slot_ids(group)
        bundle_slots = [
            sid
            for role, slot_ids in role_slot_ids.items()
            if not role.startswith("bundle:")
            for sid in slot_ids
        ]
        bundle_slots = list(dict.fromkeys(bundle_slots))
        if not bundle_slots:
            continue
        actionability = group.setdefault("actionability", {})
        anchor_ids = list(actionability.get("anchor_slot_ids") or [])
        for sid in bundle_slots:
            if sid not in anchor_ids:
                anchor_ids.append(sid)
        actionability["anchor_slot_ids"] = anchor_ids
        actionability["anchor_eligible"] = True
        actionability["actionable"] = True
        actionability["target_bundle_anchor_slot_ids"] = bundle_slots
        actionability["target_bundle_role_slot_ids"] = {
            role: slot_ids
            for role, slot_ids in role_slot_ids.items()
            if not role.startswith("bundle:")
        }
        for bundle in group.get("target_causal_bundles") or []:
            if isinstance(bundle, dict):
                bundle["anchor_surface_synchronized"] = True

        role_by_slot: Dict[str, List[str]] = {}
        for role, slot_ids in role_slot_ids.items():
            if role.startswith("bundle:"):
                continue
            for sid in slot_ids:
                role_by_slot.setdefault(sid, [])
                if role not in role_by_slot[sid]:
                    role_by_slot[sid].append(role)
        for actions in (group.get("legal_action_closure") or {}).values():
            for action in actions or []:
                if not isinstance(action, dict):
                    continue
                sid = str(action.get("slot_id") or "").strip()
                if sid not in role_by_slot:
                    continue
                action["target_causal_bundle_roles"] = role_by_slot[sid]
                action["target_causal_bundle_anchor"] = True


def _target_bundle_slot_rows(
    graph: List[Dict[str, Any]],
    context_slot_by_id: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for group in graph or []:
        bottleneck = group.get("bottleneck") or {}
        status = str(bottleneck.get("criticality_status") or "MATERIAL").upper()
        impact = bottleneck.get("impact_ratio")
        for role, slot_ids in _bundle_role_slot_ids(group).items():
            if role.startswith("bundle:"):
                continue
            for sid in slot_ids:
                if sid in seen:
                    continue
                slot = context_slot_by_id.get(sid) or {}
                if not slot:
                    continue
                seen.add(sid)
                diagnostic = (slot.get("evidence") or {}).get("diagnostic_evidence") or {}
                rows.append({
                    "slot_id": sid,
                    "location": slot.get("location"),
                    "status": status if status in {"MATERIAL", "LOW"} else "MATERIAL",
                    "impact_upper_bound_ratio": impact,
                    "diagnostic_support_score": max(
                        0.6,
                        float(diagnostic.get("support_score") or 0.0),
                    ),
                    "causal_families_supported": (
                        diagnostic.get("causal_families_supported")
                        or (slot.get("pragma_space") or {}).get("allowed_families")
                        or []
                    ),
                    "target_causal_bundle_role": role,
                    "source": "target_causal_bundle",
                })
    return rows


def _merge_target_bundle_diagnostic_rows(
    *,
    graph: List[Dict[str, Any]],
    context_slot_by_id: Dict[str, Dict[str, Any]],
    diagnostic_supported_slot_ids: List[Any],
    diagnostic_memory_supported_slot_ids: List[Any],
    top_latency_impact_candidates: List[Dict[str, Any]],
) -> Tuple[List[Any], List[Any], List[Dict[str, Any]]]:
    bundle_rows = _target_bundle_slot_rows(graph, context_slot_by_id)
    if not bundle_rows:
        return (
            diagnostic_supported_slot_ids,
            diagnostic_memory_supported_slot_ids,
            top_latency_impact_candidates,
        )
    supported = list(diagnostic_supported_slot_ids or [])
    memory_supported = list(diagnostic_memory_supported_slot_ids or [])
    top_by_slot = {
        str(row.get("slot_id") or ""): dict(row)
        for row in top_latency_impact_candidates or []
        if str(row.get("slot_id") or "")
    }
    for row in bundle_rows:
        sid = str(row.get("slot_id") or "")
        if sid and sid not in {str(item) for item in supported}:
            supported.append(sid)
        if row.get("target_causal_bundle_role") == "memory_support" and sid not in {
            str(item) for item in memory_supported
        }:
            memory_supported.append(sid)
        if sid:
            existing = top_by_slot.get(sid, {})
            merged = dict(row)
            if existing:
                merged["diagnostic_support_score"] = max(
                    float(existing.get("diagnostic_support_score") or 0.0),
                    float(row.get("diagnostic_support_score") or 0.0),
                )
                merged["impact_upper_bound_ratio"] = (
                    existing.get("impact_upper_bound_ratio")
                    if existing.get("impact_upper_bound_ratio") is not None
                    else row.get("impact_upper_bound_ratio")
                )
            top_by_slot[sid] = merged
    merged_top = list(top_by_slot.values())
    merged_top.sort(
        key=lambda item: (
            0 if item.get("status") == "MATERIAL" else 1,
            -float(item.get("impact_upper_bound_ratio") or 0.0),
            -float(item.get("diagnostic_support_score") or 0.0),
            str(item.get("slot_id") or ""),
        )
    )
    return list(dict.fromkeys(supported)), list(dict.fromkeys(memory_supported)), merged_top


def _source_contained_descendant_loop(
    slot: Dict[str, Any],
    owner: Dict[str, Any],
    *,
    allow_nested: bool,
) -> bool:
    slot_features = slot.get("loop_features") or {}
    owner_features = owner.get("loop_features") or {}
    slot_header = _as_positive_int(slot_features.get("header_line"))
    owner_header = _as_positive_int(owner_features.get("header_line"))
    owner_end = _as_positive_int(owner_features.get("end_line"))
    slot_depth = _as_positive_int(slot_features.get("depth")) or 0
    owner_depth = _as_positive_int(owner_features.get("depth")) or 0
    if slot_header is None or owner_header is None or owner_end is None:
        return False
    expected_depth = (
        slot_depth > owner_depth
    )
    return bool(
        owner_header < slot_header <= owner_end
        and expected_depth
        and _source_file_basename(slot.get("file_rel"))
        == _source_file_basename(owner.get("file_rel"))
        and _slot_function_name(slot) == _slot_function_name(owner)
    )


def _target_causal_bundle_slot_ids(bundles: Any) -> set[str]:
    return {
        str(slot_id)
        for bundle in (bundles or [])
        if isinstance(bundle, dict)
        for slot_ids in (bundle.get("role_slot_ids") or {}).values()
        for slot_id in (slot_ids or [])
        if str(slot_id)
    }


def _filter_target_causal_bundles(
    bundles: Any,
    visible_slot_ids: set[str],
    *,
    limit: int,
) -> List[Dict[str, Any]]:
    filtered: List[Dict[str, Any]] = []
    for bundle in bundles or []:
        if not isinstance(bundle, dict):
            continue
        roles = {
            str(role): [
                str(slot_id)
                for slot_id in (slot_ids or [])
                if str(slot_id) in visible_slot_ids
            ]
            for role, slot_ids in (bundle.get("role_slot_ids") or {}).items()
        }
        roles = {role: slot_ids for role, slot_ids in roles.items() if slot_ids}
        if not (roles.get("schedule") or roles.get("parallelism")):
            continue
        source_loop = bundle.get("source_loop") or {}
        compact = {
            key: value
            for key, value in {
                "bundle_id": bundle.get("bundle_id"),
                "source_loop": {
                    name: source_loop.get(name)
                    for name in ("function", "line", "label")
                    if source_loop.get(name) not in (None, "", 0)
                },
                "binding": bundle.get("binding"),
                "role_slot_ids": roles,
                "access_arrays": (bundle.get("access_arrays") or [])[:5],
                "implicit_expansion_risk": bundle.get(
                    "implicit_expansion_risk"
                ),
                "report_member_binding": bundle.get("report_member_binding"),
                "ranking_score": bundle.get("ranking_score"),
                "composition_relations": bundle.get("composition_relations") or [],
            }.items()
            if value not in (None, "", [], {})
        }
        filtered.append(compact)
        if len(filtered) >= limit:
            break
    return filtered


def _compact_prompt_action_graph(
    graph: Any,
    *,
    max_groups: int = 8,
    max_actions_per_bucket: int = 4,
    max_bandwidth_actions: Optional[int] = None,
    expanded_bandwidth_groups: int = 0,
    preserve_supported_actions: bool = False,
) -> List[Dict[str, Any]]:
    if not isinstance(graph, list):
        return []
    compact_graph: List[Dict[str, Any]] = []
    for group_index, group in enumerate(graph):
        if not isinstance(group, dict):
            continue
        closure = group.get("legal_action_closure") or {}
        compact_closure: Dict[str, Any] = {}
        bundle_slot_ids = _target_causal_bundle_slot_ids(
            (group.get("target_causal_bundles") or [])[:2]
        )
        if isinstance(closure, dict):
            for bucket, actions in closure.items():
                if isinstance(actions, list):
                    action_limit = max_actions_per_bucket
                    if (
                        bucket == "bandwidth_actions"
                        and group_index < expanded_bandwidth_groups
                        and max_bandwidth_actions is not None
                    ):
                        action_limit = max(action_limit, max_bandwidth_actions)
                    sorted_actions = sorted(
                        [item for item in actions if isinstance(item, dict)],
                        key=_prompt_action_priority,
                    )
                    protected_actions = [
                        action
                        for action in sorted_actions
                        if str(action.get("slot_id") or "") in bundle_slot_ids
                    ]
                    if protected_actions:
                        action_limit = max(action_limit, len(protected_actions))
                    protected_ids = {
                        str(action.get("slot_id") or "")
                        for action in protected_actions
                    }
                    selected_actions = protected_actions + [
                        action
                        for action in sorted_actions
                        if str(action.get("slot_id") or "") not in protected_ids
                    ]
                    selected_actions = selected_actions[:action_limit]
                    selected_actions = _include_array_dimension_companions(
                        selected_actions,
                        sorted_actions,
                    )
                    compact_actions = [
                        (
                            _compact_prompt_action(action)
                        )
                        for action in selected_actions
                    ]
                    if compact_actions:
                        compact_closure[bucket] = compact_actions
                elif actions not in (None, "", [], {}):
                    compact_closure[bucket] = actions
        visible_slot_ids = {
            str(action.get("slot_id") or "")
            for actions in compact_closure.values()
            for action in actions
            if isinstance(action, dict) and str(action.get("slot_id") or "")
        }
        compact_group = _prompt_prune_empty({
            "bottleneck_id": group.get("bottleneck_id"),
            "bottleneck": group.get("bottleneck") or {},
            "action_space_view": group.get("action_space_view"),
            "selection_policy": group.get("selection_policy"),
            "legal_action_closure": compact_closure,
            "target_causal_bundles": _filter_target_causal_bundles(
                group.get("target_causal_bundles") or [],
                visible_slot_ids,
                limit=2,
            ),
            "source_transform_options": (group.get("source_transform_options") or [])[:4],
            "actionability": group.get("actionability") or {},
            "unresolved_limiters": (group.get("unresolved_limiters") or [])[:3],
            "unresolved_dependence": group.get("unresolved_dependence"),
        })
        # Distinct diagnostics may legitimately share the same action closure.
        # They remain separate graph nodes so multi-bottleneck coverage and
        # unresolved limiters are not erased during prompt compaction.
        compact_graph.append(compact_group)
        if len(compact_graph) >= max_groups:
            break
    return compact_graph


def _ultra_compact_prompt_action(action: Dict[str, Any]) -> Dict[str, Any]:
    risk = action.get("compile_risk") or {}
    envelope = action.get("parameter_envelope") or {}
    compact_risk = {
        key: risk.get(key)
        for key in (
            "risk",
            "reasons",
            "ii1_minimal_core_allowed",
            "pipeline_family_probe_only",
            "structural_probe_only",
            "callee_expansion_risk_propagated",
            "risky_callees",
            "pipeline_allowed_variant",
            "safer_pipeline_ii_choices",
            "implicit_full_expansion_upper_bound",
            "bounded_nested_expansion",
            "full_unroll_minimal_core_allowed",
            "maximal_unroll_minimal_core_allowed",
            "high_factor_minimal_core_allowed",
            "allowed_variant",
            "safer_unroll_factors",
            "bounded_factor16_by_static_source",
            "bounded_high_factor_primary_allowed",
        )
        if risk.get(key) not in (None, "", [], {})
    }
    if isinstance(compact_risk.get("reasons"), list):
        compact_risk["reasons"] = compact_risk["reasons"][:3]
    anchor_ranking = action.get("anchor_ranking") or {}
    return _prompt_prune_empty({
        "slot_id": action.get("slot_id"),
        "kind": action.get("kind"),
        "location": action.get("location"),
        "source_confirmed_nested_loop": action.get("source_confirmed_nested_loop"),
        "nested_loop_count": action.get("nested_loop_count"),
        "role": action.get("role"),
        "allowed_variable": action.get("allowed_variable"),
        "physical_slot_id": action.get("physical_slot_id"),
        "array_instance_dimension": action.get("array_instance_dimension"),
        "access_arrays": (action.get("access_arrays") or [])[:3],
        "parameter_envelope": _compact_parameter_envelope(envelope),
        "compile_risk": compact_risk,
        "evidence_tier": action.get("evidence_tier"),
        "exact_loop_match": True if action.get("exact_loop_match") else None,
        "extension_eligible": (
            False if action.get("extension_eligible") is False else None
        ),
        "rag_priors": (action.get("rag_priors") or [])[:3],
        "rag_dependencies": action.get("rag_dependencies") or [],
        "rag_supports": action.get("rag_supports") or [],
        "anchor_ranking": {
            key: anchor_ranking.get(key)
            for key in ("eligible", "score", "binding_gate", "risk_gate")
            if anchor_ranking.get(key) not in (None, "", [], {})
        },
    })


def _ultra_compact_prompt_action_graph(
    graph: Any,
    *,
    max_groups: int = 5,
    max_actions_per_bucket: int = 1,
    max_bandwidth_actions: int = 3,
    expanded_bandwidth_groups: int = 2,
) -> List[Dict[str, Any]]:
    if not isinstance(graph, list):
        return []
    compact_graph: List[Dict[str, Any]] = []
    for group_index, group in enumerate(graph[:max_groups]):
        if not isinstance(group, dict):
            continue
        closure = group.get("legal_action_closure") or {}
        bottleneck = group.get("bottleneck") or {}
        preserve_hot_loop_family = (
            str(bottleneck.get("type") or "") == "high_latency_function_instance"
        )
        compact_closure: Dict[str, Any] = {}
        bundle_slot_ids = _target_causal_bundle_slot_ids(
            (group.get("target_causal_bundles") or [])[:2]
        )
        if isinstance(closure, dict):
            for bucket, actions in closure.items():
                if not isinstance(actions, list):
                    continue
                action_limit = (
                    max(max_actions_per_bucket, max_bandwidth_actions)
                    if bucket == "bandwidth_actions" and group_index < expanded_bandwidth_groups
                    else max(max_actions_per_bucket, 3)
                    if preserve_hot_loop_family and bucket in {"schedule_actions", "parallelism_actions"}
                    else max_actions_per_bucket
                )
                sorted_actions = sorted(
                    [item for item in actions if isinstance(item, dict)],
                    key=_prompt_action_priority,
                )
                protected_actions = [
                    action
                    for action in sorted_actions
                    if str(action.get("slot_id") or "") in bundle_slot_ids
                ]
                if protected_actions:
                    action_limit = max(action_limit, len(protected_actions))
                protected_ids = {
                    str(action.get("slot_id") or "")
                    for action in protected_actions
                }
                selected_actions = protected_actions + [
                    action
                    for action in sorted_actions
                    if str(action.get("slot_id") or "") not in protected_ids
                ]
                selected_actions = _include_array_dimension_companions(
                    selected_actions[:action_limit],
                    sorted_actions,
                )
                compact_actions = [
                    _ultra_compact_prompt_action(action)
                    for action in selected_actions
                ]
                if compact_actions:
                    compact_closure[bucket] = compact_actions
        actionability = group.get("actionability") or {}
        visible_slot_ids = {
            str(action.get("slot_id") or "")
            for actions in compact_closure.values()
            for action in actions
            if isinstance(action, dict) and str(action.get("slot_id") or "")
        }
        compact_graph.append(_prompt_prune_empty({
            "bottleneck_id": group.get("bottleneck_id"),
            "bottleneck": {
                key: bottleneck.get(key)
                for key in (
                    "type",
                    "loop",
                    "loop_uid",
                    "function",
                    "source_owner_loop_uids",
                    "source_owner_functions",
                    "array",
                    "related_arrays",
                    "achieved_ii",
                    "target_ii",
                    "constraint_ii",
                    "latency_max",
                    "tripcount",
                    "impact_ratio",
                    "criticality_status",
                    "candidate_mechanisms",
                    "confidence",
                )
                if bottleneck.get(key) not in (None, "", [], {})
            },
            "action_space_view": group.get("action_space_view"),
            "legal_action_closure": compact_closure,
            "target_causal_bundles": _filter_target_causal_bundles(
                group.get("target_causal_bundles") or [],
                visible_slot_ids,
                limit=2,
            ),
            "source_transform_options": (group.get("source_transform_options") or [])[:1],
            "actionability": {
                key: actionability.get(key)
                for key in (
                    "actionable",
                    "anchor_eligible",
                    "anchor_slot_ids",
                    "target_bundle_anchor_slot_ids",
                    "target_bundle_role_slot_ids",
                    "supported_action_count",
                    "unresolved_reason",
                )
                if actionability.get(key) not in (None, "", [], {})
            },
            "unresolved_limiters": (group.get("unresolved_limiters") or [])[:2],
            "unresolved_dependence": group.get("unresolved_dependence"),
        }))
    return [item for item in compact_graph if item]


def _cumulative_coverage_contract(
    graph: Any,
    allowed_slot_ids: Optional[Sequence[str]] = None,
    maximum_actions: int = 16,
    anchor_group_id: str = "",
    direct_loop_impact_by_uid: Optional[Dict[str, float]] = None,
    residual_frontier: bool = False,
    source_bundle_memory_anchors: bool = False,
) -> Dict[str, Any]:
    """Select one legal anchor and expose ranked residual groups as optional."""
    if not isinstance(graph, list):
        return {}
    material_groups: List[str] = []
    seen_action_sets: set[Tuple[str, ...]] = set()
    available_slot_ids: set[str] = set()
    selectable_slot_ids: set[str] = set()
    group_records: Dict[str, Dict[str, Any]] = {}
    allowed_ids = {
        str(value).strip()
        for value in (allowed_slot_ids or [])
        if str(value).strip()
    }

    def primary_pass_eligible(action: Dict[str, Any]) -> bool:
        risk = action.get("compile_risk") or {}
        family_risks = risk.get("families") or {}
        pipeline_risk = family_risks.get("pipeline") or {}
        unroll_risk = family_risks.get("unroll") or {}
        loop_flatten_risk = family_risks.get("loop_flatten") or {}
        return not (
            risk.get("pipeline_family_probe_only")
            or pipeline_risk.get("pipeline_family_probe_only")
            or risk.get("unroll_family_probe_only")
            or unroll_risk.get("unroll_family_probe_only")
            or risk.get("structural_probe_only")
            or loop_flatten_risk.get("structural_probe_only")
        )

    def primary_contract_action(
        bucket: str,
        action: Dict[str, Any],
        bottleneck_type: str,
        related_types: set[str],
        source_memory_slot_ids: set[str],
    ) -> bool:
        if (
            bucket in {"schedule_actions", "parallelism_actions"}
            and action.get("exact_loop_match")
        ):
            return True
        if bucket == "bandwidth_actions":
            return (
                bottleneck_type in {"memory_port", "interface_port"}
                or bool(related_types & {"memory_port", "interface_port"})
                or bool(action.get("rag_supports"))
                or str(action.get("slot_id") or "") in source_memory_slot_ids
            )
        if bucket == "structure_actions" and action.get("kind") == "dataflow":
            # A DATAFLOW slot is emitted only for source-confirmed task-level
            # concurrency (multiple top-level calls or multiple top loops).
            # It may therefore anchor a material schedule/function bottleneck,
            # while the LLM still decides whether the dependencies permit it.
            return bottleneck_type in {
                "reported_material_loop",
                "high_latency_function_instance",
            }
        return bucket in {"interface_actions", "dependence_actions"}

    for group in graph:
        if not isinstance(group, dict):
            continue
        bottleneck = group.get("bottleneck") or {}
        if str(bottleneck.get("criticality_status") or "").upper() != "MATERIAL":
            continue
        bottleneck_type = str(bottleneck.get("type") or "")
        related_types = {
            str(value) for value in (bottleneck.get("related_types") or [])
        }
        source_memory_slot_ids: set[str] = set()
        if (
            group.get("actionability") or {}
        ).get("anchor_eligible"):
            # Existing target bundles bind memory support to a reported loop.
            # A probe-only schedule must not disqualify its legal memory actions.
            for bundle in group.get("target_causal_bundles") or []:
                if bundle.get("binding") == "exact_report_loop":
                    source_memory_slot_ids.update(
                        str(slot_id)
                        for slot_id in (bundle.get("role_slot_ids") or {}).get(
                            "memory_support", []
                        )
                    )
        closure = group.get("legal_action_closure") or {}
        eligible: List[Tuple[str, Dict[str, Any]]] = []
        for bucket, actions in closure.items():
            for action in actions or []:
                if not isinstance(action, dict):
                    continue
                if action.get("evidence_tier") not in {"report_backed", "source_backed"}:
                    continue
                if action.get("extension_eligible") is False:
                    continue
                slot_id = str(action.get("slot_id") or "").strip()
                if allowed_ids and slot_id not in allowed_ids:
                    continue
                if not primary_pass_eligible(action):
                    continue
                selectable_slot_ids.add(slot_id)
                eligible.append((bucket, action))
        if not eligible:
            continue
        primary_eligible = [
            (bucket, action)
            for bucket, action in eligible
            if primary_contract_action(
                bucket, action, bottleneck_type, related_types, source_memory_slot_ids
            )
        ]
        if not primary_eligible:
            continue

        action_set = tuple(sorted({
            str(action.get("slot_id") or "")
            for _, action in primary_eligible
            if action.get("slot_id")
        }))
        if not action_set or action_set in seen_action_sets:
            continue
        seen_action_sets.add(action_set)
        group_id = str(group.get("bottleneck_id") or "")
        if not group_id:
            continue
        material_groups.append(group_id)
        extension_action_set = tuple(sorted({
            str(action.get("slot_id") or "")
            for bucket, action in primary_eligible
            if action.get("slot_id")
        }))
        all_action_set = tuple(sorted({
            str(action.get("slot_id") or "")
            for _, action in eligible
            if action.get("slot_id")
        }))
        group_records[group_id] = {
            "group": group,
            "eligible": primary_eligible,
            "action_set": action_set,
            "extension_action_set": extension_action_set,
            "all_action_set": all_action_set,
        }
        for _, action in primary_eligible:
            slot_id = str(action.get("slot_id") or "")
            if slot_id:
                available_slot_ids.add(slot_id)
    if not material_groups:
        return {
            "feasible": False,
            "reason": "no report/source-backed MATERIAL loop or bandwidth action",
        }

    requested_anchor = str(anchor_group_id or "").strip()
    selected_anchor = (
        requested_anchor
        if requested_anchor in material_groups
        else material_groups[0]
    )
    anchor_source = (
        "same_target_direct_qor"
        if requested_anchor == selected_anchor and requested_anchor
        else "target_diagnostics"
    )
    extension_groups = [
        group_id for group_id in material_groups if group_id != selected_anchor
    ]
    extension_frontier: List[Dict[str, Any]] = []
    anchor_record = group_records[selected_anchor]
    anchor_group = anchor_record["group"]
    anchor_bottleneck = anchor_group.get("bottleneck") or {}
    anchor_loop_uid = str(anchor_bottleneck.get("loop_uid") or "").strip()
    anchor_slots = set(anchor_record["action_set"])
    parallelism_slots = list(dict.fromkeys(
        str(action.get("slot_id") or "")
        for bucket, action in anchor_record["eligible"]
        if bucket == "parallelism_actions"
        and action.get("exact_loop_match")
        and action.get("slot_id")
    ))
    bandwidth_slots = list(dict.fromkeys(
        str(action.get("slot_id") or "")
        for bucket, action in anchor_record["eligible"]
        if bucket == "bandwidth_actions"
        and action.get("slot_id")
    ))
    related_types = {
        str(value)
        for value in (anchor_bottleneck.get("related_types") or [])
    }
    achieved_ii = int(anchor_bottleneck.get("achieved_ii") or 0)
    target_ii = int(anchor_bottleneck.get("target_ii") or 0)
    if (
        "memory_port" in ({str(anchor_bottleneck.get("type") or "")} | related_types)
        and achieved_ii > target_ii > 0
        and len(parallelism_slots) > 1
        and bandwidth_slots
    ):
        extension_frontier.append({
            "relation": "same_limiter_support",
            "group_id": selected_anchor,
            "parallelism_slot_ids": parallelism_slots,
            "bandwidth_slot_ids": bandwidth_slots,
        })

    direct_impacts = direct_loop_impact_by_uid or {}
    residual_candidates: List[Tuple[float, int, Dict[str, Any]]] = []
    anchor_owner_uids = {
        anchor_loop_uid,
        *(
            str(value)
            for value in (anchor_bottleneck.get("source_owner_loop_uids") or [])
            if str(value)
        ),
    } - {""}
    for graph_index, group_id in enumerate(extension_groups):
        record = group_records[group_id]
        bottleneck = record["group"].get("bottleneck") or {}
        loop_uid = str(bottleneck.get("loop_uid") or "").strip()
        owner_uids = {
            loop_uid,
            *(
                str(value)
                for value in (bottleneck.get("source_owner_loop_uids") or [])
                if str(value)
            ),
        } - {""}
        unique_slots = sorted(
            set(record["extension_action_set"]) - anchor_slots
        )
        impact_ratio = direct_impacts.get(loop_uid)
        if impact_ratio is None:
            try:
                impact_ratio = float(bottleneck.get("impact_ratio") or 0.0)
            except (TypeError, ValueError):
                impact_ratio = 0.0
        function = str(bottleneck.get("function") or "").strip()
        owner_functions = {
            function,
            *(
                str(value)
                for value in (bottleneck.get("source_owner_functions") or [])
                if str(value)
            ),
        } - {""}
        anchor_functions = {
            str(anchor_bottleneck.get("function") or "").strip(),
            *(
                str(value)
                for value in (anchor_bottleneck.get("source_owner_functions") or [])
                if str(value)
            ),
        } - {""}
        same_scope = bool(
            (anchor_owner_uids and owner_uids and anchor_owner_uids & owner_uids)
            or (
                (not anchor_owner_uids or not owner_uids)
                and anchor_functions
                and owner_functions
                and anchor_functions & owner_functions
            )
        )
        if (
            same_scope
            or not unique_slots
        ):
            continue
        residual_candidates.append((
            float(impact_ratio),
            graph_index,
            {
                "relation": "independent_residual",
                "group_id": group_id,
                "loop_uid": loop_uid or None,
                "function": function or None,
                "residual_impact_ratio": round(float(impact_ratio), 8),
                "eligible_slot_ids": unique_slots,
            },
        ))
    if residual_candidates:
        ranked_residuals = sorted(
            residual_candidates,
            key=lambda item: (-item[0], item[1]),
        )
        for _, _, residual in ranked_residuals:
            extension_frontier.append({
                key: value
                for key, value in residual.items()
                if value not in (None, "", [], {})
            })
        extension_groups = [
            str(residual["group_id"])
            for _, _, residual in ranked_residuals
        ]
    else:
        extension_groups = []

    contract = {
        "feasible": True,
        "required_group_ids": [selected_anchor],
        "optional_extension_group_ids": extension_groups,
        "anchor_source": anchor_source,
        "minimum_total_actions": 1,
        "maximum_total_actions": min(
            max(1, int(maximum_actions)),
            max(1, len(selectable_slot_ids or available_slot_ids)),
        ),
        "policy": (
            "Preserve the strongest report/source-backed anchor. Use only the measured "
            "same-limiter or independent residual opportunities in extension_frontier."
        ),
    }
    contract["extension_frontier"] = extension_frontier
    return contract


def _direct_loop_impact_ratios(diagnostics: Dict[str, Any]) -> Dict[str, float]:
    metrics = (diagnostics.get("function_metrics") or {}).get("metrics") or {}
    top_latency = metrics.get("latency_max")
    if not isinstance(top_latency, int) or top_latency <= 0:
        return {}
    ratios: Dict[str, float] = {}
    loop_metrics = (diagnostics.get("effective_baseline") or {}).get("loop_metrics") or []
    for record in loop_metrics:
        loop_uid = str((record.get("scope") or {}).get("loop_uid") or "").strip()
        loop_latency = (record.get("metrics") or {}).get("latency_max")
        if not loop_uid or not isinstance(loop_latency, int) or loop_latency <= 0:
            continue
        ratios[loop_uid] = max(
            ratios.get(loop_uid, 0.0),
            min(1.0, loop_latency / float(top_latency)),
        )
    return ratios


def _single_config_schema_with_coverage(
    response_format: Any,
    contract: Dict[str, Any],
    allowed_slot_ids: Optional[Sequence[str]] = None,
) -> Any:
    """Bind the provider-neutral strict schema to target graph capacity."""
    if not isinstance(response_format, dict) or not contract.get("feasible"):
        return response_format
    schema = json.loads(json.dumps(response_format))
    try:
        config = schema["properties"]["config"]
        fills = config["properties"]["fills"]
        frontier = config["properties"]["frontier_group_ids"]
    except (KeyError, TypeError):
        return response_format
    required_groups = [str(value) for value in contract.get("required_group_ids") or [] if str(value)]
    extension_groups = [
        str(value)
        for value in contract.get("optional_extension_group_ids") or []
        if str(value)
    ]
    allowed_groups = list(dict.fromkeys(required_groups + extension_groups))
    min_actions = int(contract.get("minimum_total_actions") or 1)
    max_actions = int(contract.get("maximum_total_actions") or 16)
    fills["minItems"] = min_actions
    fills["maxItems"] = max(min_actions, max_actions)
    prompt_slot_ids = sorted({
        str(value).strip()
        for value in (allowed_slot_ids or [])
        if str(value).strip()
    })
    if prompt_slot_ids:
        fills["items"]["properties"]["slot_id"] = {
            "type": "string",
            "enum": prompt_slot_ids,
        }
    if allowed_groups:
        frontier["minItems"] = len(required_groups)
        frontier["maxItems"] = len(allowed_groups)
        frontier["items"] = {"type": "string", "enum": allowed_groups}
    return schema


def _ultra_compact_prompt_slot_candidate(slot: Dict[str, Any]) -> Dict[str, Any]:
    pragma_space = slot.get("pragma_space") or {}
    policy = slot.get("mechanism_relaxation_policy") or {}
    return _prompt_prune_empty({
        "slot_id": slot.get("slot_id"),
        "kind": slot.get("kind"),
        "location": slot.get("location"),
        "target": slot.get("target"),
        "physical_slot_id": slot.get("physical_slot_id"),
        "array_instance_dimension": slot.get("array_instance_dimension"),
        "loop_uid": slot.get("loop_uid"),
        "syntax_examples": _family_covering_syntax_examples(
            slot.get("syntax_examples") or [],
            pragma_space.get("allowed_families") or [],
            max_examples=2,
        ),
        "compile_risk_probe_examples": (
            slot.get("compile_risk_probe_examples") or []
        )[:1],
        "pragma_space": {
            key: pragma_space.get(key)
            for key in (
                "allowed_families",
                "allowed_variable",
                "array_dim_choices",
                "preferred_partition_dims",
            )
            if pragma_space.get(key) not in (None, "", [], {})
        },
        "mechanism_relaxation_policy": _compact_parameter_envelope(policy),
        "same_target_direct_qor_actions": (
            slot.get("same_target_direct_qor_actions") or []
        )[:2],
    })


def _compact_prompt_evidence_cards(cards: Any, limit: int = 3) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for card in cards or []:
        if not isinstance(card, dict):
            continue
        source_qor = card.get("source_qor") or {}
        reliability = card.get("qor_reliability") or {}
        prior = card.get("mechanism_closure_prior") or {}
        transfer_match = prior.get("transfer_match") or {}
        applicability = card.get("target_applicability") or {}
        compact_prior = _prompt_prune_empty({
            "role_chain": prior.get("role_chain"),
            "dependencies": prior.get("dependencies"),
            "family_bindings": prior.get("family_bindings"),
            "transfer_match": {
                "status": transfer_match.get("status"),
                "covered_target_roles": transfer_match.get("covered_target_roles"),
                "missing_required_roles": transfer_match.get("missing_required_roles"),
                "priority_weighted_role_coverage": transfer_match.get("priority_weighted_role_coverage"),
            },
        })
        out.append(_prompt_prune_empty({
            "id": card.get("id"),
            "evidence_role": card.get("evidence_role"),
            "source_qor": {
                "polarity": source_qor.get("polarity"),
                "speedup": source_qor.get("speedup"),
                "pair_status": source_qor.get("pair_status"),
            },
            "qor_reliability": {
                "status": reliability.get("status"),
                "eligible_positive_prior": reliability.get("eligible_positive_prior"),
            },
            "transfer_score": card.get("transfer_score"),
            "transferable_qor_score": card.get("transferable_qor_score"),
            "target_applicability": {
                key: applicability.get(key)
                for key in (
                    "status",
                    "direct_target_comparable",
                    "same_kernel",
                    "same_environment",
                    "same_source",
                    "same_baseline_configuration",
                    "evidence_use",
                )
                if applicability.get(key) not in (None, "", [], {})
            },
            "mechanism": _action_free_mechanism(card.get("mechanism")),
            "mechanism_closure_prior": compact_prior,
            "target_type": card.get("target_type"),
            "qor_evidence": card.get("qor_evidence"),
            "speedup": card.get("speedup"),
            "matched_slots": (card.get("matched_slots") or [])[:4],
        }))
        if len(out) >= limit:
            break
    return out


def _action_free_mechanism(mechanism: Any) -> Dict[str, Any]:
    if not isinstance(mechanism, dict):
        return {}
    forbidden = {
        "key_directives",
        "directives",
        "directive_lines",
        "actions",
        "action_sequence",
        "targets",
        "target_paths",
        "candidate_pragmas",
    }
    return {
        str(key): value
        for key, value in mechanism.items()
        if str(key) not in forbidden and value not in (None, "", [], {})
    }


_RAG_ROLE_BY_FAMILY = {
    "pipeline": "schedule",
    "unroll": "parallelism",
    "array_partition": "banking",
    "array_reshape": "banking",
    "bind_storage": "banking",
    "resource": "banking",
    "interface": "interface",
    "loop_flatten": "structure",
    "dataflow": "task_parallelism",
    "inline": "structure",
    "stream": "streaming",
}


def _legal_projected_parameters(
    family: str,
    parameters: Any,
    envelope: Any,
) -> Dict[str, Any]:
    params = dict(parameters or {})
    bounds = dict(envelope or {})
    if family == "pipeline" and "ii" in params:
        choices = {int(value) for value in bounds.get("pipeline_ii_choices") or []}
        if choices and int(params["ii"]) not in choices:
            params.pop("ii", None)
    elif family == "unroll" and "factor" in params:
        max_factor = int(bounds.get("max_unroll_factor") or 0)
        if max_factor and int(params["factor"]) > max_factor:
            params.pop("factor", None)
    elif family in {"array_partition", "array_reshape"}:
        if "factor" in params:
            max_factor = int(bounds.get("array_partition_max_factor") or 0)
            if max_factor and int(params["factor"]) > max_factor:
                params.pop("factor", None)
        dimension_key = "dim" if "dim" in params else "dimension"
        if dimension_key in params:
            dimension_choices = {
                int(value)
                for value in bounds.get("array_dimension_choices") or []
            }
            try:
                dimension = int(params[dimension_key])
            except (TypeError, ValueError):
                params.pop(dimension_key, None)
            else:
                if dimension_choices and dimension not in dimension_choices:
                    params.pop(dimension_key, None)
        partition_type_key = (
            "partition_type" if "partition_type" in params else "type"
        )
        if partition_type_key in params:
            type_choices = {
                str(value).strip().lower()
                for value in bounds.get("array_partition_type_choices") or []
            }
            partition_type = str(params[partition_type_key]).strip().lower()
            if type_choices and partition_type not in type_choices:
                params.pop(partition_type_key, None)
    return params


def _parameter_projection(
    family: str,
    parameters: Any,
    envelope: Any,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Separate historical observations from their current legal projection."""
    observed = dict(parameters or {})
    legal = _legal_projected_parameters(family, observed, envelope)
    rejected = {
        key: value
        for key, value in observed.items()
        if key not in legal
    }
    return observed, legal, rejected


def _binding_family_compatible(source_family: str, target_family: str) -> bool:
    source = str(source_family or "").lower()
    target = str(target_family or "").lower()
    return source == target or (source == "resource" and target == "bind_storage")


def _target_loop_header_line(action: Dict[str, Any]) -> Optional[int]:
    """Recover a loop header from either rich AST metadata or compact slot IDs."""
    features = action.get("loop_features") or {}
    for value in (features.get("header_line"), action.get("source_line")):
        try:
            line = int(value)
        except (TypeError, ValueError):
            continue
        if line > 0:
            return line
    for value, pattern in (
        (action.get("loop_uid"), r"\|line:(\d+)\b"),
        (action.get("location"), r"/loop_L(\d+)\b"),
        (action.get("loop_label"), r"^loop_L(\d+)\b"),
    ):
        match = re.search(pattern, str(value or ""))
        if match:
            return int(match.group(1))
    return None


def _slot_identity_matches(source_action: Dict[str, Any], target: Dict[str, Any]) -> bool:
    """Return whether a target-side legal slot is the same structural object."""
    action = target.get("action") or {}
    target_kind = str(source_action.get("target_kind") or "")
    target_token = str(source_action.get("target_token") or "").strip()
    scope_token = str(source_action.get("scope_token") or "").strip()
    source_file = str(source_action.get("source_file") or "").strip()
    normalized_line = source_action.get("normalized_source_line")

    function_names = {
        str(value).strip()
        for value in (
            action.get("function_group"),
            action.get("normalized_function"),
            action.get("function"),
            *(action.get("function_aliases") or []),
        )
        if str(value or "").strip()
    }
    if scope_token and function_names and scope_token not in function_names:
        return False

    if target_kind == "array":
        variable = str(
            action.get("allowed_variable")
            or (action.get("pragma_space") or {}).get("allowed_variable")
            or action.get("target")
            or ""
        ).strip()
        if not target_token or variable != target_token:
            return False
        source_parameters = (
            source_action.get("observed_parameters")
            or source_action.get("parameters")
            or {}
        )
        source_dimension = source_parameters.get(
            "dim", source_parameters.get("dimension")
        )
        target_dimension = action.get("array_instance_dimension")
        if source_dimension is not None and target_dimension is not None:
            try:
                if int(source_dimension) != int(target_dimension):
                    return False
            except (TypeError, ValueError):
                return False
        target_file = str(action.get("file_rel") or "").strip()
        if source_file and target_file and Path(source_file).name != Path(target_file).name:
            return False
        decl_line = (action.get("array_features") or {}).get("decl_line")
        if (
            source_action.get("directive_origin") == "source_pragma"
            and normalized_line is not None
            and decl_line is not None
        ):
            return int(decl_line) <= int(normalized_line)
        return True

    if target_kind == "function":
        return bool(target_token and target_token in function_names)

    if target_kind == "interface":
        variable = str(
            action.get("allowed_variable")
            or (action.get("pragma_space") or {}).get("allowed_variable")
            or action.get("target")
            or ""
        ).strip()
        return bool(target_token and target_token == variable)

    if target_kind != "loop":
        return False

    identifiers = {
        str(value).strip()
        for value in (
            action.get("location"),
            action.get("loop_label"),
            action.get("loop_uid"),
        )
        if str(value or "").strip()
    }
    if target_token:
        short_target = target_token.rsplit("/", 1)[-1]
        if target_token in identifiers or short_target in identifiers:
            return True

    if normalized_line is None:
        return False
    target_file = str(action.get("file_rel") or "").strip()
    if source_file and target_file and Path(source_file).name != Path(target_file).name:
        return False
    features = action.get("loop_features") or {}
    header = _target_loop_header_line(action)
    if (
        source_action.get("directive_origin") == "source_pragma"
        and header is not None
        and header == int(normalized_line) - 1
    ):
        # An in-source loop pragma belongs to the loop whose opening brace is
        # immediately before its normalized insertion position.  Compact
        # target slots retain this header in loop_uid/location even when the
        # richer loop span was pruned from the prompt.
        return True
    try:
        line = int(normalized_line)
        header = int(header)
        end = int(features.get("end_line", header))
    except (TypeError, ValueError):
        return False
    if source_action.get("directive_origin") == "source_pragma":
        # A source pragma line is an insertion position inside its enclosing
        # loop body.  A loop beginning on that same normalized line has not
        # been entered yet and is therefore not the pragma owner.
        return header < line <= end
    return header <= line <= end


def _slot_identity_rank(
    source_action: Dict[str, Any],
    target: Dict[str, Any],
) -> Tuple[int, int]:
    """Prefer the exact named loop, then the smallest source loop containing it."""
    action = target.get("action") or {}
    target_token = str(source_action.get("target_token") or "").strip()
    if source_action.get("target_kind") == "array":
        try:
            line = int(source_action.get("normalized_source_line"))
            decl = int((action.get("array_features") or {}).get("decl_line"))
        except (TypeError, ValueError):
            return (0, 0)
        return (0, max(0, line - decl))
    identifiers = {
        str(value).strip()
        for value in (
            action.get("location"),
            action.get("loop_label"),
            action.get("loop_uid"),
        )
        if str(value or "").strip()
    }
    if target_token and (
        target_token in identifiers or target_token.rsplit("/", 1)[-1] in identifiers
    ):
        return (0, 0)
    features = action.get("loop_features") or {}
    try:
        header = int(_target_loop_header_line(action))
        end = int(features.get("end_line", header))
        line = int(source_action.get("normalized_source_line"))
    except (TypeError, ValueError):
        return (2, 0)
    return (1, (end - header) * 2 + abs(line - header))


def _target_action_catalog(
    graph: List[Dict[str, Any]],
    target_slot_catalog: Any,
) -> List[Dict[str, Any]]:
    """Build one legal target catalog; graph visibility remains an annotation."""
    slots = {
        str(slot.get("slot_id") or ""): slot
        for slot in (target_slot_catalog or [])
        if isinstance(slot, dict) and str(slot.get("slot_id") or "")
    }
    catalog: List[Dict[str, Any]] = []
    seen: set[Tuple[str, str]] = set()
    for group_index, group in enumerate(graph):
        impact = float((group.get("bottleneck") or {}).get("impact_ratio") or 0.0)
        for bucket, target_actions in (group.get("legal_action_closure") or {}).items():
            role = {
                "schedule_actions": "schedule",
                "parallelism_actions": "parallelism",
                "bandwidth_actions": "banking",
                "interface_actions": "interface",
                "structure_actions": "structure",
                "dependence_actions": "dependence",
            }.get(str(bucket), "mechanism")
            for target_action in target_actions or []:
                if not isinstance(target_action, dict):
                    continue
                if target_action.get("evidence_tier") not in {
                    None,
                    "report_backed",
                    "source_backed",
                }:
                    continue
                sid = str(target_action.get("slot_id") or "")
                family = str(
                    target_action.get("canonical_family")
                    or target_action.get("kind")
                    or ""
                ).lower()
                merged = {**(slots.get(sid) or {}), **target_action}
                catalog.append({
                    "group_index": group_index,
                    "impact": impact,
                    "role": role,
                    "family": family,
                    "action": merged,
                    "graph_visible": True,
                })
                seen.add((sid, family))

    for sid, slot in slots.items():
        pragma_space = slot.get("pragma_space") or {}
        families = list(pragma_space.get("allowed_families") or [])
        if not families and slot.get("kind"):
            families = [slot.get("kind")]
        for raw_family in families:
            family = str(raw_family or "").lower()
            if not family or (sid, family) in seen:
                continue
            envelope = dict(slot.get("mechanism_relaxation_policy") or {})
            if family in {"array_partition", "array_reshape"}:
                instance_dimension = int(slot.get("array_instance_dimension") or 0)
                rank = int((slot.get("array_features") or {}).get("rank") or 0)
                if instance_dimension > 0:
                    envelope["array_dimension_choices"] = [instance_dimension]
                elif rank > 0 and not envelope.get("array_dimension_choices"):
                    envelope["array_dimension_choices"] = list(range(1, rank + 1))
            action = {
                **slot,
                "slot_id": sid,
                "kind": family,
                "canonical_family": family,
                "allowed_variable": pragma_space.get("allowed_variable") or slot.get("target"),
                "parameter_envelope": envelope,
                "evidence_tier": "source_backed",
            }
            catalog.append({
                "group_index": None,
                "impact": 0.0,
                "role": _RAG_ROLE_BY_FAMILY.get(family, "mechanism"),
                "family": family,
                "action": action,
                "graph_visible": False,
            })
            seen.add((sid, family))
    return catalog


def _include_array_dimension_companions(
    selected: Sequence[Dict[str, Any]],
    legal_rows: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Keep additive dimensions when one action at a physical site is visible."""
    visible = [row for row in selected if isinstance(row, dict)]
    visible_ids = {
        str(row.get("slot_id") or "") for row in visible if row.get("slot_id")
    }
    physical_families = {
        (
            str(row.get("physical_slot_id") or ""),
            str(row.get("kind") or "").lower(),
        )
        for row in visible
        if row.get("physical_slot_id")
        and row.get("array_instance_dimension") is not None
    }
    companions = sorted(
        (
            row
            for row in legal_rows
            if (
                str(row.get("physical_slot_id") or ""),
                str(row.get("kind") or "").lower(),
            )
            in physical_families
            and str(row.get("slot_id") or "") not in visible_ids
        ),
        key=lambda row: (
            str(row.get("physical_slot_id") or ""),
            int(row.get("array_instance_dimension") or 0),
            str(row.get("slot_id") or ""),
        ),
    )
    return visible + companions


def _evidence_action_discriminator(
    family: str,
    parameters: Any,
) -> Tuple[Tuple[str, Any], ...]:
    """Identify additive instances without treating parameter alternatives as actions."""
    params = parameters if isinstance(parameters, dict) else {}
    fam = str(family or "").strip().lower()
    if fam not in {"array_partition", "array_reshape"}:
        return ()
    try:
        dimension = int(params.get("dim", params.get("dimension")))
    except (TypeError, ValueError):
        dimension = 0
    return (("dimension", dimension),) if dimension > 0 else ()


def _bound_action_key(
    slot_id: str,
    family: str,
    discriminator: Tuple[Tuple[str, Any], ...],
) -> str:
    payload = {
        "slot_id": str(slot_id or ""),
        "family": str(family or "").lower(),
        "instance": dict(discriminator),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _project_rag_evidence_to_action_graph(
    cards: Any,
    graph: Any,
    *,
    preserve_group_ids: bool = False,
    target_slot_catalog: Any = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Bind RAG evidence to target actions without mutating the action surface."""
    projected_graph = json.loads(json.dumps(graph or []))
    projection_rows: List[Dict[str, Any]] = []
    for card in cards or []:
        if not isinstance(card, dict):
            continue
        prior = card.get("mechanism_closure_prior") or {}
        closure = card.get("canonical_action_closure") or {}
        source_actions = list(
            prior.get("action_sequence")
            or closure.get("actions")
            or card.get("historical_mechanism_actions")
            or []
        )
        if not source_actions:
            source_actions = [
                {
                    "action_id": f"R{role_index:02d}_{family_index:02d}",
                    "family": str(family).strip().lower(),
                    "role": str(row.get("role") or "").strip(),
                    "parameters": {},
                }
                for role_index, row in enumerate(prior.get("role_chain") or [])
                if isinstance(row, dict)
                for family_index, family in enumerate(row.get("families") or [])
                if str(family).strip()
            ]
        if not source_actions:
            source_actions = [
                {
                    "action_id": f"F{index:02d}",
                    "family": family,
                    "role": _RAG_ROLE_BY_FAMILY.get(str(family), "mechanism"),
                    "parameters": {},
                }
                for index, family in enumerate(
                    (card.get("mechanism") or {}).get("families") or []
                )
            ]
        if not source_actions:
            continue
        dependencies = list(
            prior.get("action_dependencies") or closure.get("dependencies") or []
        )
        applicability = card.get("target_applicability") or {}
        reliability = card.get("qor_reliability") or {}
        direct = bool(
            applicability.get("direct_target_comparable")
            or str(card.get("evidence_role") or "")
            == "same_task_environment_matched_positive"
        )
        try:
            source_speedup = float((card.get("source_qor") or {}).get("speedup"))
        except (TypeError, ValueError):
            source_speedup = 0.0
        positive = bool(
            reliability.get("eligible_positive_prior")
            and str((card.get("source_qor") or {}).get("polarity") or "")
            == "positive"
            and source_speedup > 1.0
        )
        evidence_id = str(card.get("evidence_id") or card.get("id") or "")
        graph_bound_pairs = {
            (
                str(row.get("slot_id") or ""),
                str(row.get("family") or "").lower(),
            )
            for row in ((card.get("graph_binding") or {}).get("current_legal_slot_families") or [])
            if isinstance(row, dict)
            and str(row.get("slot_id") or "")
            and str(row.get("family") or "")
        }
        mapped_source_ids: set[str] = set()
        mapped_slot_ids: set[str] = set()
        target_catalog = _target_action_catalog(
            projected_graph,
            target_slot_catalog,
        )

        target_by_source_id: Dict[str, List[Dict[str, Any]]] = {}
        source_scope_to_group: Dict[str, int] = {}
        assigned_target_keys: set[Tuple[str, str, Tuple[Tuple[str, Any], ...]]] = set()
        evidence_bindings: List[Dict[str, Any]] = []
        for source_index, source_action in enumerate(source_actions):
            if not isinstance(source_action, dict):
                continue
            source_id = str(source_action.get("action_id") or f"A{source_index:02d}")
            source_family = str(source_action.get("family") or "").lower()
            source_role = str(
                source_action.get("role")
                or _RAG_ROLE_BY_FAMILY.get(source_family, "mechanism")
            )
            source_parameters = (
                source_action.get("observed_parameters")
                or source_action.get("parameters")
                or {}
            )
            scope_parts = [
                str(source_action.get(key) or "").strip()
                for key in ("scope_token", "target_token")
                if str(source_action.get(key) or "").strip()
            ]
            source_scope = "|".join(scope_parts) or f"unscoped:{source_id}"
            has_structural_identity = bool(
                source_action.get("target_kind")
                and (
                    source_action.get("target_token")
                    or source_action.get("normalized_source_line") is not None
                )
            )
            candidates = []
            for target in target_catalog:
                if direct and has_structural_identity:
                    if not _binding_family_compatible(source_family, target["family"]):
                        continue
                    if not _slot_identity_matches(source_action, target):
                        continue
                elif not (
                    _binding_family_compatible(source_family, target["family"])
                    or (
                        source_role == target["role"]
                        and source_role in {"banking", "structure"}
                    )
                ):
                    continue
                target_pair = (
                    str(target["action"].get("slot_id") or ""),
                    str(target["family"]),
                )
                if (
                    graph_bound_pairs
                    and not (direct and has_structural_identity)
                    and target_pair not in graph_bound_pairs
                ):
                    continue
                observed_parameters, legal_parameters, rejected_parameters = _parameter_projection(
                    str(target["family"]),
                    source_parameters,
                    target["action"].get("parameter_envelope") or {},
                )
                source_has_dimension = (
                    "dim" in source_parameters or "dimension" in source_parameters
                )
                legal_has_dimension = (
                    "dim" in legal_parameters or "dimension" in legal_parameters
                )
                if source_has_dimension and not legal_has_dimension:
                    continue
                discriminator = _evidence_action_discriminator(
                    str(target["family"]),
                    legal_parameters,
                )
                target_key = (*target_pair, discriminator)
                if (
                    target_key in assigned_target_keys
                    and not (direct and has_structural_identity)
                ):
                    continue
                candidates.append({
                    **target,
                    "identity_rank": _slot_identity_rank(source_action, target),
                    "observed_parameters": observed_parameters,
                    "legal_parameters": legal_parameters,
                    "rejected_parameters": rejected_parameters,
                    "discriminator": discriminator,
                })
            preferred_group = source_scope_to_group.get(source_scope)
            if preferred_group is not None:
                same_group = [
                    target
                    for target in candidates
                    if target["group_index"] == preferred_group
                ]
                if same_group:
                    candidates = same_group
            if not candidates:
                continue
            candidates.sort(key=lambda target: (
                0 if (direct and has_structural_identity) else 1,
                target.get("identity_rank", (2, 0)),
                0 if target["family"] == source_family else 1,
                0 if target.get("graph_visible") else 1,
                0 if target["action"].get("exact_loop_match") else 1,
                -float(target["impact"]),
                _prompt_action_priority(target["action"]),
            ))
            selected = candidates[0]
            target_action = selected["action"]
            discriminator = selected["discriminator"]
            target_key = (
                str(target_action.get("slot_id") or ""),
                str(selected["family"]),
                discriminator,
            )
            assigned_target_keys.add(target_key)
            if selected["group_index"] is not None:
                source_scope_to_group.setdefault(source_scope, int(selected["group_index"]))
            legal_parameters = selected["legal_parameters"]
            observed_parameters = selected["observed_parameters"]
            rejected_parameters = selected["rejected_parameters"]
            group_index = selected["group_index"]
            binding = _prompt_prune_empty({
                "source_action_id": source_id,
                "source_role": source_role,
                "source_family": source_family,
                "target_action_key": _bound_action_key(
                    target_key[0],
                    target_key[1],
                    discriminator,
                ),
                "target_slot_id": target_key[0],
                "target_family": str(selected["family"]),
                "target_role": str(selected["role"]),
                "target_bottleneck_id": (
                    str(projected_graph[int(group_index)].get("bottleneck_id") or "")
                    if group_index is not None
                    else ""
                ),
                "evidence_tier": target_action.get("evidence_tier"),
                "exact_loop_match": target_action.get("exact_loop_match"),
                "binding_mode": (
                    "exact_structural_identity"
                    if direct and has_structural_identity
                    else "role_family_projection"
                ),
                "target_visibility": (
                    "graph_visible"
                    if selected.get("graph_visible")
                    else "legal_universe_only"
                ),
                "source_evidence_state": source_action.get("evidence_state"),
                "source_parameter_intensity": _rag_parameter_intensity_tags(
                    source_family,
                    observed_parameters,
                ),
                "parameter_projection_status": (
                    "out_of_envelope" if rejected_parameters else "exact"
                ),
                "out_of_envelope_parameter_names": sorted(rejected_parameters),
                "target_parameter_envelope": _target_parameter_envelope_summary(
                    target_action
                ),
                "target_compile_risk": _compact_prompt_compile_risk(
                    target_action.get("compile_risk") or {}
                ),
                "binding_use": "evidence_prior_only_not_action_surface_mutation",
            })
            evidence_bindings.append(binding)
            target_by_source_id[source_id] = [binding]
            mapped_source_ids.add(source_id)
            if target_key[0]:
                mapped_slot_ids.add(target_key[0])

        mechanism_relations: List[Dict[str, Any]] = []
        for dependency in dependencies:
            if not isinstance(dependency, dict):
                continue
            from_targets = target_by_source_id.get(str(dependency.get("from") or "")) or []
            to_targets = target_by_source_id.get(str(dependency.get("to") or "")) or []
            if not from_targets or not to_targets:
                continue
            relation = str(dependency.get("relation") or "")
            for from_binding in from_targets:
                for to_binding in to_targets:
                    mechanism_relations.append(_prompt_prune_empty({
                        "from_target_action_key": from_binding.get(
                            "target_action_key"
                        ),
                        "to_target_action_key": to_binding.get(
                            "target_action_key"
                        ),
                        "relation": relation,
                        "conditional": dependency.get("conditional"),
                        "binding_use": "evidence_relation_prior_only",
                    }))

        projection_rows.append({
            "projection_contract": "immutable_target_surface_exact_binding_v2",
            "evidence_id": evidence_id,
            "scope": "direct_target" if direct else "transferable",
            "positive_qor": positive,
            "source_speedup": source_speedup,
            "source_action_count": len(source_actions),
            "mapped_action_count": len(mapped_source_ids),
            "mapped_slot_ids": sorted(mapped_slot_ids),
            "unmapped_action_count": max(0, len(source_actions) - len(mapped_source_ids)),
            "bindings": evidence_bindings,
            "mechanism_relations": mechanism_relations,
        })

    return projected_graph, projection_rows


_TARGET_BUNDLE_ROLE_ALIASES = {
    "memory_support": "banking",
    "structure_alternative": "structure",
}


def _normalize_target_evidence_role(role: str) -> str:
    clean = str(role or "").strip()
    return _TARGET_BUNDLE_ROLE_ALIASES.get(clean, clean)


def _target_diagnostic_role_slots(group: Dict[str, Any]) -> Dict[str, List[str]]:
    role_slots = (
        (group.get("actionability") or {}).get("target_bundle_role_slot_ids")
        or {}
    )
    out: Dict[str, List[str]] = {}
    for role, slot_ids in role_slots.items():
        normalized = _normalize_target_evidence_role(str(role))
        if not normalized:
            continue
        out.setdefault(normalized, [])
        for slot_id in slot_ids or []:
            clean_slot = str(slot_id or "").strip()
            if clean_slot and clean_slot not in out[normalized]:
                out[normalized].append(clean_slot)
    return out


def _bundle_evidence_slot_ids(bundle: Dict[str, Any]) -> List[str]:
    slot_ids: List[str] = []

    def add(values: Any) -> None:
        for value in values or []:
            clean = str(value or "").strip()
            if clean and clean not in slot_ids:
                slot_ids.append(clean)

    for row in bundle.get("role_coverage") or []:
        if isinstance(row, dict):
            add(row.get("candidate_slot_ids"))
            add(row.get("evidence_supported_slot_ids"))
    add(bundle.get("target_diagnostic_slot_ids"))
    for row in bundle.get("target_diagnostic_companion_roles") or []:
        if isinstance(row, dict):
            add(row.get("slot_ids"))
    return slot_ids


def _rag_card_id(card: Dict[str, Any]) -> str:
    return str(card.get("evidence_id") or card.get("id") or "")


def _rag_card_positive_speedup(card: Dict[str, Any]) -> Tuple[bool, float]:
    try:
        speedup = float((card.get("source_qor") or {}).get("speedup") or 0.0)
    except (TypeError, ValueError):
        speedup = 0.0
    reliability = card.get("qor_reliability") or {}
    positive = bool(
        reliability.get("eligible_positive_prior")
        and str((card.get("source_qor") or {}).get("polarity") or "") == "positive"
        and speedup > 1.0
    )
    return positive, speedup


def _rag_card_scope(card: Dict[str, Any]) -> str:
    applicability = card.get("target_applicability") or {}
    direct = bool(
        applicability.get("direct_target_comparable")
        or str(card.get("evidence_role") or "")
        == "same_task_environment_matched_positive"
    )
    return "direct_target" if direct else "transferable"


def _rag_card_role_family_counts(card: Dict[str, Any]) -> Tuple[Counter[str], Dict[str, set[str]], List[str]]:
    prior = card.get("mechanism_closure_prior") or {}
    mechanism = card.get("mechanism") or {}
    role_counts: Counter[str] = Counter()
    role_families: Dict[str, set[str]] = {}
    intensity_tags: List[str] = []

    def add(role: str, family: str, count: int = 1) -> None:
        clean_role = str(role or "").strip()
        clean_family = str(family or "").strip().lower()
        if not clean_role or not clean_family:
            return
        role_counts[clean_role] += max(1, int(count or 1))
        role_families.setdefault(clean_role, set()).add(clean_family)

    for row in prior.get("role_chain") or []:
        if not isinstance(row, dict):
            continue
        role = str(row.get("role") or "").strip()
        families = [
            str(family).strip().lower()
            for family in row.get("families") or []
            if str(family).strip()
        ]
        for family in families:
            add(role, family)

    raw_role_counts = mechanism.get("role_counts") or {}
    role_family_map = mechanism.get("role_families") or {}
    for role, count in raw_role_counts.items():
        families = [
            str(family).strip().lower()
            for family in role_family_map.get(role) or []
            if str(family).strip()
        ]
        if not families:
            families = ["mechanism"]
        for family in families:
            add(str(role), family, int(count or 1))

    actions = (
        prior.get("action_sequence")
        or (card.get("canonical_action_closure") or {}).get("actions")
        or card.get("historical_mechanism_actions")
        or []
    )
    for index, action in enumerate(actions):
        if not isinstance(action, dict):
            continue
        if action.get("evidence_state") == "neutral_configuration":
            continue
        family = str(action.get("family") or "").strip().lower()
        role = str(action.get("role") or _RAG_ROLE_BY_FAMILY.get(family, "mechanism"))
        add(role, family)
        for tag in _rag_parameter_intensity_tags(family, action.get("parameters") or {}):
            if tag not in intensity_tags:
                intensity_tags.append(tag)

    if not role_counts:
        for family in mechanism.get("families") or []:
            clean_family = str(family).strip().lower()
            add(_RAG_ROLE_BY_FAMILY.get(clean_family, "mechanism"), clean_family)

    return role_counts, role_families, intensity_tags[:8]


def _rag_parameter_intensity_tags(family: str, parameters: Any) -> List[str]:
    """Summarize source-parameter intensity without exposing copyable values."""
    params = parameters if isinstance(parameters, dict) else {}
    tags: List[str] = []

    def number(name: str) -> Optional[float]:
        try:
            return float(params.get(name))
        except (TypeError, ValueError):
            return None

    fam = str(family or "").lower()
    if fam == "pipeline":
        ii = number("ii")
        if ii is None:
            tags.append("pipeline_enabled")
        elif ii <= 1:
            tags.append("aggressive_pipeline_ii")
        elif ii <= 4:
            tags.append("bounded_pipeline_ii")
        else:
            tags.append("relaxed_pipeline_ii")
    elif fam == "unroll":
        factor = number("factor")
        if factor is None:
            tags.append("factorless_or_full_unroll")
        elif factor >= 8:
            tags.append("high_bounded_unroll")
        elif factor >= 4:
            tags.append("medium_bounded_unroll")
        elif factor > 1:
            tags.append("low_bounded_unroll")
    elif fam in {"array_partition", "array_reshape"}:
        factor = number("factor")
        if factor is None:
            tags.append("memory_banking_enabled")
        elif factor >= 8:
            tags.append("high_memory_banking")
        elif factor >= 4:
            tags.append("medium_memory_banking")
        elif factor > 1:
            tags.append("low_memory_banking")
    elif fam in {"resource", "bind_storage"}:
        tags.append("storage_port_or_impl_binding")
    elif fam == "interface":
        tags.append("interface_channel_or_port_binding")
    return tags


def _target_parameter_envelope_summary(action: Dict[str, Any]) -> Dict[str, Any]:
    envelope = action.get("parameter_envelope") or {}
    family = str(
        action.get("canonical_family")
        or action.get("kind")
        or ""
    ).lower()
    if family == "pipeline":
        choices = [
            int(value)
            for value in envelope.get("pipeline_ii_choices") or []
            if isinstance(value, int) or str(value).isdigit()
        ]
        return _prompt_prune_empty({
            "pipeline_ii_choices": sorted(set(choices))[:6],
        })
    if family == "unroll":
        return _prompt_prune_empty({
            "max_unroll_factor": envelope.get("max_unroll_factor"),
            "primary_max_unroll_factor": envelope.get("primary_max_unroll_factor"),
            "full_unroll_allowed": envelope.get("full_unroll_allowed"),
        })
    if family in {"array_partition", "array_reshape"}:
        return _prompt_prune_empty({
            "array_partition_max_factor": envelope.get("array_partition_max_factor"),
            "complete_array_partition_allowed": envelope.get("complete_array_partition_allowed"),
            "array_dimension_choices": envelope.get("array_dimension_choices") or [],
            "preferred_array_dimensions": envelope.get("preferred_array_dimensions") or [],
            "array_partition_type_choices": envelope.get("array_partition_type_choices") or [],
        })
    return {}


def _surface_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def target_action_surface_payload(
    slot_candidates: Any,
    graph: Any,
) -> Dict[str, Any]:
    """Canonical source/report-derived action contract, excluding RAG evidence."""
    slots = []
    for slot in slot_candidates or []:
        if not isinstance(slot, dict) or not str(slot.get("slot_id") or ""):
            continue
        pragma_space = slot.get("pragma_space") or {}
        envelope = (
            slot.get("mechanism_relaxation_policy")
            or pragma_space.get("mechanism_relaxation_policy")
            or {}
        )
        slots.append(_prompt_prune_empty({
            "slot_id": str(slot.get("slot_id") or ""),
            "kind": str(slot.get("kind") or ""),
            "canonical_family": str(slot.get("canonical_family") or ""),
            "canonical_families": sorted(
                str(value)
                for value in slot.get("canonical_families") or []
                if str(value)
            ),
            "location": str(slot.get("location") or ""),
            "source_loop_identity": slot.get("source_loop_identity") or {},
            "source_structure_parser": str(
                slot.get("source_structure_parser") or ""
            ),
            "source_structure_parse_error_files": sorted(
                str(value)
                for value in slot.get("source_structure_parse_error_files") or []
                if str(value)
            ),
            "allowed_variable": (
                slot.get("allowed_variable")
                or pragma_space.get("allowed_variable")
            ),
            "allowed_families": sorted(
                str(value)
                for value in pragma_space.get("allowed_families") or []
                if str(value)
            ),
            "parameter_envelope": _compact_parameter_envelope(envelope),
            "compile_risk": _compact_prompt_compile_risk(
                slot.get("compile_risk") or {}
            ),
        }))

    groups = []
    for group in graph or []:
        if not isinstance(group, dict):
            continue
        actions = []
        for bucket, bucket_actions in (
            group.get("legal_action_closure") or {}
        ).items():
            for action in bucket_actions or []:
                if not isinstance(action, dict):
                    continue
                actions.append(_prompt_prune_empty({
                    "bucket": str(bucket),
                    "slot_id": str(action.get("slot_id") or ""),
                    "kind": str(action.get("kind") or ""),
                    "canonical_family": str(
                        action.get("canonical_family")
                        or action.get("kind")
                        or ""
                    ).lower(),
                    "allowed_variable": action.get("allowed_variable"),
                    "parameter_envelope": _compact_parameter_envelope(
                        action.get("parameter_envelope") or {}
                    ),
                    "compile_risk": _compact_prompt_compile_risk(
                        action.get("compile_risk") or {}
                    ),
                }))
        bundles = []
        for bundle in group.get("target_causal_bundles") or []:
            if not isinstance(bundle, dict):
                continue
            bundles.append(_prompt_prune_empty({
                "bundle_id": str(bundle.get("bundle_id") or ""),
                "role_slot_ids": {
                    str(role): sorted(
                        str(slot_id)
                        for slot_id in slot_ids or []
                        if str(slot_id)
                    )
                    for role, slot_ids in (
                        bundle.get("role_slot_ids") or {}
                    ).items()
                },
                "composition_relations": bundle.get("composition_relations") or [],
            }))
        actionability = group.get("actionability") or {}
        groups.append(_prompt_prune_empty({
            "bottleneck_id": str(group.get("bottleneck_id") or ""),
            "bottleneck": group.get("bottleneck") or {},
            "actions": sorted(
                actions,
                key=lambda row: (
                    str(row.get("bucket") or ""),
                    str(row.get("slot_id") or ""),
                    str(row.get("canonical_family") or ""),
                ),
            ),
            "target_causal_bundles": sorted(
                bundles,
                key=lambda row: str(row.get("bundle_id") or ""),
            ),
            "target_bundle_role_slot_ids": {
                str(role): sorted(
                    str(slot_id)
                    for slot_id in slot_ids or []
                    if str(slot_id)
                )
                for role, slot_ids in (
                    actionability.get("target_bundle_role_slot_ids") or {}
                ).items()
            },
            "source_transform_options": group.get("source_transform_options") or [],
        }))
    return {
        "schema_version": "target_action_surface_contract_v1",
        "slots": sorted(slots, key=lambda row: str(row.get("slot_id") or "")),
        "groups": sorted(
            groups,
            key=lambda row: str(row.get("bottleneck_id") or ""),
        ),
    }


def target_action_surface_contract(
    slot_candidates: Any,
    graph: Any,
) -> Dict[str, Any]:
    payload = target_action_surface_payload(slot_candidates, graph)
    return {
        "schema_version": payload["schema_version"],
        "sha256": _surface_hash(payload),
        "slot_domain_sha256": _surface_hash(payload["slots"]),
        "graph_composition_sha256": _surface_hash(payload["groups"]),
        "slot_count": len(payload["slots"]),
        "bottleneck_group_count": len(payload["groups"]),
        "invariant": "identical_across_all_rag_retrieval_and_evidence_arms",
    }


def _build_target_bound_evidence_bundles(
    cards: Any,
    graph: Any,
    projection_rows: Any,
    *,
    limit: int = 3,
) -> List[Dict[str, Any]]:
    """Render action-free positive QoR evidence bound to current legal slots."""
    cards_by_id: Dict[str, Dict[str, Any]] = {}
    for card in cards or []:
        if not isinstance(card, dict):
            continue
        evidence_id = _rag_card_id(card)
        if not evidence_id:
            continue
        positive, _ = _rag_card_positive_speedup(card)
        if positive:
            cards_by_id[evidence_id] = card
    if not cards_by_id:
        return []

    projection_by_id = {
        str(row.get("evidence_id") or ""): row
        for row in projection_rows or []
        if isinstance(row, dict) and str(row.get("evidence_id") or "")
    }
    actions_by_evidence: Dict[str, List[Dict[str, Any]]] = {}
    for projection in projection_rows or []:
        if not isinstance(projection, dict) or not projection.get("positive_qor"):
            continue
        evidence_id = str(projection.get("evidence_id") or "")
        if evidence_id not in cards_by_id:
            continue
        for binding in projection.get("bindings") or []:
            if not isinstance(binding, dict):
                continue
            if binding.get("source_evidence_state") == "neutral_configuration":
                continue
            slot_id = str(binding.get("target_slot_id") or "")
            family = str(binding.get("target_family") or "").lower()
            if not slot_id or not family:
                continue
            actions_by_evidence.setdefault(evidence_id, []).append({
                "action_key": binding.get("target_action_key"),
                "slot_id": slot_id,
                "bottleneck_id": str(
                    binding.get("target_bottleneck_id") or ""
                ),
                "role": str(
                    binding.get("source_role")
                    or binding.get("target_role")
                    or "mechanism"
                ),
                "family": family,
                "evidence_tier": binding.get("evidence_tier"),
                "exact_loop_match": binding.get("exact_loop_match"),
                "parameter_envelope": binding.get(
                    "target_parameter_envelope"
                ) or {},
                "compile_risk": binding.get("target_compile_risk") or {},
                "source_parameter_intensity": binding.get(
                    "source_parameter_intensity"
                ) or [],
            })

    scored_ids = sorted(
        cards_by_id,
        key=lambda evidence_id: (
            0 if _rag_card_scope(cards_by_id[evidence_id]) == "direct_target" else 1,
            -float((cards_by_id[evidence_id].get("source_qor") or {}).get("speedup") or 0.0),
            evidence_id,
        ),
    )
    out: List[Dict[str, Any]] = []
    for evidence_id in scored_ids:
        card = cards_by_id[evidence_id]
        positive, speedup = _rag_card_positive_speedup(card)
        if not positive:
            continue
        role_counts, role_families, intensity_tags = _rag_card_role_family_counts(card)
        target_actions = actions_by_evidence.get(evidence_id) or []
        target_group_ids = list(dict.fromkeys(
            str(action.get("bottleneck_id") or "")
            for action in target_actions
            if str(action.get("bottleneck_id") or "")
        ))
        diagnostic_roles_by_name: Dict[str, List[str]] = {}
        for group in graph or []:
            if not isinstance(group, dict):
                continue
            if str(group.get("bottleneck_id") or "") not in set(target_group_ids):
                continue
            for role, slot_ids in _target_diagnostic_role_slots(group).items():
                diagnostic_roles_by_name.setdefault(role, [])
                for slot_id in slot_ids:
                    if slot_id not in diagnostic_roles_by_name[role]:
                        diagnostic_roles_by_name[role].append(slot_id)
        role_rows: List[Dict[str, Any]] = []
        for role in sorted(role_counts):
            actions_for_role = [
                action
                for action in target_actions
                if action.get("role") == role
            ]
            parameter_strength_priors: List[Dict[str, Any]] = []
            seen_parameter_priors: set[Tuple[str, str, Tuple[str, ...]]] = set()
            for action in actions_for_role:
                slot_id = str(action.get("slot_id") or "")
                family = str(action.get("family") or "")
                intensity = tuple(
                    str(tag)
                    for tag in action.get("source_parameter_intensity") or []
                    if str(tag)
                )
                prior_key = (slot_id, family, intensity)
                if not slot_id or not family or not intensity or prior_key in seen_parameter_priors:
                    continue
                seen_parameter_priors.add(prior_key)
                parameter_strength_priors.append({
                    "slot_id": slot_id,
                    "family": family,
                    "source_parameter_intensity": list(intensity),
                    "use": "qualitative_evidence_prior_only_llm_selects_legal_parameter",
                })
            evidence_slot_ids = list(dict.fromkeys(
                str(action.get("slot_id") or "")
                for action in actions_for_role
                if str(action.get("slot_id") or "")
            ))
            slot_ids = list(dict.fromkeys(
                evidence_slot_ids + diagnostic_roles_by_name.get(role, [])
            ))
            families = sorted(
                set(role_families.get(role) or [])
                | {
                    str(action.get("family") or "")
                    for action in actions_for_role
                    if str(action.get("family") or "")
                }
            )
            role_rows.append(_prompt_prune_empty({
                "role": role,
                "source_role_count": role_counts.get(role),
                "families": families,
                "evidence_supported_slot_ids": evidence_slot_ids[:8],
                "candidate_slot_ids": slot_ids[:8],
                "bottleneck_ids": list(dict.fromkeys(
                    str(action.get("bottleneck_id") or "")
                    for action in actions_for_role
                    if str(action.get("bottleneck_id") or "")
                ))[:6],
                "evidence_parameter_strength_priors": parameter_strength_priors[:8],
                "slot_binding_use": "non_exclusive_boost",
                "support_status": "target_bound" if slot_ids else "no_current_target_slot_bound",
            }))
        bound_roles = {
            row["role"]
            for row in role_rows
            if row.get("candidate_slot_ids")
        }
        historical_roles = list(role_counts)
        unbound_historical_roles = sorted(set(historical_roles) - bound_roles)
        companion_roles: List[Dict[str, Any]] = []
        for role, slot_ids in sorted(diagnostic_roles_by_name.items()):
            if not slot_ids:
                continue
            companion_roles.append({
                "role": role,
                "slot_ids": slot_ids[:8],
                "use": "current_target_diagnostic_support_not_rag_requirement",
            })
        projection = projection_by_id.get(evidence_id) or {}
        out.append(_prompt_prune_empty({
            "evidence_id": evidence_id,
            "scope": _rag_card_scope(card),
            "positive_qor": True,
            "source_speedup": round(speedup, 6),
            "source_action_count": projection.get("source_action_count"),
            "mapped_action_count": projection.get("mapped_action_count"),
            "unmapped_action_count": projection.get("unmapped_action_count"),
            "selection_use": "mechanism_qor_prior_only_not_candidate_filter",
            "non_exclusive_with_target_diagnostics": True,
            "historical_roles": historical_roles,
            "bound_roles": sorted(bound_roles),
            "unbound_historical_roles": unbound_historical_roles,
            "role_coverage_status": (
                "unbound_evidence"
                if not historical_roles
                else (
                    "fully_target_bound"
                    if not unbound_historical_roles
                    else "partially_target_bound"
                )
            ),
            "role_coverage": role_rows,
            "target_diagnostic_slot_ids": _bundle_evidence_slot_ids({
                "role_coverage": role_rows,
                "target_diagnostic_companion_roles": companion_roles,
            })[:16],
            "target_diagnostic_companion_roles": companion_roles,
            "mechanism_families": sorted({
                family
                for families in role_families.values()
                for family in families
                if family
            }),
            "source_parameter_intensity": intensity_tags,
        }))
        if len(out) >= limit:
            break
    return out


def _target_bound_evidence_slot_ids(bundles: Any) -> set[str]:
    slot_ids: set[str] = set()
    for bundle in bundles or []:
        if not isinstance(bundle, dict):
            continue
        slot_ids.update(_bundle_evidence_slot_ids(bundle))
    return slot_ids


def _filter_target_bound_evidence_bundles(
    bundles: Any,
    visible_slot_ids: set[str],
    *,
    limit: int = 3,
) -> List[Dict[str, Any]]:
    filtered: List[Dict[str, Any]] = []
    for bundle in bundles or []:
        if not isinstance(bundle, dict):
            continue
        role_rows: List[Dict[str, Any]] = []
        for row in bundle.get("role_coverage") or []:
            if not isinstance(row, dict):
                continue
            slot_ids = [
                str(slot_id)
                for slot_id in row.get("candidate_slot_ids") or []
                if str(slot_id) in visible_slot_ids
            ]
            compact = dict(row)
            compact["evidence_supported_slot_ids"] = [
                str(slot_id)
                for slot_id in row.get("evidence_supported_slot_ids") or []
                if str(slot_id) in visible_slot_ids
            ]
            compact["candidate_slot_ids"] = slot_ids
            compact["evidence_parameter_strength_priors"] = [
                dict(prior)
                for prior in row.get("evidence_parameter_strength_priors") or []
                if isinstance(prior, dict)
                and str(prior.get("slot_id") or "") in visible_slot_ids
            ]
            compact["support_status"] = (
                "target_bound" if slot_ids else "no_visible_target_slot_bound"
            )
            role_rows.append(_prompt_prune_empty(compact))
        bound_roles = [
            str(row.get("role") or "")
            for row in role_rows
            if row.get("candidate_slot_ids")
        ]
        compact_bundle = dict(bundle)
        compact_bundle["role_coverage"] = role_rows
        compact_bundle["bound_roles"] = sorted(set(bound_roles))
        compact_bundle["unbound_historical_roles"] = sorted(
            set(str(role) for role in compact_bundle.get("historical_roles") or [])
            - set(bound_roles)
        )
        companion_rows: List[Dict[str, Any]] = []
        for row in compact_bundle.get("target_diagnostic_companion_roles") or []:
            if not isinstance(row, dict):
                continue
            slot_ids = [
                str(slot_id)
                for slot_id in row.get("slot_ids") or []
                if str(slot_id) in visible_slot_ids
            ]
            compact_row = dict(row)
            compact_row["slot_ids"] = slot_ids
            companion_rows.append(_prompt_prune_empty(compact_row))
        compact_bundle["target_diagnostic_companion_roles"] = companion_rows
        compact_bundle["target_diagnostic_slot_ids"] = [
            slot_id
            for slot_id in _bundle_evidence_slot_ids(compact_bundle)
            if slot_id in visible_slot_ids
        ][:16]
        historical_roles = compact_bundle.get("historical_roles") or []
        compact_bundle["role_coverage_status"] = (
            "unbound_evidence"
            if not historical_roles
            else (
                "fully_target_bound"
                if not compact_bundle["unbound_historical_roles"]
                else "partially_target_bound"
            )
        )
        filtered.append(_prompt_prune_empty(compact_bundle))
        if len(filtered) >= limit:
            break
    return filtered


def _filter_rag_evidence_projection(
    rows: Any,
    visible_slot_ids: set[str],
) -> List[Dict[str, Any]]:
    filtered: List[Dict[str, Any]] = []
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        bindings = [
            dict(binding)
            for binding in row.get("bindings") or []
            if isinstance(binding, dict)
            and str(binding.get("target_slot_id") or "") in visible_slot_ids
        ]
        slot_ids = list(dict.fromkeys(
            str(binding.get("target_slot_id") or "")
            for binding in bindings
            if str(binding.get("target_slot_id") or "")
        ))
        visible_action_keys = {
            str(binding.get("target_action_key") or "")
            for binding in bindings
            if str(binding.get("target_action_key") or "")
        }
        relations = [
            dict(relation)
            for relation in row.get("mechanism_relations") or []
            if isinstance(relation, dict)
            and str(relation.get("from_target_action_key") or "")
            in visible_action_keys
            and str(relation.get("to_target_action_key") or "")
            in visible_action_keys
        ]
        compact = dict(row)
        compact["bindings"] = bindings
        compact["mechanism_relations"] = relations
        compact["mapped_slot_ids"] = slot_ids
        compact["mapped_action_count"] = len(bindings)
        try:
            source_action_count = int(compact.get("source_action_count") or 0)
        except (TypeError, ValueError):
            source_action_count = 0
        compact["unmapped_action_count"] = (
            max(0, source_action_count - len(bindings))
            if source_action_count
            else compact.get("unmapped_action_count")
        )
        filtered.append(_prompt_prune_empty(compact))
    return filtered


def _sync_rag_evidence_projection_with_target_bundles(
    rows: Any,
    bundles: Any,
    visible_slot_ids: set[str],
) -> List[Dict[str, Any]]:
    bundle_by_id = {
        str(bundle.get("evidence_id") or ""): bundle
        for bundle in bundles or []
        if isinstance(bundle, dict) and str(bundle.get("evidence_id") or "")
    }
    synced: List[Dict[str, Any]] = []
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        compact = dict(row)
        evidence_id = str(compact.get("evidence_id") or "")
        bindings = [
            dict(binding)
            for binding in compact.get("bindings") or []
            if isinstance(binding, dict)
            and str(binding.get("target_slot_id") or "") in visible_slot_ids
        ]
        slot_ids = list(dict.fromkeys(
            str(binding.get("target_slot_id") or "")
            for binding in bindings
            if str(binding.get("target_slot_id") or "")
        ))
        bundle = bundle_by_id.get(evidence_id) or {}
        if bundle:
            bundle_slots = [
                str(slot_id)
                for role_row in bundle.get("role_coverage") or []
                if isinstance(role_row, dict)
                for slot_id in (
                    list(role_row.get("evidence_supported_slot_ids") or [])
                    + list(role_row.get("candidate_slot_ids") or [])
                )
                if str(slot_id) in visible_slot_ids
            ]
            slot_ids = list(dict.fromkeys(bundle_slots))
        compact["bindings"] = bindings
        visible_action_keys = {
            str(binding.get("target_action_key") or "")
            for binding in bindings
            if str(binding.get("target_action_key") or "")
        }
        compact["mechanism_relations"] = [
            dict(relation)
            for relation in compact.get("mechanism_relations") or []
            if isinstance(relation, dict)
            and str(relation.get("from_target_action_key") or "")
            in visible_action_keys
            and str(relation.get("to_target_action_key") or "")
            in visible_action_keys
        ]
        compact["mapped_action_count"] = len(bindings)
        compact["mapped_slot_ids"] = slot_ids
        try:
            source_action_count = int(compact.get("source_action_count") or 0)
        except (TypeError, ValueError):
            source_action_count = 0
        if source_action_count:
            compact["unmapped_action_count"] = max(
                0,
                source_action_count - int(compact.get("mapped_action_count") or 0),
            )
        synced.append(_prompt_prune_empty(compact))
    return synced


def _compact_portfolio_prompt_context(
    context_json: Dict[str, Any],
    target_chars: int = 50000,
    *,
    preserve_supported_actions: bool = False,
) -> Dict[str, Any]:
    """Compress high-performance portfolio context while preserving legality.

    The action graph is the primary surface, so graph-referenced slots and RAG
    mechanism/risk summaries are preserved before trimming redundant diagnostics.
    """
    ctx = dict(context_json or {})
    modes = ctx.get("ablation_modes") or {}
    prompt_mode = modes.get("prompt_ablation_mode")
    # The target action surface is independently frozen for controlled policy
    # comparisons. Prompt mode still selects the LLM decision policy.
    surface_mode = modes.get("action_surface_mode") or prompt_mode
    if surface_mode == _CUMULATIVE_QOR_R4_8_STRUCTURED_EVIDENCE_BINDING_MODE:
        # Organization is not an action-selection stage. Preserve every slot,
        # parameter envelope and graph action regardless of evidence length.
        ctx["slot_candidates"] = [
            {
                **_ultra_compact_prompt_slot_candidate(slot),
                **{key: slot[key] for key in (
                    "pragma_space", "mechanism_relaxation_policy", "syntax_examples",
                    "compile_risk_probe_examples", "file_rel", "source_line", "function_group",
                ) if key in slot},
            }
            for slot in ctx.get("slot_candidates") or []
        ]
        ctx["bottleneck_action_graph"] = [
            {
                **group,
                "legal_action_closure": {
                    bucket: [
                        {
                            **_compact_complete_prompt_action(action),
                            "parameter_envelope": action.get("parameter_envelope") or {},
                        }
                        for action in actions
                    ]
                    for bucket, actions in (group.get("legal_action_closure") or {}).items()
                },
            }
            for group in ctx.get("bottleneck_action_graph") or []
        ]
        # These cards duplicate the slot catalog and graph, which remain intact.
        ctx["current_target_causal_action_cards"] = []
        ctx["baseline_diagnostics"] = _minimal_prompt_baseline_diagnostics(
            ctx.get("baseline_diagnostics") or {}
        )
        return _prompt_prune_empty(ctx)
    residual_frontier_mode = (
        surface_mode
        in {
            _CUMULATIVE_QOR_R4_2_RESIDUAL_FRONTIER_MODE,
            _CUMULATIVE_QOR_R4_3_CALLEE_RISK_MODE,
            _CUMULATIVE_QOR_R4_5_EVIDENCE_BINDING_MODE,
            _CUMULATIVE_QOR_R4_6_SOURCE_BOUNDED_SURFACE_MODE,
            _CUMULATIVE_QOR_R4_7_CAUSAL_BUNDLE_BINDING_MODE,
            _CUMULATIVE_QOR_R4_8_STRUCTURED_EVIDENCE_BINDING_MODE,
        }
    )
    source_bounded_surface_mode = (
        surface_mode
        in {
            _CUMULATIVE_QOR_R4_6_SOURCE_BOUNDED_SURFACE_MODE,
            _CUMULATIVE_QOR_R4_7_CAUSAL_BUNDLE_BINDING_MODE,
            _CUMULATIVE_QOR_R4_8_STRUCTURED_EVIDENCE_BINDING_MODE,
        }
    )
    causal_bundle_mode = (
        surface_mode
        in {
            _CUMULATIVE_QOR_R4_7_CAUSAL_BUNDLE_BINDING_MODE,
            _CUMULATIVE_QOR_R4_8_STRUCTURED_EVIDENCE_BINDING_MODE,
        }
    )
    compact_bandwidth_actions = (
        3 if causal_bundle_mode else 4 if source_bounded_surface_mode else 3
    )
    if residual_frontier_mode:
        for group in ctx.get("bottleneck_action_graph") or []:
            for actions in (group.get("legal_action_closure") or {}).values():
                for action in actions or []:
                    risk = action.get("compile_risk") or {}
                    if risk.get("callee_expansion_risk_propagated") is False:
                        risk.pop("callee_expansion_risk_propagated", None)
    direct_qor_slot_ids = {
        str(slot.get("slot_id") or "")
        for slot in (ctx.get("slot_candidates") or [])
        if isinstance(slot, dict) and slot.get("same_target_direct_qor_actions")
    }
    target_bound_slot_ids = _target_bound_evidence_slot_ids(
        ctx.get("target_bound_evidence_bundles") or []
    )
    compact_graph = _compact_prompt_action_graph(
        ctx.get("bottleneck_action_graph") or [],
        max_groups=10,
        max_actions_per_bucket=5,
        preserve_supported_actions=preserve_supported_actions,
    )
    ctx["bottleneck_action_graph"] = compact_graph
    graph_slot_ids = _graph_referenced_slot_ids(ctx.get("bottleneck_action_graph") or [])
    ctx["rag_evidence_projection"] = _filter_rag_evidence_projection(
        ctx.get("rag_evidence_projection") or [],
        graph_slot_ids,
    )
    protected_slot_ids = (
        graph_slot_ids
        | (direct_qor_slot_ids & graph_slot_ids)
        | (target_bound_slot_ids & graph_slot_ids)
    )
    ctx["baseline_diagnostics"] = _minimal_prompt_baseline_diagnostics(
        ctx.get("baseline_diagnostics") or {}
    )
    slots = [
        _compact_prompt_slot_candidate(slot)
        for slot in (ctx.get("slot_candidates") or [])
        if isinstance(slot, dict)
    ]
    if protected_slot_ids:
        graph_slots = [slot for slot in slots if str(slot.get("slot_id") or "") in protected_slot_ids]
        extras = [slot for slot in slots if str(slot.get("slot_id") or "") not in protected_slot_ids]
        slots = graph_slots + extras[: max(0, 24 - len(graph_slots))]
    else:
        slots = slots[:24]
    ctx["slot_candidates"] = slots
    ctx["current_target_causal_action_cards"] = []
    ctx["top_latency_impact_candidates"] = _preserve_target_bundle_top_candidates(
        ctx.get("top_latency_impact_candidates") or [],
        ctx.get("bottleneck_action_graph") or [],
        non_bundle_limit=6,
    )
    ctx["retrieved_directive_targets"] = (ctx.get("retrieved_directive_targets") or [])[:8]
    ctx["rag_mechanism_priors"] = (ctx.get("rag_mechanism_priors") or [])[:6]
    ctx["evidence_cards"] = _compact_prompt_evidence_cards(ctx.get("evidence_cards") or [], limit=3)
    ctx["target_bound_evidence_bundles"] = _filter_target_bound_evidence_bundles(
        ctx.get("target_bound_evidence_bundles") or [],
        _graph_referenced_slot_ids(ctx.get("bottleneck_action_graph") or []),
        limit=3,
    )
    ctx["rag_evidence_projection"] = (
        _sync_rag_evidence_projection_with_target_bundles(
            ctx.get("rag_evidence_projection") or [],
            ctx.get("target_bound_evidence_bundles") or [],
            graph_slot_ids,
        )
    )
    ctx["mechanism_bundles"] = (ctx.get("mechanism_bundles") or [])[:4]
    ctx["negative_selection_hints"] = (ctx.get("negative_selection_hints") or [])[:8]
    audit = dict(ctx.get("action_space_audit") or {})
    filtered_reasons: Dict[str, int] = {}
    for item in audit.get("filtered_examples") or []:
        if not isinstance(item, dict):
            continue
        reason = str(item.get("reason") or "unspecified")
        filtered_reasons[reason] = filtered_reasons.get(reason, 0) + 1
    compile_risk = audit.get("compile_risk_policy") or {}
    ctx["action_space_audit"] = _prompt_prune_empty({
        "valid": audit.get("valid"),
        "source_bounded_selected_slot_ids": audit.get(
            "source_bounded_selected_slot_ids"
        )
        or [],
        "same_target_direct_qor_legal_actions": audit.get(
            "same_target_direct_qor_legal_actions"
        )
        or {},
        "filtered_example_count": sum(filtered_reasons.values()),
        "filtered_reason_counts": filtered_reasons,
        "compile_risk_thresholds": {
            key: compile_risk.get(key)
            for key in (
                "pipeline_ii1_low_tripcount_max",
                "pipeline_ii1_high_tripcount_min_exclusive",
                "unroll_high_factor_threshold",
            )
            if compile_risk.get(key) not in (None, "", [], {})
        },
        "compile_risk_selection_gate": compile_risk.get("selection_gate"),
    })
    ctx = _prompt_prune_empty(ctx)

    if not causal_bundle_mode and _prompt_json_char_len(ctx) <= target_chars:
        return ctx

    ctx["mechanism_bundles"] = []
    ctx["critical_sweep_seed"] = {}
    ctx["retrieved_directive_targets"] = []
    ctx["evidence_cards"] = _compact_prompt_evidence_cards(ctx.get("evidence_cards") or [], limit=2)
    ctx["negative_selection_hints"] = []
    ctx["bottleneck_action_graph"] = _compact_prompt_action_graph(
        ctx.get("bottleneck_action_graph") or [],
        max_groups=8,
        max_actions_per_bucket=3,
        max_bandwidth_actions=compact_bandwidth_actions,
        expanded_bandwidth_groups=2,
        preserve_supported_actions=preserve_supported_actions,
    )
    graph_slot_ids = _graph_referenced_slot_ids(ctx.get("bottleneck_action_graph") or [])
    ctx["rag_evidence_projection"] = _filter_rag_evidence_projection(
        ctx.get("rag_evidence_projection") or [],
        graph_slot_ids,
    )
    protected_slot_ids = graph_slot_ids | (
        _target_bound_evidence_slot_ids(ctx.get("target_bound_evidence_bundles") or [])
        & graph_slot_ids
    )
    if protected_slot_ids:
        ctx["slot_candidates"] = [
            slot for slot in ctx.get("slot_candidates") or []
            if str(slot.get("slot_id") or "") in protected_slot_ids
        ]
    ctx["target_bound_evidence_bundles"] = _filter_target_bound_evidence_bundles(
        ctx.get("target_bound_evidence_bundles") or [],
        graph_slot_ids,
        limit=2,
    )
    ctx["rag_evidence_projection"] = (
        _sync_rag_evidence_projection_with_target_bundles(
            ctx.get("rag_evidence_projection") or [],
            ctx.get("target_bound_evidence_bundles") or [],
            graph_slot_ids,
        )
    )
    ctx = _prompt_prune_empty(ctx)
    if not causal_bundle_mode and _prompt_json_char_len(ctx) <= target_chars:
        return ctx

    ctx["rag_mechanism_priors"] = (ctx.get("rag_mechanism_priors") or [])[:3]
    ctx["top_latency_impact_candidates"] = _preserve_target_bundle_top_candidates(
        ctx.get("top_latency_impact_candidates") or [],
        ctx.get("bottleneck_action_graph") or [],
        non_bundle_limit=3,
    )
    ctx["bottleneck_action_graph"] = _compact_prompt_action_graph(
        ctx.get("bottleneck_action_graph") or [],
        max_groups=8,
        max_actions_per_bucket=2,
        max_bandwidth_actions=compact_bandwidth_actions,
        expanded_bandwidth_groups=2,
        preserve_supported_actions=preserve_supported_actions,
    )
    graph_slot_ids = _graph_referenced_slot_ids(ctx.get("bottleneck_action_graph") or [])
    ctx["rag_evidence_projection"] = _filter_rag_evidence_projection(
        ctx.get("rag_evidence_projection") or [],
        graph_slot_ids,
    )
    protected_slot_ids = graph_slot_ids | (
        _target_bound_evidence_slot_ids(ctx.get("target_bound_evidence_bundles") or [])
        & graph_slot_ids
    )
    if protected_slot_ids:
        ctx["slot_candidates"] = [
            slot for slot in ctx.get("slot_candidates") or []
            if str(slot.get("slot_id") or "") in protected_slot_ids
        ]
    ctx["target_bound_evidence_bundles"] = _filter_target_bound_evidence_bundles(
        ctx.get("target_bound_evidence_bundles") or [],
        graph_slot_ids,
        limit=2,
    )
    ctx["rag_evidence_projection"] = (
        _sync_rag_evidence_projection_with_target_bundles(
            ctx.get("rag_evidence_projection") or [],
            ctx.get("target_bound_evidence_bundles") or [],
            graph_slot_ids,
        )
    )
    ctx = _prompt_prune_empty(ctx)
    if not causal_bundle_mode and _prompt_json_char_len(ctx) <= target_chars:
        return ctx

    ctx["mechanism_frontier"] = []
    ctx["diagnostic_unknown_memory_slot_ids"] = []
    ctx["diagnostic_low_impact_slot_ids"] = []
    ctx["critical_loop_candidate_slot_ids"] = []
    ctx["memory_support_candidate_slot_ids"] = []
    ctx["retrieved_directive_targets"] = []
    ctx["evidence_cards"] = _compact_prompt_evidence_cards(
        ctx.get("evidence_cards") or [],
        limit=1,
    )
    ctx["rag_mechanism_priors"] = (ctx.get("rag_mechanism_priors") or [])[:1]
    ctx["bottleneck_action_graph"] = _ultra_compact_prompt_action_graph(
        ctx.get("bottleneck_action_graph") or [],
        max_groups=5 if causal_bundle_mode else 6,
        max_actions_per_bucket=2 if residual_frontier_mode else 1,
        max_bandwidth_actions=compact_bandwidth_actions,
        expanded_bandwidth_groups=2,
    )
    graph_slot_ids = _graph_referenced_slot_ids(ctx.get("bottleneck_action_graph") or [])
    ctx["rag_evidence_projection"] = _filter_rag_evidence_projection(
        ctx.get("rag_evidence_projection") or [],
        graph_slot_ids,
    )
    protected_slot_ids = graph_slot_ids | (
        _target_bound_evidence_slot_ids(ctx.get("target_bound_evidence_bundles") or [])
        & graph_slot_ids
    )
    ctx["slot_candidates"] = [
        _ultra_compact_prompt_slot_candidate(slot)
        for slot in (ctx.get("slot_candidates") or [])
        if not protected_slot_ids or str(slot.get("slot_id") or "") in protected_slot_ids
    ]
    ctx["target_bound_evidence_bundles"] = _filter_target_bound_evidence_bundles(
        ctx.get("target_bound_evidence_bundles") or [],
        graph_slot_ids,
        limit=1,
    )
    ctx["rag_evidence_projection"] = (
        _sync_rag_evidence_projection_with_target_bundles(
            ctx.get("rag_evidence_projection") or [],
            ctx.get("target_bound_evidence_bundles") or [],
            graph_slot_ids,
        )
    )
    ctx = _prompt_prune_empty(ctx)
    # R4.8 keeps shared target context independent of retrieved evidence length.
    if (
        surface_mode == _CUMULATIVE_QOR_R4_8_STRUCTURED_EVIDENCE_BINDING_MODE
        or _prompt_json_char_len(ctx) <= target_chars
    ):
        return ctx

    ctx["baseline_diagnostics"] = _compact_prompt_baseline_diagnostics(ctx.get("baseline_diagnostics") or {})
    ctx["frontier_portfolio_policy"] = {
        key: (ctx.get("frontier_portfolio_policy") or {}).get(key)
        for key in ("named_ablation", "primary_metric", "max_variants", "max_pragmas_per_variant")
        if (ctx.get("frontier_portfolio_policy") or {}).get(key) not in (None, "", [], {})
    }
    ctx["top_latency_impact_candidates"] = _preserve_target_bundle_top_candidates(
        ctx.get("top_latency_impact_candidates") or [],
        ctx.get("bottleneck_action_graph") or [],
        non_bundle_limit=1,
    )
    return _prompt_prune_empty(ctx)


def _slot_tripcount_class(row: Dict[str, Any]) -> str:
    trip = _static_loop_tripcount(row)
    expr = str((row.get("loop_features") or {}).get("tripcount_expr") or "").strip()
    if trip is None:
        return "symbolic_or_unknown" if expr else "unknown"
    if trip <= 16:
        return "small_static"
    if trip <= 64:
        return "medium_static"
    return "large_static"


def _slot_forbidden_families(row: Dict[str, Any]) -> List[str]:
    """Return only hard structural exclusions; risk is handled by policy/ranking."""
    tags = set(_slot_risk_tags(row))
    forbidden = set()
    if "function_entry" in tags:
        forbidden.update({"pipeline", "unroll"})
    return sorted(forbidden)


def _slot_selection_policy(row: Dict[str, Any]) -> str:
    forbidden = set(_slot_forbidden_families(row))
    fams = {_family_from_text(x) for x in (row.get("candidates") or row.get("candidate_pragmas") or [])}
    fams = {x for x in fams if x}
    if fams and fams <= forbidden:
        return "avoid"
    if forbidden:
        return "restricted"
    return "normal"


def _slot_selection_score(row: Dict[str, Any]) -> float:
    q = _slot_qor_score(row)
    h = _norm01(row.get("evidence_match_score"), 5.0)
    s = _slot_static_score(row)
    b = _slot_bottleneck_score(row)
    diagnostic_support = _norm01(
        (row.get("diagnostic_evidence") or {}).get("support_score"),
        1.5,
    )
    criticality_records = (
        ((row.get("diagnostic_evidence") or {}).get("criticality_gate") or {}).get("records")
        or []
    )
    impact_ratio = _criticality_records_impact_ratio(criticality_records) or 0.0
    impact_bonus = 5.0 * min(1.0, max(0.0, impact_ratio) ** 0.5)
    risk_penalty = 0.0
    tags = set(_slot_risk_tags(row))
    if "outer_or_top_loop" in tags:
        risk_penalty += 2.5
    if tags & {"symbolic_tripcount", "large_tripcount"}:
        risk_penalty += 1.0
    if "memory_bound_loop" in tags:
        risk_penalty += 1.5
    if "symbolic_or_large_compute_pipeline" in tags:
        risk_penalty += 2.0
    return round(max(0.0, 4.0 * q + 3.0 * h + 2.0 * s + 1.25 * b + 4.0 * diagnostic_support + impact_bonus - risk_penalty), 4)


def _criticality_record_impact_ratio(record: Dict[str, Any]) -> Optional[float]:
    for key in (
        "impact_upper_bound_ratio",
        "impact_lower_bound_ratio",
        "impact_ratio",
        "top_latency_impact_ratio",
    ):
        try:
            value = float(record.get(key))
        except (TypeError, ValueError):
            continue
        return max(0.0, value)
    return None


def _criticality_records_impact_ratio(records: List[Dict[str, Any]]) -> Optional[float]:
    ratios: List[float] = []
    for record in records or []:
        if not isinstance(record, dict):
            continue
        ratio = _criticality_record_impact_ratio(record)
        if ratio is not None:
            ratios.append(ratio)
    return max(ratios) if ratios else None


def _slot_impact_upper_bound(row: Dict[str, Any]) -> Optional[float]:
    records = list(
        ((row.get("diagnostic_evidence") or {}).get("criticality_gate") or {}).get("records")
        or []
    )
    baseline_criticality = (
        ((row.get("baseline_effective_state") or {}).get("pipeline") or {}).get("top_latency_criticality")
        or {}
    )
    if isinstance(baseline_criticality, dict) and baseline_criticality:
        records.append(baseline_criticality)
    return _criticality_records_impact_ratio(records)


def _current_target_mechanism_needs(row: Dict[str, Any]) -> Dict[str, bool]:
    diagnostic = row.get("diagnostic_evidence") or {}
    limiting = {str(x) for x in diagnostic.get("limiting_factors") or [] if str(x)}
    return {
        "schedule": bool(
            diagnostic.get("loop_schedule_supported")
            or diagnostic.get("memory_access_path_supported")
            or "schedule_ii_gap" in limiting
        ),
        "bandwidth": bool(
            diagnostic.get("memory_port_supported")
            or "memory_port" in limiting
        ),
        "parallelism": bool(
            diagnostic.get("loop_parallelism_supported")
            or "iteration_parallelism_headroom" in limiting
        ),
    }


def _current_target_mechanism_steps(row: Dict[str, Any], families: set[str]) -> List[Dict[str, Any]]:
    needs = _current_target_mechanism_needs(row)
    steps: List[Dict[str, Any]] = []
    if needs["schedule"]:
        if "pipeline" in families:
            steps.append({
                "step": "schedule",
                "required": True,
                "preferred_families": ["pipeline"],
                "report_effect": "reduce achieved II or schedule latency on the matched loop/access path",
            })
        elif "loop_flatten" in families:
            steps.append({
                "step": "schedule",
                "required": True,
                "preferred_families": ["loop_flatten"],
                "report_effect": "change the scheduled loop hierarchy before relying on parallelism",
            })
        elif "unroll" in families:
            steps.append({
                "step": "parallelism",
                "required": False,
                "preferred_families": ["unroll"],
                "not_a_substitute_for": ["pipeline"],
                "report_effect": "reduce loop iteration count only after the schedule bottleneck is addressed elsewhere",
            })
    if needs["bandwidth"] and families & {"array_partition", "array_reshape", "bind_storage"}:
        preferred = [fam for fam in ("array_partition", "array_reshape", "bind_storage") if fam in families]
        steps.append({
            "step": "bandwidth",
            "required": bool(needs["schedule"]),
            "preferred_families": preferred,
            "report_effect": "increase concurrent memory accesses for the selected schedule action",
        })
    if needs["parallelism"] and "unroll" in families and not any(step.get("step") == "parallelism" for step in steps):
        steps.append({
            "step": "parallelism",
            "required": not needs["schedule"],
            "preferred_families": ["unroll"],
            "report_effect": "reduce total loop iterations when dependencies and bandwidth allow it",
        })
    if not steps:
        loop_fams = [fam for fam in ("pipeline", "unroll", "loop_flatten") if fam in families]
        array_fams = [fam for fam in ("array_partition", "array_reshape", "bind_storage") if fam in families]
        if loop_fams:
            steps.append({
                "step": "schedule",
                "required": False,
                "preferred_families": loop_fams[:1],
                "report_effect": "test a structural loop-scheduling hypothesis",
            })
        elif array_fams:
            steps.append({
                "step": "bandwidth",
                "required": False,
                "preferred_families": array_fams[:1],
                "report_effect": "test a structural memory-bandwidth hypothesis",
            })
    return steps


def _current_target_primary_families(row: Dict[str, Any], families: set[str]) -> List[str]:
    steps = _current_target_mechanism_steps(row, families)
    out: List[str] = []
    for step in steps:
        if not step.get("required"):
            continue
        for fam in step.get("preferred_families") or []:
            if fam in families and fam not in out:
                out.append(fam)
    if out:
        return out
    for step in steps[:1]:
        for fam in step.get("preferred_families") or []:
            if fam in families and fam not in out:
                out.append(fam)
    return out or sorted(families)


def _current_target_optional_families(row: Dict[str, Any], families: set[str]) -> List[str]:
    out: List[str] = []
    for step in _current_target_mechanism_steps(row, families):
        if step.get("required"):
            continue
        for fam in step.get("preferred_families") or []:
            if fam in families and fam not in out:
                out.append(fam)
    return out


def _current_target_recommendation(row: Dict[str, Any], families: set[str]) -> str:
    diagnostic = row.get("diagnostic_evidence") or {}
    gate = diagnostic.get("criticality_gate") or {}
    status = str(gate.get("status") or "UNKNOWN").upper()
    selection_policy = str(row.get("selection_policy") or _slot_selection_policy(row))
    if selection_policy == "avoid" or gate.get("hard_reject") or not families:
        return "avoid"
    needs = _current_target_mechanism_needs(row)
    has_schedule_action = bool(families & {"pipeline", "loop_flatten"})
    has_bandwidth_action = bool(families & {"array_partition", "array_reshape", "bind_storage"})
    has_parallelism_action = "unroll" in families
    if status.startswith("MATERIAL") and (
        float(diagnostic.get("support_score") or 0.0) > 0.0
        or row.get("kg_positive_qor")
        or row.get("protected_reason") == "target_diagnostic_supported"
    ):
        if needs["schedule"] and not has_schedule_action and has_parallelism_action:
            return "optional_support"
        if needs["bandwidth"] and not (has_schedule_action or has_bandwidth_action) and has_parallelism_action:
            return "optional_support"
        return "core"
    if row.get("kg_positive_qor") or row.get("protected_reason"):
        return "optional_support"
    if status == "UNKNOWN" and _unknown_high_impact_candidate(row, families):
        return "explore_once"
    return "weak_or_prior_only"


def _current_target_causal_role(row: Dict[str, Any], families: set[str]) -> str:
    diagnostic = row.get("diagnostic_evidence") or {}
    needs = _current_target_mechanism_needs(row)
    if diagnostic.get("memory_port_supported") and families & {"array_partition", "array_reshape", "bind_storage"}:
        return "memory_bandwidth_support"
    if (diagnostic.get("memory_access_path_supported") or needs["schedule"]) and families & {"pipeline", "loop_flatten"}:
        return "schedule_reported_memory_access"
    if needs["schedule"] and "unroll" in families:
        return "optional_parallelism_not_schedule"
    if diagnostic.get("loop_schedule_supported") and "pipeline" in families:
        return "loop_schedule"
    if diagnostic.get("loop_parallelism_supported") and "unroll" in families:
        return "loop_parallelism"
    if row.get("kg_positive_qor"):
        return "target_applicable_qor_prior"
    if row.get("kg_source_positive_qor"):
        return "cross_kernel_mechanism_prior"
    if _slot_side_path_level(row) == "side_path":
        return "side_path"
    return "structural_candidate"


def _unknown_high_impact_candidate(row: Dict[str, Any], families: Optional[set[str]] = None) -> bool:
    diagnostic = row.get("diagnostic_evidence") or {}
    gate = diagnostic.get("criticality_gate") or {}
    if str(gate.get("status") or "UNKNOWN").upper() != "UNKNOWN":
        return False
    if gate.get("hard_reject"):
        return False
    if str(row.get("selection_policy") or _slot_selection_policy(row)) == "avoid":
        return False
    fams = families if families is not None else _row_candidate_families(row)
    if not fams:
        return False
    if not (fams & {"pipeline", "unroll", "loop_flatten", "array_partition", "array_reshape"}):
        return False
    impact = _slot_impact_upper_bound(row)
    if impact is not None and impact >= 0.05:
        return True
    if float(diagnostic.get("support_score") or 0.0) >= 0.5:
        return True
    if float(row.get("bottleneck_score") or 0.0) >= 2.0 and _slot_side_path_level(row) != "side_path":
        return True
    if row.get("protected_reason") in {"update_or_accumulate_pipeline", "memory_compute_unroll"}:
        return True
    return False


def _current_target_causal_action_card(
    row: Dict[str, Any],
    *,
    candidate_examples: Optional[List[str]] = None,
    relaxation_policy: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    examples = [str(x) for x in (candidate_examples or _prompt_candidate_pragmas(row, _row_raw_pragmas(row))) if str(x)]
    families = {_family_from_text(x) for x in examples if _family_from_text(x)}
    diagnostic = row.get("diagnostic_evidence") or {}
    gate = diagnostic.get("criticality_gate") or {}
    causal_families = set(diagnostic.get("causal_families_supported") or [])
    mechanism_steps = _current_target_mechanism_steps(row, families)
    primary_families = _current_target_primary_families(row, families)
    optional_families = _current_target_optional_families(row, families)
    diagnostic_families = sorted(families & causal_families)
    impact = _slot_impact_upper_bound(row)
    card = {
        "slot_id": row.get("slot_id"),
        "recommended_use": _current_target_recommendation(row, families),
        "causal_role": _current_target_causal_role(row, families),
        "current_target_status": str(gate.get("status") or "UNKNOWN"),
        "impact_upper_bound_ratio": impact,
        "direct_action_families": primary_families,
        "optional_action_families": optional_families,
        "diagnostic_family_matches": diagnostic_families,
        "mechanism_steps": mechanism_steps,
        "mechanism_order": ["schedule", "bandwidth", "parallelism"],
        "support_score": diagnostic.get("support_score"),
        "memory_evidence_status": diagnostic.get("memory_evidence_status"),
        "function_group": _slot_function_name(row),
        "slot_group_key": _slot_group_key(row),
        "loop_uid": row.get("loop_uid"),
        "source_line": _slot_loop_header_line(row),
        "access_arrays": sorted(_loop_access_arrays(row))[:6],
        "allowed_variable": _slot_allowed_variable(row),
        "parameter_envelope": relaxation_policy or {},
        "kg_target_applicability": {
            key: (row.get("kg_target_applicability") or {}).get(key)
            for key in ("status", "eligible_positive_qor", "target_supported")
            if (row.get("kg_target_applicability") or {}).get(key) not in (None, "", [], {})
        },
    }
    return {
        key: value
        for key, value in card.items()
        if value not in (None, "", [], {})
    }


def _compact_relaxation_policy(relaxation: Dict[str, Any]) -> Dict[str, Any]:
    return {
        key: relaxation.get(key)
        for key in (
            "tripcount_class",
            "max_unroll_factor",
            "full_unroll_allowed",
            "pipeline_ii_choices",
            "pipeline_ii1_probe_only",
            "array_partition_max_factor",
            "complete_array_partition_allowed",
        )
        if relaxation.get(key) not in (None, "", [], {})
    }


def _pragma_parameter_hint(line: str) -> Dict[str, Any]:
    text = str(line or "")
    low = text.lower()
    hint: Dict[str, Any] = {}
    fam = _family_from_text(text)
    if fam:
        hint["family"] = fam
    m = re.search(r"(?:^|[\s-])ii\s*=?\s*(\d+)", low)
    if m:
        hint["ii"] = int(m.group(1))
    m = re.search(r"(?:^|[\s-])factor\s*=?\s*(\d+)", low)
    if m:
        hint["factor"] = int(m.group(1))
    m = re.search(r"(?:^|[\s-])dim\s*=?\s*(\d+)", low)
    if m:
        hint["dim"] = int(m.group(1))
    m = re.search(r"(?:variable\s*=\s*|(?:^|\s))([A-Za-z_][A-Za-z0-9_]*)\s*$", text)
    if m and "array" in str(hint.get("family") or ""):
        hint["variable"] = m.group(1)
    for kind in ("cyclic", "block", "complete"):
        if re.search(rf"(?:^|[\s-]){kind}(?:\s|$)", low):
            hint["kind"] = kind
            break
    return {
        key: value
        for key, value in hint.items()
        if value not in (None, "", [], {})
    }


def _compact_rag_mechanism_priors(
    evidence_cards: List[Dict[str, Any]],
    *,
    limit: int = 8,
) -> List[Dict[str, Any]]:
    priors: List[Dict[str, Any]] = []
    for card in evidence_cards or []:
        if not isinstance(card, dict):
            continue
        qev = _kg_card_qor_evidence(card)
        qsum = card.get("qor_summary") or {}
        source_qor = card.get("source_qor") or {}
        applicability = card.get("target_applicability") or {}
        mechanism = card.get("mechanism") or {}
        directives = [
            str(x)
            for x in (
                mechanism.get("key_directives")
                or card.get("candidate_pragmas")
                or []
            )
            if str(x)
        ][:4]
        families = [
            str(x)
            for x in (
                mechanism.get("families")
                or [_family_from_text(item) for item in directives]
                or []
            )
            if x
        ]
        parameter_hints = [
            hint for hint in (_pragma_parameter_hint(item) for item in directives)
            if hint
        ][:4]
        prior = {
            "id": card.get("evidence_id") or card.get("id"),
            "source_kernel": card.get("kernel_id") or card.get("task") or card.get("source_kernel"),
            "evidence_role": card.get("evidence_role"),
            "families": list(dict.fromkeys(families))[:5],
            "key_directives": directives,
            "parameter_hints": parameter_hints,
            "qor_polarity": qev.get("polarity") or source_qor.get("polarity"),
            "comparable_within_source": (
                qev.get("comparable")
                if qev.get("comparable") is not None
                else source_qor.get("comparable_within_source")
            ),
            "source_speedup": (
                card.get("speedup")
                or card.get("speedup_vs_baseline")
                or qsum.get("best_speedup")
                or qev.get("speedup")
            ),
            "target_applicability_status": applicability.get("status"),
            "target_supported": applicability.get("target_supported"),
            "use_policy": "mechanism_parameter_risk_prior_only_not_slot_selection",
        }
        compact = {
            key: value
            for key, value in prior.items()
            if value not in (None, "", [], {})
        }
        if compact.get("families") or compact.get("key_directives") or compact.get("qor_polarity"):
            priors.append(compact)
        if len(priors) >= limit:
            break
    return priors


_KG_ALIGNED_MAX_ROWS = 24


def _finalize_kg_aligned_configuration(context_json: Dict[str, Any]) -> None:
    """Check aligned historical directives against the final slot list and envelopes.

    Rows keep their historical parameters.  A row whose slot is not exposed is
    marked as such; for exposed slots the row states whether the historical
    parameter is inside the slot's envelope and, if not, the closest legal value.
    """
    slots = {
        str(slot.get("slot_id") or ""): slot
        for slot in context_json.get("slot_candidates") or []
        if isinstance(slot, dict)
    }
    for document in context_json.get("historical_dse_documents") or []:
        table = document.get("kg_aligned_configuration") or {}
        kept: List[Dict[str, Any]] = []
        without_slot = 0
        for row in table.get("directives_on_target_slots") or []:
            slot_id = row.get("target_slot_id")
            slot = slots.get(str(slot_id)) if slot_id else None
            if slot is None:
                # The historical text is in the document already; only count it here.
                without_slot += 1
                continue
            kept.append(row)
            policy = slot.get("mechanism_relaxation_policy") or {}
            params = row.get("parameters") or {}
            legal: Optional[bool] = None
            nearest: Optional[int] = None
            kind = str(slot.get("kind") or "")
            if kind == "unroll" and params.get("factor"):
                cap = int(policy.get("max_unroll_factor") or 0)
                if cap:
                    legal = int(params["factor"]) <= cap
                    nearest = None if legal else cap
            elif kind == "pipeline" and not params.get("off"):
                choices = sorted(int(x) for x in policy.get("pipeline_ii_choices") or [])
                ii = int(params.get("ii") or 1)
                if choices:
                    legal = ii in choices
                    nearest = None if legal else next((c for c in choices if c >= ii), choices[-1])
            elif kind in {"array_partition", "array_reshape"} and params.get("factor"):
                cap = int(policy.get("array_partition_max_factor") or 0)
                if cap:
                    legal = int(params["factor"]) <= cap
                    nearest = None if legal else cap
            if legal is not None:
                row["within_target_envelope"] = legal
            if nearest is not None:
                row["closest_legal_value"] = nearest
            row.pop("parameters", None)  # same values as the historical pragma text
        if table:
            # Bounded size: the archived protocol keeps every request under a 60k-token input gate.
            table["directives_on_target_slots"] = kept[:_KG_ALIGNED_MAX_ROWS]
            omitted = without_slot + max(0, len(kept) - _KG_ALIGNED_MAX_ROWS)
            if omitted:
                table["directives_without_a_target_slot_or_omitted"] = omitted


_KG_WITNESS_MAX_OFF_SURFACE = 8


def _pragma_parameters_match(left: str, right: str) -> bool:
    from .kg_aligned import directive_parameters

    family = _pragma_family(left)
    return family == _pragma_family(right) and directive_parameters(left, family) == directive_parameters(right, family)


def _finalize_kg_witnesses(context_json: Dict[str, Any], slot_rows: List[Dict[str, Any]]) -> None:
    """Shown same-program design points as fills on the final slot surface.

    Each fill is checked with the same sanitizer that admits the model's fills.
    A verified line the final surface cannot carry exactly is listed apart, with
    the closest legal line when the sanitizer gives one, so the model can see
    which part of the verified configuration it cannot reproduce here.
    """
    visible = {str(x) for x in context_json.get("allowed_prompt_slot_ids") or []}
    rows = {str(row.get("slot_id") or ""): row for row in slot_rows if str(row.get("slot_id") or "")}
    witnesses: List[Dict[str, Any]] = []
    for document in context_json.get("historical_dse_documents") or []:
        raw = document.pop("kg_witness_configuration", None)
        if not raw:
            continue
        fills: Dict[str, str] = {}
        adjusted: List[Dict[str, str]] = []
        off_surface = [str(x) for x in raw.get("not_on_mined_slots") or []]
        for slot_id, lines in (raw.get("fills") or {}).items():
            row = rows.get(str(slot_id))
            for line in lines:
                if row is None or str(slot_id) not in visible:
                    off_surface.append(line)
                    continue
                clean = _sanitize_dse_pragma_for_slot(line, row, bounded=False, mechanism_relaxation=True)
                if clean and _pragma_parameters_match(clean, line):
                    fills[str(slot_id)] = (fills.get(str(slot_id), "") + clean + "\n")
                else:
                    adjusted.append({
                        "slot_id": str(slot_id),
                        "verified_line": line,
                        **({"closest_legal_line": clean} if clean else {}),
                    })
        complete = not off_surface and not adjusted
        witnesses.append(_prompt_prune_empty({
            "evidence_id": document.get("evidence_id"),
            "design_point": raw.get("design_point"),
            "paired_latency": raw.get("paired_latency"),
            "reproducible_on_this_surface": "complete" if complete else "partial",
            "fills": fills,
            "verified_lines_outside_slot_envelope": adjusted,
            "verified_lines_without_a_slot_here": off_surface[:_KG_WITNESS_MAX_OFF_SURFACE],
            "verified_lines_without_a_slot_here_count": len(off_surface) if len(off_surface) > _KG_WITNESS_MAX_OFF_SURFACE else None,
            "effective_replication_by_nest": raw.get("replication_by_nest"),
        }))
    if witnesses:
        context_json["kg_verified_witnesses"] = {
            "what": (
                "Retrieved design points of this same kernel, written as fills on this prompt's slot IDs. "
                "Each one synthesized as a whole configuration. 'complete' means every one of its lines is "
                "legal here, so these fills reproduce that verified design; lines listed apart are the part "
                "of the verified design that this surface cannot carry exactly."
            ),
            "witnesses": witnesses,
        }


def _finalize_kg_verified_region(context_json: Dict[str, Any], slot_rows: List[Dict[str, Any]]) -> None:
    """Per loop nest, the effective replication of this kernel's verified design points."""
    visible = {str(x) for x in context_json.get("allowed_prompt_slot_ids") or []}
    nests: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for row in slot_rows:
        slot_id = str(row.get("slot_id") or "")
        nest = (row.get("loop_features") or {}).get("kg_nest")
        if slot_id not in visible or not nest:
            continue
        key = (str(nest.get("root_file") or ""), int(nest.get("root_line") or 0))
        entry = nests.setdefault(key, {
            "nest_root": f"{nest.get('root_label') or 'loop'} at {key[0]}:{key[1]}",
            "loop_slot_ids": [],
            "verified_replications": sorted(set(int(x) for x in nest.get("verified_replications") or [])),
            "max_verified_replication": max(int(x) for x in nest.get("verified_replications") or [1]),
            "verified_design_points": int(nest.get("verified_points") or 0),
        })
        if slot_id not in entry["loop_slot_ids"]:
            entry["loop_slot_ids"].append(slot_id)
    sequential = [nests[key]["nest_root"] for key in sorted(nests) if nests[key]["max_verified_replication"] <= 1]
    parallel = [nests[key] for key in sorted(nests) if nests[key]["max_verified_replication"] > 1]
    if nests:
        context_json["kg_verified_region"] = {
            "definition": (
                "Effective replication of a loop nest: the largest product, over the loops of one path from the "
                "nest's outermost loop to an innermost loop, of each loop's UNROLL factor; a fully unrolled loop "
                "counts its trip count and every loop below a PIPELINE counts as fully unrolled (Vitis HLS unrolls "
                "them). The values are those of this kernel's verified design points in the evidence graph, every "
                "one of which synthesized. Configurations up to max_verified_replication on every nest stay inside "
                "the verified region."
            ),
            "nests": parallel,
            "nests_no_verified_design_point_replicates": sequential,
        }


def _extract_kg_marker_block(evidence: str, marker: str) -> Optional[Dict[str, Any]]:
    """A JSON block appended to the retrieval context under ``marker``."""
    for line in str(evidence or "").splitlines():
        if line.startswith(marker):
            return json.loads(line[len(marker):])
    return None


def _extract_kg_nest_evidence(evidence: str) -> Optional[Dict[str, Any]]:
    """The loop-nest retrieval block appended to the context by kg_nest.attach_nest_evidence."""
    from .kg_nest import NEST_EVIDENCE_MARKER

    for line in str(evidence or "").splitlines():
        if line.startswith(NEST_EVIDENCE_MARKER):
            return json.loads(line[len(NEST_EVIDENCE_MARKER):])
    return None


def _compact_historical_dse_documents(
    evidence_cards: List[Dict[str, Any]],
    *,
    limit: int = 3,
) -> List[Dict[str, Any]]:
    """Expose retrieved historical pragma/QoR records without target directives."""
    out: List[Dict[str, Any]] = []
    for card in evidence_cards or []:
        directives = [
            str(value) for value in (card.get("historical_directives") or []) if str(value)
        ]
        local_evidence = list(card.get("retrieval_supported_local_evidence") or [])
        factual_summary = card.get("factual_parent_summary")
        direct_chunks = card.get("source") in {
            "direct_retrieved_chunks_v1",
            "direct_topk_chunks_v1",
        }
        if not directives and not local_evidence and not factual_summary:
            continue
        out.append(
            _prompt_prune_empty(
                {
                    "evidence_id": card.get("evidence_id") or card.get("id"),
                    "historical_kernel_id": card.get("historical_kernel_id") or card.get("kernel_id"),
                    "historical_parent_dsepoint_id": card.get("historical_parent_dsepoint_id"),
                    "paired_qor": None if direct_chunks else card.get("paired_qor"),
                    "historical_directive_origin": card.get("historical_directive_origin"),
                    "historical_directives": None if direct_chunks else directives,
                    "historical_constraints": (
                        None if direct_chunks else card.get("historical_constraints")
                    ),
                    "factual_parent_summary": factual_summary,
                    "retrieval_supported_local_evidence": local_evidence,
                    "graph_binding": card.get("graph_binding"),
                    "structural_alignment": card.get("structural_alignment"),
                    "kg_aligned_configuration": card.get("kg_aligned_configuration"),
                    "kg_witness_configuration": card.get("kg_witness_configuration"),
                    "kg_variant_relation": card.get("kg_variant_relation"),
                    "use_policy": "analyze_history_then_independently_author_target_fills",
                }
            )
        )
        if len(out) >= limit:
            break
    return out


def _transferable_qor_prior_index(
    evidence_cards: List[Dict[str, Any]],
    *,
    target_kernel_id: str,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Aggregate leakage-safe, source-comparable QoR by mechanism family."""
    target = str(target_kernel_id or "").strip().lower()
    values_by_family: Dict[str, List[Tuple[float, str]]] = {}
    excluded_target_ids: List[str] = []
    ignored_noncomparable_ids: List[str] = []
    for card in evidence_cards or []:
        if not isinstance(card, dict):
            continue
        evidence_id = str(card.get("evidence_id") or card.get("id") or "")
        source_kernel = str(
            card.get("kernel_id")
            or card.get("task")
            or card.get("source_kernel")
            or ""
        ).strip()
        if target and source_kernel.lower() == target:
            if evidence_id:
                excluded_target_ids.append(evidence_id)
            continue
        qev = _kg_card_qor_evidence(card)
        source_qor = card.get("source_qor") or {}
        comparable = (
            qev.get("comparable")
            if qev.get("comparable") is not None
            else source_qor.get("comparable_within_source")
        )
        speedup = (
            card.get("speedup")
            or card.get("speedup_vs_baseline")
            or (card.get("qor_summary") or {}).get("best_speedup")
            or qev.get("speedup")
            or source_qor.get("speedup")
        )
        try:
            speedup_value = float(speedup)
        except (TypeError, ValueError):
            speedup_value = 0.0
        if comparable is not True or not math.isfinite(speedup_value) or speedup_value <= 0.0:
            if evidence_id:
                ignored_noncomparable_ids.append(evidence_id)
            continue
        mechanism = card.get("mechanism") or {}
        directives = mechanism.get("key_directives") or card.get("candidate_pragmas") or []
        families = [
            str(value).strip().lower()
            for value in (
                mechanism.get("families")
                or [_family_from_text(item) for item in directives]
                or []
            )
            if str(value).strip()
        ]
        clipped = min(4.0, max(0.5, speedup_value))
        for family in dict.fromkeys(families):
            values_by_family.setdefault(family, []).append((clipped, evidence_id))

    index: Dict[str, Dict[str, Any]] = {}
    for family, rows in values_by_family.items():
        log_mean = sum(math.log(value) for value, _ in rows) / len(rows)
        index[family] = {
            "qor_prior": round(math.exp(log_mean), 6),
            "evidence_count": len(rows),
            "evidence_ids": [evidence_id for _, evidence_id in rows if evidence_id],
            "aggregation": "clipped_geomean_speedup",
        }
    return index, {
        "target_kernel_id": target_kernel_id,
        "same_target_evidence_excluded": sorted(set(excluded_target_ids)),
        "noncomparable_evidence_ignored": sorted(set(ignored_noncomparable_ids)),
        "comparable_family_count": len(index),
        "qor_clip": [0.5, 4.0],
        "target_task_dse_allowed": False,
    }


def _causal_card_priority_key(row: Dict[str, Any]) -> Tuple[int, float, float, float, str]:
    card = row.get("current_target_causal_action_card") or {}
    use_rank = {
        "core": 0,
        "explore_once": 1,
        "optional_support": 2,
        "weak_or_prior_only": 3,
        "avoid": 9,
    }.get(str(card.get("recommended_use") or ""), 8)
    impact = card.get("impact_upper_bound_ratio")
    try:
        impact_f = float(impact) if impact is not None else 0.0
    except (TypeError, ValueError):
        impact_f = 0.0
    return (
        use_rank,
        -impact_f,
        -float((row.get("diagnostic_evidence") or {}).get("support_score") or 0.0),
        -float(row.get("selection_score") or 0.0),
        str(row.get("slot_id") or ""),
    )


def _prompt_candidate_pragmas(slot: Dict[str, Any], cands: List[str]) -> List[str]:
    forbidden = set(_slot_forbidden_families(slot))
    tags = set(_slot_risk_tags(slot))
    strong_qor = bool(slot.get("kg_positive_qor")) and float(slot.get("kg_binding_confidence") or 0.0) >= 0.50
    diagnostic = slot.get("diagnostic_evidence") or {}
    gate = diagnostic.get("criticality_gate") or {}
    strong_material_diagnostic = bool(
        str(gate.get("status") or "").upper().startswith("MATERIAL")
        and float(diagnostic.get("support_score") or 0.0) > 0.0
        and not gate.get("hard_reject")
    )
    allowed_var = _slot_allowed_variable(slot)
    out: List[str] = []
    for cand in cands or []:
        fam = _family_from_text(cand)
        if fam and fam in forbidden:
            continue
        if fam in _DSE_ARRAY_FAMILIES:
            vars_found = _pragma_variables(str(cand))
            if vars_found and (not allowed_var or any(v != allowed_var for v in vars_found)):
                continue
        if fam == "unroll" and "large_tripcount" in tags and not (strong_qor or strong_material_diagnostic):
            factor = _pragma_factor(cand)
            if factor is not None and factor > 2:
                continue
        if cand not in out:
            out.append(cand)
    return out


def _row_raw_pragmas(row: Dict[str, Any]) -> List[str]:
    return [str(x) for x in (row.get("candidates") or row.get("candidate_pragmas") or [])]


def _slot_constraints_summary(row: Dict[str, Any]) -> Dict[str, Any]:
    tags = _slot_risk_tags(row)
    forbidden = _slot_forbidden_families(row)
    return {
        "risk_tags": tags,
        "forbidden_families": forbidden,
        "selection_policy": _slot_selection_policy(row),
        "tripcount_class": _slot_tripcount_class(row),
    }


def _slot_context_note(row: Dict[str, Any]) -> str:
    tags = _slot_risk_tags(row)
    forbidden = _slot_forbidden_families(row)
    if not tags and not forbidden:
        return ""
    parts = []
    if tags:
        parts.append("risk_tags=" + ",".join(tags))
    if forbidden:
        parts.append("forbidden_families=" + ",".join(forbidden))
    return "; ".join(parts)


def _semantic_slot_key(row: Dict[str, Any]) -> str:
    loc = str(row.get("location") or row.get("loop_label") or "").lower()
    leaf = loc.rsplit("/", 1)[-1]
    toks = [t for t in re.split(r"[^a-z0-9]+", leaf) if t and t != "loop"]
    if not toks:
        return leaf
    return "_".join(toks[-4:])


def _slot_group_key(row: Dict[str, Any]) -> str:
    file_rel = str(row.get("file_rel") or "").lower()
    loc = str(row.get("location") or row.get("loop_label") or "").lower()
    parts = [p for p in loc.split("/") if p]
    func = parts[0] if parts else ""
    semantic = _semantic_slot_key(row)
    return "|".join([file_rel, func, semantic])


def _slot_function_name(row: Dict[str, Any]) -> str:
    explicit = str(row.get("function") or "").strip()
    if explicit:
        return explicit
    loc = str(row.get("location") or row.get("loop_label") or "")
    parts = [p for p in loc.split("/") if p]
    return parts[0] if parts else ""


def _slot_location_parts(row: Dict[str, Any]) -> List[str]:
    loc = str(row.get("location") or row.get("loop_label") or "")
    return [p for p in loc.split("/") if p]


def _slot_loop_depth(row: Dict[str, Any]) -> int:
    try:
        return int((row.get("loop_features") or {}).get("depth") or 0)
    except (TypeError, ValueError):
        return 0


def _loop_flatten_structurally_legal(row: Dict[str, Any]) -> bool:
    """LOOP_FLATTEN is meaningful only for a source-confirmed loop nest."""
    try:
        return int((row.get("loop_features") or {}).get("nested_loop_count") or 0) > 0
    except (TypeError, ValueError):
        return False


def _same_loop_chain(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    if str(a.get("file_rel") or "") != str(b.get("file_rel") or ""):
        return False
    pa = _slot_location_parts(a)
    pb = _slot_location_parts(b)
    if not pa or not pb or pa[0] != pb[0]:
        return False
    shorter, longer = (pa, pb) if len(pa) <= len(pb) else (pb, pa)
    if longer[: len(shorter)] == shorter:
        return True
    leaf_a = pa[-1].lower()
    leaf_b = pb[-1].lower()
    depth_a = _slot_loop_depth(a)
    depth_b = _slot_loop_depth(b)
    if leaf_a.startswith("loop_l") and leaf_b.startswith("loop_l") and depth_a and depth_b and depth_a != depth_b:
        return True
    return False


def _strong_qor_row(row: Dict[str, Any]) -> bool:
    return bool(row.get("kg_positive_qor")) and float(row.get("kg_binding_confidence") or 0.0) >= 0.50


def _pipeline_rank(row: Dict[str, Any]) -> float:
    lf = row.get("loop_features") or {}
    depth = _slot_loop_depth(row)
    role = str(lf.get("role") or "").lower()
    tags = set(_slot_risk_tags(row))
    trip = _static_loop_tripcount(row)
    score = 0.0
    if _strong_qor_row(row):
        score += 8.0
    score += 2.0 * float(row.get("selection_score") or 0.0)
    score += 2.0 * float(row.get("qor_score") or 0.0)
    score += 0.04 * float(row.get("slot_score") or 0.0)
    score += 0.75 * depth
    if any(tok in role for tok in ("compute", "accumulate", "update", "reduction")):
        score += 2.0
    if trip is not None:
        if trip <= 16:
            score += 2.0
        elif trip <= 64:
            score += 1.0
        else:
            score -= 2.0
    else:
        score -= 1.0
    if tags & {"outer_or_top_loop", "function_entry", "memory_bound_loop"}:
        score -= 6.0
    if "symbolic_or_large_compute_pipeline" in tags:
        score -= 1.0
    return score


def _risk_prefilter_rows(rows: List[Dict[str, Any]], *, min_keep: int = 12) -> List[Dict[str, Any]]:
    """Drop slots that only survive as prompt noise after local risk filtering."""
    kept: List[Dict[str, Any]] = []
    for row in rows:
        if not _prompt_candidate_pragmas(row, row.get("candidates") or []):
            continue
        if str(row.get("selection_policy") or _slot_selection_policy(row)) == "avoid" and not _strong_qor_row(row):
            continue
        kept.append(row)
    return kept if len(kept) >= min_keep else rows


def _slot_side_path_level(row: Dict[str, Any]) -> str:
    loc = str(row.get("location") or "").lower()
    file_rel = str(row.get("file_rel") or "").lower()
    text = f"{file_rel} {loc}"
    if any(tok in text for tok in ("global_mean_pool", "output", "scoring_fn", "scoreing_fn", "readout")):
        return "side_path"
    return "main_path"


def _pragma_variables(text: str) -> List[str]:
    vars_found: List[str] = []
    for m in re.finditer(r"\bvariable\s*=\s*([A-Za-z_]\w*)", str(text or "")):
        vars_found.append(m.group(1))
    return vars_found


def _protected_slot_reason(row: Dict[str, Any]) -> str:
    """Return a compact protected-tier reason, or empty string.

    The protected tier is deliberately simple: preserve retrieved/QoR-backed
    slots and a few HLS-common high-value structural actions. It is not a risk
    model and does not replace synthesis.
    """
    kind = str(row.get("kind") or "").lower()
    loc = str(row.get("location") or "").lower()
    file_rel = str(row.get("file_rel") or "").lower()
    role = str((row.get("loop_features") or {}).get("role") or "").lower()
    trip = str((row.get("loop_features") or {}).get("tripcount_expr") or "").lower()
    kg_strong = bool(row.get("kg_positive_qor")) and float(row.get("kg_binding_confidence") or 0.0) >= 0.50
    diagnostic_families = set((row.get("diagnostic_evidence") or {}).get("causal_families_supported") or [])
    row_families = _row_candidate_families(row)
    if diagnostic_families & row_families:
        return "target_diagnostic_supported"
    if kind == "pipeline" and "pipeline" in set(_slot_forbidden_families(row)) and not kg_strong:
        return ""
    if (
        float(row.get("evidence_match_score") or 0.0) > 0.0
        or kg_strong
    ):
        return "retrieved_qor_supported"
    if kind == "unroll" and "load" in (loc + " " + file_rel):
        if any(tok in loc for tok in ("dim_out", "output", "node_embedding", "weights")):
            return "load_or_weight_output_unroll"
    if kind == "unroll" and trip in {"emb_dim", "num_heads"} and "compute_with_memory" in role:
        if any(tok in loc for tok in ("dim_out", "node_embedding", "weights", "linear_proj", "skip_proj")):
            return "memory_compute_unroll"
    if kind == "pipeline" and ("write" in role or "update" in role or "accumulate" in loc):
        return "update_or_accumulate_pipeline"
    return ""


def _protected_reason_rank(reason: Any) -> int:
    order = {
        "target_diagnostic_supported": 0,
        "load_or_weight_output_unroll": 1,
        "memory_compute_unroll": 2,
        "update_or_accumulate_pipeline": 3,
        "retrieved_qor_supported": 4,
    }
    return order.get(str(reason or ""), 9)


def _interleave_protected_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        reason = str(row.get("protected_reason") or "")
        if not reason:
            continue
        groups.setdefault(reason, []).append(row)
    for reason, items in groups.items():
        items.sort(
            key=lambda x: (
                -float(x.get("selection_score") or 0.0),
                -float(x.get("slot_score") or 0.0),
                str(x.get("slot_id") or ""),
            )
        )
    ordered_reasons = sorted(groups, key=_protected_reason_rank)
    out: List[Dict[str, Any]] = []
    max_len = max((len(v) for v in groups.values()), default=0)
    for idx in range(max_len):
        for reason in ordered_reasons:
            items = groups.get(reason) or []
            if idx < len(items):
                out.append(items[idx])
    return out


def _typed_wide_row_role(row: Dict[str, Any]) -> str:
    cands = _prompt_candidate_pragmas(row, row.get("candidates") or [])
    fams = {_family_from_text(c) for c in cands}
    if fams & {"pipeline", "unroll", "loop_flatten", "loop_tripcount"}:
        return "critical_loop_candidate"
    if fams & {"array_partition", "array_reshape", "bind_storage", "resource", "dependence"}:
        return "memory_support_candidate"
    if fams & {"dataflow", "inline", "stream"}:
        return "function_region_candidate"
    return "other_candidate"


def _row_candidate_families(row: Dict[str, Any]) -> set[str]:
    return {
        _family_from_text(c)
        for c in _prompt_candidate_pragmas(row, row.get("candidates") or row.get("candidate_pragmas") or [])
        if _family_from_text(c)
    }


def _loop_access_arrays(row: Dict[str, Any]) -> set[str]:
    lf = row.get("loop_features") or {}
    out = set()
    for key in ("array_reads", "array_writes"):
        for name in lf.get(key) or []:
            s = str(name or "").strip()
            if s:
                out.add(s)
    for key in ("array_reads", "array_writes", "read_arrays", "write_arrays"):
        for name in row.get(key) or []:
            s = str(name or "").strip()
            if s:
                out.add(s)
    return out


def _slot_line_number(row: Dict[str, Any]) -> Optional[int]:
    for key in ("source_line", "insert_before_line", "line", "header_line"):
        try:
            val = row.get(key)
            if val is not None:
                return int(val)
        except (TypeError, ValueError):
            continue
    label = str(row.get("loop_label") or row.get("location") or "")
    m = re.search(r"(?:loop_L|VITIS_LOOP_)(\d+)", label)
    if m:
        return int(m.group(1))
    return None


def _loop_source_lines_from_name(loop_name: str) -> List[int]:
    lines: List[int] = []
    for match in re.finditer(r"VITIS_LOOP_(\d+)_", str(loop_name or "")):
        try:
            line = int(match.group(1))
        except ValueError:
            continue
        if line not in lines:
            lines.append(line)
    m = re.search(r"loop_L(\d+)", str(loop_name or ""))
    if m:
        line = int(m.group(1))
        if line not in lines:
            lines.append(line)
    return lines


def _slot_loop_header_line(row: Dict[str, Any]) -> Optional[int]:
    loop_features = row.get("loop_features") or {}
    try:
        value = loop_features.get("header_line")
        if value is not None:
            return int(value)
    except (TypeError, ValueError):
        pass
    return _slot_line_number(row)


def _loop_record_source_lines(record: Dict[str, Any]) -> List[int]:
    scope = record.get("scope") or {}
    out = _loop_source_lines_from_name(str(scope.get("loop") or record.get("loop") or ""))
    try:
        source_line = scope.get("source_line")
        if source_line is not None:
            line = int(source_line)
            if line not in out:
                out.insert(0, line)
    except (TypeError, ValueError):
        pass
    if str(record.get("type") or "") == "pipeline_implied_complete_unroll_risk":
        try:
            operation_line = (record.get("source") or {}).get("operation_line")
            if operation_line is not None:
                line = int(operation_line)
                if line not in out:
                    out.append(line)
        except (TypeError, ValueError):
            pass
    return out


def _source_file_basename(value: Any) -> str:
    return str(value or "").replace("\\", "/").rsplit("/", 1)[-1]


def _report_loop_contains_label(report_loop: str, source_label: str) -> bool:
    report = str(report_loop or "").strip()
    label = str(source_label or "").strip()
    if not report or not label:
        return False
    if report == label:
        return True
    return bool(re.search(rf"(?:^|_){re.escape(label)}(?:_|$)", report))


def _source_owned_loop_match(row: Dict[str, Any], diagnostic: Dict[str, Any]) -> Tuple[bool, str]:
    """Bind a Vitis report loop to the source-owned loop slot.

    Function ownership is authoritative after applying only explicit Tcl/CFLAG
    aliases. A report operation line never permits a cross-function label match.
    """
    if not (row.get("loop_features") or row.get("loop_uid") or row.get("source_line")):
        return False, ""
    scope = diagnostic.get("scope") or {}
    slot_file = _source_file_basename(row.get("file_rel"))
    report_file = _source_file_basename(scope.get("source_file") or (diagnostic.get("source") or {}).get("file"))

    slot_function = str(
        row.get("normalized_function") or _slot_function_name(row)
    ).strip()
    function_aliases = {
        str(value).strip()
        for value in (row.get("function_aliases") or [])
        if str(value).strip()
    }
    function_aliases.add(slot_function)
    report_function = str(scope.get("source_owner_function") or scope.get("function") or "").strip()
    if report_function in function_aliases:
        report_function = slot_function
    if report_function and slot_function and report_function != slot_function:
        slot_header_line = _slot_loop_header_line(row)
        report_lines = set(_loop_record_source_lines(diagnostic))
        ancestor_functions = {
            str(value).strip()
            for value in (row.get("ancestor_functions") or [])
            if str(value).strip()
        }
        if (
            slot_header_line is not None
            and slot_header_line in report_lines
            and (
                (slot_file and report_file == slot_file)
                or (not report_file and report_function in ancestor_functions)
            )
        ):
            return True, "same_flattened_source_line"
        report_loop = str(scope.get("loop") or diagnostic.get("loop") or "").strip()
        loop_is_unlabeled = not bool((row.get("loop_features") or {}).get("is_labeled"))
        if (
            not report_lines
            and loop_is_unlabeled
            and report_function in ancestor_functions
            and report_loop.casefold() == slot_function.casefold()
        ):
            return True, "same_flattened_callee_function"
        return False, ""
    slot_uid = str(row.get("loop_uid") or "").strip()
    report_uid = str(scope.get("source_loop_uid") or scope.get("loop_uid") or "").strip()
    report_uid_function = report_uid.split("|", 1)[0] if "|" in report_uid else ""
    if report_uid_function in function_aliases:
        report_uid = slot_function + report_uid[len(report_uid_function):]
    normalized_slot_uid = slot_uid
    slot_uid_function = slot_uid.split("|", 1)[0] if "|" in slot_uid else ""
    if slot_uid_function and slot_function:
        normalized_slot_uid = slot_function + slot_uid[len(slot_uid_function):]
    if normalized_slot_uid and report_uid and normalized_slot_uid == report_uid:
        return True, "same_report_loop"

    slot_header_line = _slot_loop_header_line(row)
    report_lines = set(_loop_record_source_lines(diagnostic))
    if slot_header_line is not None and report_lines and slot_header_line in report_lines:
        if report_function == slot_function or (
            not report_function and slot_file and report_file == slot_file
        ):
            return True, "same_source_owned_loop_line"

    report_loop = str(scope.get("loop") or diagnostic.get("loop") or "").strip()
    source_label = str(row.get("loop_label") or "").strip()
    if not source_label and "|label:" in slot_uid:
        source_label = slot_uid.split("|label:", 1)[1]
    if not source_label:
        source_label = str(row.get("location") or "").rsplit("/", 1)[-1].strip()
    if not _report_loop_contains_label(report_loop, source_label):
        return False, ""
    if report_function and slot_function and report_function == slot_function:
        return True, "same_source_owned_loop_label"
    return False, ""


def _slot_effective_baseline_state(
    row: Dict[str, Any],
    baseline_diagnostics: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Map typed Vitis baseline actions and loop metrics to one source slot."""
    diagnostics = baseline_diagnostics or {}
    effective = diagnostics.get("effective_baseline") or {}
    actions = effective.get("inferred_actions") or []
    loop_metrics = effective.get("loop_metrics") or []
    slot_line = _slot_line_number(row)
    slot_file = str(row.get("file_rel") or "").replace("\\", "/")
    slot_file_name = slot_file.rsplit("/", 1)[-1]
    slot_function = _slot_function_name(row)
    slot_loop_uid = str(row.get("loop_uid") or canonical_loop_uid(
        slot_function,
        str(row.get("loop_label") or ""),
        _slot_line_number(row),
    ))
    allowed_var = _slot_allowed_variable(row)

    pipeline_action: Optional[Dict[str, Any]] = None
    for action in actions:
        if not isinstance(action, dict) or action.get("family") != "pipeline":
            continue
        action_file = str(action.get("file") or "").replace("\\", "/").rsplit("/", 1)[-1]
        action_line = action.get("line")
        file_match = not action_file or not slot_file_name or action_file == slot_file_name
        line_match = slot_line is not None and action_line is not None and int(slot_line) == int(action_line)
        if file_match and line_match:
            pipeline_action = action
            break

    matched_loop: Optional[Dict[str, Any]] = None
    for record in loop_metrics:
        if not isinstance(record, dict):
            continue
        scope = record.get("scope") or {}
        loop_name = str(scope.get("loop") or "")
        source_line = scope.get("source_line")
        function = str(scope.get("function") or "")
        record_loop_uid = str(scope.get("loop_uid") or canonical_loop_uid(function, loop_name, source_line))
        same_loop_uid = bool(slot_loop_uid and record_loop_uid == slot_loop_uid)
        source_line_match, _ = _source_owned_loop_match(row, record)
        if same_loop_uid or source_line_match:
            matched_loop = record
            break

    partition_action: Optional[Dict[str, Any]] = None
    if allowed_var:
        array_line = (row.get("array_features") or {}).get("decl_line")
        for action in actions:
            if not isinstance(action, dict) or action.get("family") != "array_partition":
                continue
            action_file = str(action.get("file") or "").replace("\\", "/").rsplit("/", 1)[-1]
            action_line = action.get("line")
            file_match = bool(action_file and slot_file_name and action_file == slot_file_name)
            line_match = bool(array_line is not None and action_line is not None and int(array_line) == int(action_line))
            if str(action.get("variable") or "") == allowed_var and file_match and line_match:
                partition_action = action
                break

    state: Dict[str, Any] = {
        "scope_match": (
            "exact_source"
            if pipeline_action or partition_action
            else "report_source_line"
            if matched_loop
            else "none"
        ),
        "pipeline": {"present": False},
        "array_partition": {"present": False},
        "dominated_families": [],
    }
    if pipeline_action or matched_loop:
        metrics = (matched_loop or {}).get("metrics") or {}
        pipeline_present = bool(
            pipeline_action
            or metrics.get("pipelined") is True
            or (
                metrics.get("pipelined") is None
                and (
                    metrics.get("target_ii") is not None
                    or metrics.get("achieved_ii") is not None
                )
            )
        )
        source = dict((matched_loop or {}).get("source") or {})
        if source.get("report"):
            source["report"] = str(source["report"]).replace("\\", "/").rsplit("/", 1)[-1]
        if source.get("reports"):
            source["reports"] = [
                str(path or "").replace("\\", "/").rsplit("/", 1)[-1]
                for path in source["reports"]
            ]
        state["pipeline"] = {
            "present": pipeline_present,
            "report_observed": bool(matched_loop),
            "origin": (pipeline_action or {}).get("origin") or "vitis_report",
            "loop": (pipeline_action or {}).get("loop") or ((matched_loop or {}).get("scope") or {}).get("loop"),
            "target_ii": metrics.get("target_ii"),
            "achieved_ii": metrics.get("achieved_ii"),
            "latency_min": metrics.get("latency_min"),
            "latency_max": metrics.get("latency_max"),
            "iteration_latency": metrics.get("iteration_latency"),
            "tripcount": metrics.get("tripcount"),
            "pipelined": metrics.get("pipelined"),
            "top_latency_criticality": (matched_loop or {}).get("top_latency_criticality") or {},
            "source": source or None,
        }
        target_ii = metrics.get("target_ii")
        achieved_ii = metrics.get("achieved_ii")
        origin = str((pipeline_action or {}).get("origin") or "vitis_report").lower()
        criticality = (matched_loop or {}).get("top_latency_criticality") or {}
        retuning_allowed = bool(
            pipeline_present
            and (target_ii == 1 or (target_ii is None and achieved_ii == 1))
            and str(criticality.get("status") or "").upper() == "MATERIAL"
            and (not pipeline_action or origin in {"vitis_auto", "vitis_report"})
        )
        if retuning_allowed:
            state["pipeline"]["explicit_ii_retuning_allowed"] = True
        if pipeline_present and (target_ii == 1 or (target_ii is None and achieved_ii == 1)):
            if not retuning_allowed:
                state["dominated_families"].append("pipeline")
    if partition_action:
        state["array_partition"] = {
            "present": True,
            "origin": partition_action.get("origin"),
            "type": partition_action.get("partition_type"),
            "factor": partition_action.get("factor"),
            "dim": partition_action.get("dim"),
            "variable": partition_action.get("variable"),
        }
    return state


def _slot_diagnostic_evidence(row: Dict[str, Any], baseline_diagnostics: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    diagnostics = baseline_diagnostics or {}
    bottlenecks: List[Dict[str, Any]] = []
    seen_diagnostics = set()
    for source_items in (diagnostics.get("causal_bottlenecks") or [], diagnostics.get("bottlenecks") or []):
        if not isinstance(source_items, list):
            continue
        for item in source_items:
            if not isinstance(item, dict):
                continue
            scope = item.get("scope") or {}
            key = (
                item.get("type"),
                item.get("array"),
                item.get("port"),
                item.get("variable"),
                scope.get("loop_uid") or item.get("loop"),
            )
            if key not in seen_diagnostics:
                seen_diagnostics.add(key)
                bottlenecks.append(item)
    fams = _row_candidate_families(row)
    slot_line = _slot_line_number(row)
    slot_loc = str(row.get("location") or row.get("canonical_target") or "").lower()
    slot_label = str(row.get("loop_label") or "").lower()
    slot_loop_uid = str(row.get("loop_uid") or canonical_loop_uid(
        _slot_function_name(row),
        str(row.get("loop_label") or ""),
        slot_line,
    ))
    allowed_var = _slot_allowed_variable(row)
    access_aliases = {x.lower() for x in _loop_access_arrays(row)}
    for arr in list(access_aliases):
        access_aliases.update({x.lower() for x in _memory_aliases(arr)})
    items: List[Dict[str, Any]] = []
    support_score = 0.0
    risk_score = 0.0
    memory_port_supported = False
    memory_access_path_supported = False
    loop_schedule_supported = False
    complete_unroll_risk = False
    limiting_factors = set()
    causal_families_supported = set()
    matched_criticality_statuses: List[str] = []
    matched_criticality_records: List[Dict[str, Any]] = []

    def record_criticality(diag: Dict[str, Any]) -> str:
        record = dict(diag.get("top_latency_criticality") or {})
        status = str(record.get("status") or "UNKNOWN").upper()
        if status not in {"LOW", "MATERIAL", "UNKNOWN"}:
            status = "UNKNOWN"
        matched_criticality_statuses.append(status)
        if record:
            matched_criticality_records.append(record)
        return status

    def scope_matches(diag: Dict[str, Any], *, require_loop: bool) -> bool:
        scope = diag.get("scope") or {}
        diag_file = _source_file_basename(scope.get("source_file") or (diag.get("source") or {}).get("file"))
        slot_file = _source_file_basename(row.get("file_rel"))
        if diag_file and slot_file and diag_file != slot_file:
            return False
        if require_loop:
            matched, _ = _source_owned_loop_match(row, diag)
            return matched
        diag_function = str(scope.get("function") or "")
        slot_function = _slot_function_name(row)
        if diag_function and slot_function and diag_function != slot_function:
            return False
        return True

    def operation_is_inside_slot_loop(diag: Dict[str, Any]) -> bool:
        """Match a report operation to a source loop without copying loop metrics.

        A Vitis memory violation can be reported on an enclosing loop while the
        named access is physically located in a nested loop.  Containment is
        useful for forming a compute-memory mechanism, but it is not evidence
        that the nested loop has the enclosing loop's achieved II.
        """
        if not (fams & {"pipeline", "unroll", "loop_flatten"}):
            return False
        if not scope_matches(diag, require_loop=False):
            return False
        source = diag.get("source") or {}
        operation_line = source.get("operation_line")
        loop_features = row.get("loop_features") or {}
        header_line = loop_features.get("header_line")
        end_line = loop_features.get("end_line")
        try:
            operation_line = int(operation_line)
            header_line = int(header_line)
            end_line = int(end_line)
        except (TypeError, ValueError):
            return False
        return header_line <= operation_line <= end_line

    def add_item(item: Dict[str, Any]) -> None:
        key = (item.get("type"), item.get("source_loop"), item.get("array"))
        for old in items:
            if (old.get("type"), old.get("source_loop"), old.get("array")) == key:
                return
        items.append(item)

    for diag in bottlenecks:
        if not isinstance(diag, dict):
            continue
        dtype = str(diag.get("type") or "")
        if dtype == "memory_port":
            arr = str(diag.get("array") or "").strip()
            arr_l = arr.lower()
            direct_array_match = bool(
                arr_l
                and allowed_var
                and _memory_name_matches(arr_l, allowed_var)
                and scope_matches(diag, require_loop=False)
            )
            exact_loop_access_match = bool(
                arr_l
                and any(_memory_name_matches(arr_l, access) for access in access_aliases)
                and scope_matches(diag, require_loop=True)
            )
            nested_operation_match = bool(
                arr_l
                and any(_memory_name_matches(arr_l, access) for access in access_aliases)
                and operation_is_inside_slot_loop(diag)
                and not exact_loop_access_match
            )
            if direct_array_match:
                criticality_status = record_criticality(diag)
                if criticality_status == "LOW":
                    risk_score += 0.4
                    add_item({
                        "type": "low_top_latency_impact",
                        "array": arr,
                        "confidence": "high",
                        "action_hint": "reject_low_impact_target",
                    })
                else:
                    memory_port_supported = True
                    support_score += 1.0
                    limiting_factors.add("memory_port")
                    causal_families_supported.update({"array_partition", "array_reshape", "bind_storage"})
                    add_item({
                        "type": "slot_memory_port_match",
                        "array": arr,
                        "source_loop": (diag.get("scope") or {}).get("loop") or diag.get("loop"),
                        "loop_uid": (diag.get("scope") or {}).get("loop_uid"),
                        "operation_line": (diag.get("source") or {}).get("operation_line"),
                        "confidence": diag.get("confidence") or "high",
                        "action_hint": "memory_support",
                    })
            elif exact_loop_access_match or nested_operation_match:
                criticality_status = record_criticality(diag)
                if criticality_status == "LOW":
                    risk_score += 0.4
                    add_item({
                        "type": "low_top_latency_impact",
                        "array": arr,
                        "confidence": "high",
                        "action_hint": "reject_low_impact_target",
                    })
                else:
                    memory_access_path_supported = True
                    support_score += 0.75 if exact_loop_access_match else 0.65
                    limiting_factors.add("memory_port")
                    causal_families_supported.add("paired_compute_schedule")
                    diag_scope = diag.get("scope") or {}
                    add_item({
                        "type": (
                            "slot_is_reported_memory_limited_loop"
                            if exact_loop_access_match
                            else "slot_contains_reported_memory_operation"
                        ),
                        "array": arr,
                        "source_loop": diag_scope.get("loop") or diag.get("loop"),
                        "loop_uid": diag_scope.get("loop_uid"),
                        "operation_line": (diag.get("source") or {}).get("operation_line"),
                        "confidence": diag.get("confidence") or "high",
                        "action_hint": "pair_schedule_with_report_matched_memory_support",
                        "parent_loop_metrics_not_inherited": True,
                    })
        elif dtype == "interface_port":
            port = str(diag.get("port") or "").strip()
            exact_port_match = bool(
                port
                and allowed_var
                and _memory_name_matches(port, allowed_var)
                and scope_matches(diag, require_loop=False)
            )
            if exact_port_match and "interface" in fams:
                record_criticality(diag)
                limiting_factors.add("interface_port")
                support_score += 1.0
                causal_families_supported.add("interface")
                add_item({
                    "type": "slot_external_interface_port_match",
                    "port": port,
                    "confidence": diag.get("confidence") or "high",
                    "action_hint": "interface_mode_or_bundle_probe",
                })
            elif scope_matches(diag, require_loop=True):
                record_criticality(diag)
                limiting_factors.add("interface_port")
                risk_score += 0.5
                add_item({
                    "type": "slot_external_interface_port_limit",
                    "port": port,
                    "confidence": diag.get("confidence") or "high",
                    "action_hint": "local_array_partition_is_not_a_causal_fix",
                })
        elif dtype == "carried_dependence" and scope_matches(diag, require_loop=True):
            record_criticality(diag)
            limiting_factors.add("carried_dependence")
            risk_score += 0.8
            add_item({
                "type": "slot_carried_dependence_limit",
                "source_loop": diag.get("loop"),
                "variable": diag.get("variable"),
                "confidence": diag.get("confidence") or "high",
                "action_hint": (
                    "pipeline_cannot_remove_recurrence_but_may_use_an_achievable_ii_"
                    "when_total_loop_latency_is_material"
                ),
            })
        elif dtype == "high_latency_function_instance" and fams & {"dataflow", "inline", "stream"}:
            diag_scope = diag.get("scope") or {}
            if str(diag_scope.get("function") or "") != _slot_function_name(row):
                continue
            criticality_status = record_criticality(diag)
            if criticality_status == "LOW":
                risk_score += 0.4
                continue
            supported_families = fams & {"dataflow", "inline", "stream"}
            support_score += 0.6
            limiting_factors.add("high_latency_function_instance")
            causal_families_supported.update(supported_families)
            add_item({
                "type": "slot_high_latency_function_structure",
                "confidence": diag.get("confidence") or "medium",
                "action_hint": "explore_source_validated_function_structure",
            })
        elif dtype in {"pipeline_ii_gap", "schedule_ii_constraint", "pipeline_implied_complete_unroll_risk"}:
            diag_loop = str(diag.get("loop") or "")
            if scope_matches(diag, require_loop=True):
                criticality_status = record_criticality(diag)
                if dtype == "pipeline_implied_complete_unroll_risk":
                    complete_unroll_risk = True
                    risk_score += 1.0
                    add_item({
                        "type": "slot_pipeline_complete_unroll_risk",
                        "source_loop": diag_loop,
                        "confidence": diag.get("confidence") or "high",
                        "action_hint": "avoid_outer_or_factorless_unroll",
                    })
                else:
                    if criticality_status == "LOW":
                        risk_score += 0.4
                        add_item({
                            "type": "low_top_latency_impact",
                            "source_loop": diag_loop,
                            "confidence": "high",
                            "action_hint": "reject_low_impact_target",
                        })
                    else:
                        loop_schedule_supported = True
                        support_score += 0.8
                        limiting_factors.add("schedule_ii_gap")
                        add_item({
                            "type": "slot_schedule_ii_evidence",
                            "source_loop": diag_loop,
                            "confidence": diag.get("confidence") or "medium",
                            "action_hint": "resolve_the_reported_limiter_before_changing_pipeline_target",
                        })
        elif dtype == "baseline_loop_ii_over_1" and fams & {"pipeline", "unroll"}:
            diag_scope = diag.get("scope") or {}
            if not scope_matches(diag, require_loop=True):
                continue
            criticality_status = record_criticality(diag)
            if criticality_status == "LOW":
                risk_score += 0.4
                add_item({
                    "type": "low_top_latency_impact",
                    "source_loop": diag.get("loop") or diag_scope.get("loop"),
                    "loop_uid": slot_loop_uid,
                    "confidence": "high",
                    "action_hint": "reject_low_impact_target",
                })
            else:
                trip = _static_loop_tripcount(row)
                support_score += 0.5 if trip is not None and trip <= 16 else 0.2
                loop_schedule_supported = True
                limiting_factors.add("schedule_ii_gap")
                add_item({
                    "type": "small_loop_schedule_candidate" if trip is not None and trip <= 16 else "loop_schedule_candidate",
                    "source_loop": diag.get("loop") or diag_scope.get("loop"),
                    "loop_uid": slot_loop_uid,
                    "confidence": "high",
                    "action_hint": "resolve_the_reported_memory_or_dependence_limiter",
                })
        elif dtype in {"high_latency_unpipelined_loop", "reported_material_loop"} and fams & {"pipeline", "loop_flatten", "unroll"}:
            diag_scope = diag.get("scope") or {}
            if not scope_matches(diag, require_loop=True):
                continue
            criticality_status = record_criticality(diag)
            if criticality_status == "LOW":
                risk_score += 0.4
                add_item({
                    "type": "low_top_latency_impact",
                    "source_loop": diag.get("loop") or diag_scope.get("loop"),
                    "loop_uid": slot_loop_uid,
                    "confidence": "high",
                    "action_hint": "reject_low_impact_target",
                })
            elif dtype == "reported_material_loop" and bool(diag.get("pipelined")):
                supported_families = fams & {"unroll", "loop_flatten"}
                if supported_families:
                    support_score += 0.6
                    limiting_factors.add("reported_material_loop")
                    causal_families_supported.update(supported_families)
                add_item({
                    "type": "slot_reported_material_loop",
                    "source_loop": diag.get("loop") or diag_scope.get("loop"),
                    "loop_uid": slot_loop_uid,
                    "latency_max": diag.get("latency_max"),
                    "tripcount": diag.get("tripcount"),
                    "confidence": diag.get("confidence") or "medium",
                    "action_hint": (
                        "prefer_bounded_parallelism_or_structure_over_redundant_pipeline"
                        if supported_families
                        else "baseline_pipeline_already_present"
                    ),
                })
            elif fams & {"pipeline", "loop_flatten"}:
                support_score += 0.8
                loop_schedule_supported = True
                limiting_factors.add(dtype)
                causal_families_supported.update(fams & {"pipeline", "loop_flatten"})
                add_item({
                    "type": (
                        "slot_high_latency_unpipelined_loop"
                        if dtype == "high_latency_unpipelined_loop"
                        else "slot_reported_material_loop"
                    ),
                    "source_loop": diag.get("loop") or diag_scope.get("loop"),
                    "loop_uid": slot_loop_uid,
                    "latency_max": diag.get("latency_max"),
                    "tripcount": diag.get("tripcount"),
                    "confidence": diag.get("confidence") or "medium",
                    "action_hint": "try_legal_schedule_or_structure_before_parallelism",
                })
            elif "unroll" in fams:
                limiting_factors.add("parallelism_after_schedule_probe")
                add_item({
                    "type": "slot_parallelism_probe_for_high_latency_loop",
                    "source_loop": diag.get("loop") or diag_scope.get("loop"),
                    "loop_uid": slot_loop_uid,
                    "latency_max": diag.get("latency_max"),
                    "confidence": diag.get("confidence") or "medium",
                    "action_hint": "only_support_after_schedule_candidate_exists",
                })

    if "MATERIAL" in matched_criticality_statuses:
        criticality_status = "MATERIAL"
    elif "UNKNOWN" in matched_criticality_statuses:
        criticality_status = "UNKNOWN"
    elif "LOW" in matched_criticality_statuses:
        criticality_status = "LOW"
    else:
        criticality_status = "UNKNOWN"
    criticality_hard_reject = bool(matched_criticality_statuses and criticality_status == "LOW")

    baseline_pipeline = (row.get("baseline_effective_state") or {}).get("pipeline") or {}
    baseline_criticality = baseline_pipeline.get("top_latency_criticality") or {}
    baseline_criticality_status = str(baseline_criticality.get("status") or "UNKNOWN").upper()
    parallelism_tripcount = _static_loop_tripcount(row)
    loop_parallelism_supported = bool(
        fams & {"unroll"}
        and isinstance(parallelism_tripcount, int)
        and parallelism_tripcount >= 4
        and baseline_pipeline.get("achieved_ii") == 1
        and baseline_criticality_status == "MATERIAL"
        and "carried_dependence" not in limiting_factors
        and not complete_unroll_risk
    )
    if loop_parallelism_supported:
        support_score += 0.6
        limiting_factors.add("iteration_parallelism_headroom")
        causal_families_supported.add("unroll")
        matched_criticality_statuses.append("MATERIAL")
        matched_criticality_records.append(dict(baseline_criticality))
        add_item({
            "type": "slot_material_loop_parallelism_headroom",
            "source_loop": baseline_pipeline.get("loop"),
            "tripcount": parallelism_tripcount,
            "achieved_ii": baseline_pipeline.get("achieved_ii"),
            "iteration_latency": baseline_pipeline.get("iteration_latency"),
            "confidence": "high",
            "action_hint": "bounded_unroll_can_reduce_total_loop_iterations",
        })

    if "MATERIAL" in matched_criticality_statuses:
        criticality_status = "MATERIAL"
    elif "UNKNOWN" in matched_criticality_statuses:
        criticality_status = "UNKNOWN"
    elif "LOW" in matched_criticality_statuses:
        criticality_status = "LOW"
    else:
        criticality_status = "UNKNOWN"
    criticality_hard_reject = bool(matched_criticality_statuses and criticality_status == "LOW")

    if (
        fams & {"array_partition", "array_reshape"}
        and not memory_port_supported
        and not _strong_qor_row(row)
        and not criticality_hard_reject
    ):
        add_item({
            "type": "memory_evidence_unknown",
            "confidence": "unknown",
            "action_hint": "explore_only_as_a_complementary_hypothesis_not_as_reported_fact",
        })

    return {
        "items": items[:6],
        "support_score": round(support_score, 3),
        "risk_score": round(risk_score, 3),
        "memory_port_supported": memory_port_supported,
        "memory_access_path_supported": memory_access_path_supported,
        "memory_evidence_status": (
            "SUPPORTED"
            if memory_port_supported
            else "LOW_IMPACT"
            if criticality_hard_reject
            else "UNKNOWN"
        ),
        "loop_schedule_supported": loop_schedule_supported,
        "loop_parallelism_supported": loop_parallelism_supported,
        "complete_unroll_risk": complete_unroll_risk,
        "limiting_factors": sorted(limiting_factors),
        "causal_families_supported": sorted(causal_families_supported),
        "criticality_gate": {
            "status": criticality_status,
            "hard_reject": criticality_hard_reject,
            "reason": "low_top_latency_impact_upper_bound" if criticality_hard_reject else "",
            "matched_statuses": sorted(set(matched_criticality_statuses)),
            "records": matched_criticality_records[:3],
            "unknown_is_negative_evidence": False,
        },
    }


def _prompt_bottleneck_record(item: Dict[str, Any]) -> Dict[str, Any]:
    """Remove run-directory identity while preserving diagnostic semantics."""
    out = dict(item or {})
    source = out.get("source")
    if isinstance(source, dict):
        source = dict(source)
        if source.get("report"):
            source["report"] = str(source["report"]).replace("\\", "/").rsplit("/", 1)[-1]
        if source.get("reports"):
            source["reports"] = [
                str(path or "").replace("\\", "/").rsplit("/", 1)[-1]
                for path in source["reports"]
            ]
        out["source"] = source
    return out


def _memory_aliases(var_name: str) -> set[str]:
    var = str(var_name or "").strip()
    if not var:
        return set()
    return {
        var,
        f"buff_{var}",
        f"buf_{var}",
        f"{var}_buf",
        f"{var}_buff",
    }


def _memory_name_matches(report_name: str, source_name: str) -> bool:
    report = str(report_name or "").strip().lower()
    if not report:
        return False
    for alias in _memory_aliases(source_name):
        candidate = alias.lower()
        if report == candidate or re.fullmatch(rf"{re.escape(candidate)}_[0-9]+", report):
            return True
    return False


def _bundle_slot_payload(row: Dict[str, Any], *, role: str, max_candidates: int = 4) -> Dict[str, Any]:
    del max_candidates
    return {
        "slot_id": row.get("slot_id"),
        "role": role,
        "parameter_source": "slot_candidates",
    }


def _bundle_recommended_actions(
    primary: Dict[str, Any],
    support_unroll: List[Dict[str, Any]],
    selected_memory: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Expose a compact mechanism bundle without choosing the final pragmas.

    The LLM still decides the final fill text. These action hints make the
    intended HLS mechanism explicit: one hot loop pipeline, small local
    unrolling, and only memory actions that feed the same mechanism.
    """
    actions: List[Dict[str, Any]] = []
    local_memory_support = _bundle_has_local_memory_support(selected_memory)
    primary_policy = _slot_relaxation_policy(
        primary,
        bundle_role="primary_loop",
        local_memory_support=local_memory_support,
    )
    primary_cands = _prompt_candidate_pragmas(primary, primary.get("candidates") or [])
    pipe_cands = [c for c in primary_cands if _family_from_text(c) == "pipeline"]
    unroll_cands = [c for c in primary_cands if _family_from_text(c) == "unroll"]
    if pipe_cands:
        actions.append({
            "slot_id": primary.get("slot_id"),
            "role": "primary_pipeline",
            "choose_one_of": pipe_cands[:3],
            "mechanism_relaxation_policy": primary_policy,
            "high_performance_examples": [
                x for x in _slot_relaxation_examples(primary, primary_policy, pipe_cands)
                if _family_from_text(x) == "pipeline" or _pragma_family(x) == "pipeline"
            ][:4],
            "why": "main throughput action for the selected hot loop",
        })
    if unroll_cands:
        actions.append({
            "slot_id": primary.get("slot_id"),
            "role": "primary_small_unroll",
            "choose_at_most_one_of": unroll_cands[:2],
            "mechanism_relaxation_policy": primary_policy,
            "high_performance_examples": [
                x for x in _slot_relaxation_examples(primary, primary_policy, unroll_cands)
                if _family_from_text(x) == "unroll" or _pragma_family(x) == "unroll"
            ][:4],
            "why": "optional small local parallelism on the same selected loop",
        })
    for row in support_unroll[:2]:
        cands = [c for c in _prompt_candidate_pragmas(row, row.get("candidates") or []) if _family_from_text(c) == "unroll"]
        if not cands:
            continue
        policy = _slot_relaxation_policy(
            row,
            bundle_role="support_unroll",
            local_memory_support=local_memory_support,
        )
        actions.append({
            "slot_id": row.get("slot_id"),
            "role": "support_small_unroll",
            "choose_at_most_one_of": cands[:2],
            "mechanism_relaxation_policy": policy,
            "high_performance_examples": [
                x for x in _slot_relaxation_examples(row, policy, cands)
                if _family_from_text(x) == "unroll" or _pragma_family(x) == "unroll"
            ][:4],
            "why": "feeds or complements the primary loop without adding another sibling pipeline",
        })
    for row in selected_memory[:2]:
        cands = [
            c for c in _prompt_candidate_pragmas(row, row.get("candidates") or [])
            if _family_from_text(c) in {"array_partition", "array_reshape", "bind_storage", "resource", "dependence"}
        ]
        if not cands:
            continue
        policy = _slot_relaxation_policy(row, bundle_role="support_memory", local_memory_support=True)
        actions.append({
            "slot_id": row.get("slot_id"),
            "role": "support_memory_bandwidth",
            "choose_at_most_one_of": cands[:3],
            "mechanism_relaxation_policy": policy,
            "high_performance_examples": [
                x for x in _slot_relaxation_examples(row, policy, cands)
                if _family_from_text(x) in {"array_partition", "array_reshape"}
                or _pragma_family(x) in {"array_partition", "array_reshape"}
            ][:4],
            "why": "only use if it directly feeds the primary loop's arrays",
        })
    return actions[:6]


def _memory_support_score(loop_row: Dict[str, Any], mem_row: Dict[str, Any], access_arrays: set[str]) -> float:
    score = 0.0
    if _slot_function_name(loop_row) == _slot_function_name(mem_row):
        score += 2.0
    var = _slot_allowed_variable(mem_row)
    if var and var in access_arrays:
        score += 5.0
    elif var and (_memory_aliases(var) & access_arrays):
        score += 5.5
    elif access_arrays:
        score -= 1.0
    if _strong_qor_row(mem_row):
        score += 4.0
    score += 1.5 * float(mem_row.get("qor_score") or 0.0)
    score += 0.75 * float(mem_row.get("selection_score") or 0.0)
    if any((_pragma_int_arg(str(c), "dim") or 1) >= 2 for c in mem_row.get("candidates") or []):
        score += 1.5
    if "array" not in " ".join(_row_candidate_families(mem_row)):
        score -= 0.5
    return score


def _loop_support_score(primary: Dict[str, Any], row: Dict[str, Any]) -> float:
    score = 0.0
    if _slot_function_name(primary) == _slot_function_name(row):
        score += 2.0
    if _same_loop_chain(primary, row):
        score += 2.0
    if _slot_group_key(primary) == _slot_group_key(row):
        score += 1.0
    if _strong_qor_row(row):
        score += 3.0
    score += float(row.get("selection_score") or 0.0)
    return score


def _build_mechanism_bundles(rows: List[Dict[str, Any]], *, max_bundles: int = 10) -> List[Dict[str, Any]]:
    """Build compact loop-centric HLS optimization bundles for strong LLMs.

    Bundles make the DSE action space explicit: first choose one primary loop
    mechanism, then only add unroll/memory actions that support that loop.
    """
    usable = [r for r in rows if r.get("slot_id") and _prompt_candidate_pragmas(r, r.get("candidates") or [])]
    loop_rows = [
        r for r in usable
        if set(_slot_allowed_families(r)) & {"pipeline", "unroll", "loop_flatten"}
        and str(r.get("selection_policy") or _slot_selection_policy(r)) != "avoid"
    ]
    primary_rows = [
        r for r in loop_rows
        if "pipeline" in set(_slot_allowed_families(r))
        and "pipeline" not in set(r.get("forbidden_families") or _slot_forbidden_families(r))
    ]
    if not primary_rows:
        primary_rows = loop_rows
    memory_rows = [
        r for r in usable
        if set(_slot_allowed_families(r)) & {"array_partition", "array_reshape", "bind_storage", "resource", "dependence"}
        and str(r.get("selection_policy") or _slot_selection_policy(r)) != "avoid"
    ]
    unroll_rows = [
        r for r in loop_rows
        if "unroll" in set(_slot_allowed_families(r))
        and "unroll" not in set(r.get("forbidden_families") or _slot_forbidden_families(r))
    ]

    candidates: List[Tuple[float, Dict[str, Any]]] = []
    seen_primary_groups: set[Tuple[str, str]] = set()
    for primary in sorted(primary_rows, key=lambda r: (-_pipeline_rank(r), -float(r.get("selection_score") or 0.0), str(r.get("slot_id") or ""))):
        primary_key = (_slot_function_name(primary), _slot_group_key(primary))
        if primary_key in seen_primary_groups and not _strong_qor_row(primary):
            continue
        seen_primary_groups.add(primary_key)
        func = _slot_function_name(primary)
        access_arrays = _loop_access_arrays(primary)
        support_unroll = [
            r for r in unroll_rows
            if str(r.get("slot_id")) != str(primary.get("slot_id"))
            and _loop_support_score(primary, r) > 1.5
        ]
        support_unroll = sorted(
            support_unroll,
            key=lambda r: (-_loop_support_score(primary, r), -float(r.get("selection_score") or 0.0), str(r.get("slot_id") or "")),
        )[:2]
        support_memory = [
            r for r in memory_rows
            if _slot_function_name(r) == func
            and _memory_support_score(primary, r, access_arrays) > 1.0
        ]
        support_memory = sorted(
            support_memory,
            key=lambda r: (-_memory_support_score(primary, r, access_arrays), -float(r.get("selection_score") or 0.0), str(r.get("slot_id") or "")),
        )
        selected_memory: List[Dict[str, Any]] = []
        seen_vars: set[str] = set()
        for r in support_memory:
            var = _slot_allowed_variable(r)
            if var and var in seen_vars:
                continue
            if var:
                seen_vars.add(var)
            selected_memory.append(r)
            if len(selected_memory) >= 2:
                break

        required = [_bundle_slot_payload(primary, role="primary_loop", max_candidates=4)]
        optional = [_bundle_slot_payload(r, role="support_unroll", max_candidates=3) for r in support_unroll]
        optional += [_bundle_slot_payload(r, role="support_memory", max_candidates=3) for r in selected_memory]
        slot_ids = [str(primary.get("slot_id"))] + [str(r.get("slot_id")) for r in support_unroll + selected_memory]
        evidence_ids = sorted({
            str(eid)
            for r in [primary] + support_unroll + selected_memory
            for eid in (r.get("kg_evidence_ids") or [])
            if str(eid)
        })[:8]
        recommended_actions_full = _bundle_recommended_actions(primary, support_unroll, selected_memory)
        recommended_actions = [
            {
                key: action.get(key)
                for key in ("slot_id", "role")
                if action.get(key) not in (None, "", [], {})
            }
            for action in recommended_actions_full
        ]
        action_count = len(recommended_actions_full)
        score = (
            _pipeline_rank(primary)
            + 1.25 * len(support_unroll)
            + 2.75 * len(selected_memory)
            + 0.35 * action_count
            + 3.0 * float(bool(evidence_ids))
            + 2.0 * float(_strong_qor_row(primary))
        )
        if len(support_unroll) + len(selected_memory) == 0 and not _strong_qor_row(primary):
            score -= 2.0
        if selected_memory:
            score += 1.5
        bundle = {
            "bundle_id": f"MB_{len(candidates):02d}",
            "goal": "one_loop_centric_throughput_mechanism",
            "primary_function": func,
            "primary_slot_id": primary.get("slot_id"),
            "required_slots": required,
            "optional_slots": optional,
            "allowed_slot_ids": slot_ids,
            "recommended_actions": recommended_actions,
            "evidence_ids": evidence_ids,
            "score": round(score, 4),
            "guards": [
                "one_primary_loop_group",
                "memory_actions_must_support_primary_loop",
                "one_partition_or_reshape_per_variable",
            ],
        }
        candidates.append((score, bundle))

    candidates.sort(key=lambda x: (-x[0], str(x[1].get("bundle_id"))))
    out: List[Dict[str, Any]] = []
    seen_funcs: Dict[str, int] = {}
    for _, bundle in candidates:
        func = str(bundle.get("primary_function") or "")
        if seen_funcs.get(func, 0) >= 2:
            continue
        seen_funcs[func] = seen_funcs.get(func, 0) + 1
        bundle = dict(bundle)
        bundle["bundle_id"] = f"MB_{len(out):02d}"
        out.append(bundle)
        if len(out) >= max_bundles:
            break
    return out


def _pragma_factor(line: str) -> Optional[int]:
    m = re.search(r"\bfactor\s*=\s*([0-9]+)\b", str(line or ""), flags=re.I)
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def _static_array_extent(anchor: str) -> Optional[int]:
    m = re.search(r"\[([^\]]+)\]", str(anchor or ""))
    if not m:
        return None
    expr = m.group(1).strip()
    if not re.fullmatch(r"[0-9\s*]+", expr):
        return None
    vals = [int(x) for x in re.findall(r"\d+", expr)]
    if not vals:
        return None
    extent = 1
    for val in vals:
        extent *= val
    return extent


def _static_loop_tripcount(row: Dict[str, Any]) -> Optional[int]:
    lf = row.get("loop_features") or {}
    raw_value = lf.get("tripcount_value")
    if raw_value is None:
        raw_value = row.get("tripcount_value")
    if raw_value is not None:
        try:
            value = int(raw_value)
            if value > 0:
                return value
        except (TypeError, ValueError):
            pass
    ps = row.get("pragma_space") or {}
    expr = str((lf.get("tripcount_expr") or row.get("tripcount_expr") or ps.get("loop_tripcount_expr") or "")).strip()
    constant_expr = re.fullmatch(r"=?\s*([0-9]+)\s*", expr)
    if constant_expr:
        return int(constant_expr.group(1))
    anchor = str(row.get("anchor") or "")
    m = re.search(r"(?<!<)<(?!<)\s*([0-9]+)\b", anchor)
    if m:
        return int(m.group(1))
    return None


def _has_strong_memory_evidence(row: Dict[str, Any]) -> bool:
    diagnostic = row.get("diagnostic_evidence") or {}
    gate = diagnostic.get("criticality_gate") or {}
    if diagnostic.get("memory_port_supported") and not gate.get("hard_reject"):
        return True
    if bool(row.get("kg_positive_qor")) and float(row.get("kg_binding_confidence") or 0.0) >= 0.50:
        return True
    if str(row.get("protected_reason") or "").strip() and float(row.get("evidence_match_score") or 0.0) >= 4.0:
        return True
    return False


_DSE_ARRAY_FAMILIES = {
    "array_partition",
    "array_reshape",
    "bind_storage",
    "resource",
    "dependence",
    "interface",
}
_DSE_LOOP_FAMILIES = {"pipeline", "unroll", "loop_flatten", "loop_tripcount"}
_DSE_FUNCTION_FAMILIES = {"pipeline", "dataflow", "inline", "stream"}
_DSE_SAFE_FAMILIES = _DSE_ARRAY_FAMILIES | _DSE_LOOP_FAMILIES | _DSE_FUNCTION_FAMILIES | {"allocation", "latency", "bind_op"}
_DSE_PRAGMA_RE = re.compile(r"^\s*#\s*pragma\s+HLS\b", re.I)


def _pragma_arg(line: str, name: str) -> str:
    m = re.search(rf"\b{re.escape(name)}\s*=\s*([A-Za-z_]\w*)\b", str(line or ""), flags=re.I)
    return m.group(1) if m else ""


def _pragma_int_arg(line: str, name: str) -> Optional[int]:
    m = re.search(rf"\b{re.escape(name)}\s*=\s*([0-9]+)\b", str(line or ""), flags=re.I)
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def _tcl_target_arg(tail: str) -> str:
    """Return the final positional Tcl target without losing quoted paths."""
    text = str(tail or "").strip()
    try:
        toks = shlex.split(text, posix=True)
    except ValueError:
        toks = [
            token.strip('"{}')
            for token in re.findall(r'"[^"]*"|\{[^}]*\}|\S+', text)
        ]
    values_with_arg = {
        "-ii",
        "-factor",
        "-dim",
        "-type",
        "-variable",
        "-class",
        "-core",
        "-impl",
        "-latency",
        "-mode",
        "-bundle",
        "-port",
    }
    out = ""
    skip = False
    for tok in toks:
        low = tok.lower()
        if skip:
            skip = False
            continue
        if low in values_with_arg:
            skip = True
            continue
        if tok.startswith("-"):
            continue
        out = tok.strip('"{}')
    return out.strip()


def _last_tcl_target_arg(tail: str) -> str:
    target = _tcl_target_arg(tail).rstrip("/").rsplit("/", 1)[-1]
    return target if re.match(r"^[A-Za-z_]\w*$", target) else ""


def _tcl_directive_to_source_pragma(line: str) -> str:
    """Render an LLM-chosen Tcl directive as an equivalent source pragma."""
    s = re.sub(r"\s+", " ", str(line or "").strip())
    m = re.match(r"set_directive_([A-Za-z_][A-Za-z0-9_]*)\b(.*)$", s, flags=re.I)
    if not m:
        return s
    kind = m.group(1).lower()
    tail = m.group(2).strip()
    target = _last_tcl_target_arg(tail)
    ii_m = re.search(r"(?:^|\s)-II\s+(\d+)\b", tail, flags=re.I)
    factor_m = re.search(r"(?:^|\s)-factor\s+(\d+)\b", tail, flags=re.I)
    dim_m = re.search(r"(?:^|\s)-dim\s+(\d+)\b", tail, flags=re.I)
    type_m = re.search(r"(?:^|\s)-(?:type\s+)?(cyclic|block|complete)\b", tail, flags=re.I)
    variable_m = re.search(r"(?:^|\s)-variable\s+([A-Za-z_]\w*)\b", tail, flags=re.I)
    port_m = re.search(r"(?:^|\s)-port\s+([A-Za-z_]\w*)\b", tail, flags=re.I)
    core_m = re.search(r"(?:^|\s)-core\s+([A-Za-z0-9_]+)\b", tail, flags=re.I)
    storage_type_m = re.search(r"(?:^|\s)-type\s+([A-Za-z0-9_]+)\b", tail, flags=re.I)
    impl_m = re.search(r"(?:^|\s)-impl\s+([A-Za-z0-9_]+)\b", tail, flags=re.I)
    mode_m = re.search(r"(?:^|\s)-mode\s+([A-Za-z0-9_]+)\b", tail, flags=re.I)
    bundle_m = re.search(r"(?:^|\s)-bundle\s+([A-Za-z_]\w*)\b", tail, flags=re.I)
    if kind == "pipeline":
        return f"#pragma HLS PIPELINE II={ii_m.group(1)}" if ii_m else "#pragma HLS PIPELINE"
    if kind == "unroll":
        return f"#pragma HLS UNROLL factor={factor_m.group(1)}" if factor_m else "#pragma HLS UNROLL"
    if kind in {"array_partition", "array_reshape"} and target:
        directive = "ARRAY_PARTITION" if kind == "array_partition" else "ARRAY_RESHAPE"
        part_type = type_m.group(1).lower() if type_m else "cyclic"
        dim = dim_m.group(1) if dim_m else "1"
        if part_type == "complete":
            return f"#pragma HLS {directive} variable={target} complete dim={dim}"
        factor = factor_m.group(1) if factor_m else "2"
        return f"#pragma HLS {directive} variable={target} {part_type} factor={factor} dim={dim}"
    if kind == "dataflow":
        return "#pragma HLS DATAFLOW"
    if kind == "inline":
        return "#pragma HLS INLINE"
    if kind == "loop_flatten":
        return "#pragma HLS LOOP_FLATTEN"
    if kind == "dependence" and target:
        return f"#pragma HLS DEPENDENCE variable={target} inter false"
    if kind == "bind_storage" and (variable_m or target):
        variable = variable_m.group(1) if variable_m else target
        storage_type = storage_type_m.group(1) if storage_type_m else "ram_2p"
        impl = impl_m.group(1) if impl_m else "bram"
        return f"#pragma HLS BIND_STORAGE variable={variable} type={storage_type} impl={impl}"
    if kind == "resource" and (variable_m or target):
        variable = variable_m.group(1) if variable_m else target
        core = core_m.group(1) if core_m else "RAM_1P"
        return f"#pragma HLS RESOURCE variable={variable} core={core}"
    if kind == "interface" and (port_m or target):
        port = port_m.group(1) if port_m else target
        mode = mode_m.group(1) if mode_m else "ap_memory"
        bundle = f" bundle={bundle_m.group(1)}" if bundle_m else ""
        return f"#pragma HLS INTERFACE mode={mode} port={port}{bundle}"
    return s


def _slot_allowed_variable(slot: Dict[str, Any]) -> str:
    af = dict(slot.get("array_features") or {})
    for key in ("name",):
        val = str(af.get(key) or "").strip()
        if re.match(r"^[A-Za-z_]\w*$", val):
            return val
    ps = slot.get("pragma_space") or {}
    for key in ("allowed_variable", "variable", "array_name", "var_name", "target_var"):
        val = str(slot.get(key) or ps.get(key) or "").strip()
        if re.match(r"^[A-Za-z_]\w*$", val):
            return val
    for key in ("target", "canonical_target"):
        val = str(slot.get(key) or "").strip()
        if re.match(r"^[A-Za-z_]\w*$", val):
            return val
    return ""


def _slot_array_dim_choices(slot: Dict[str, Any]) -> List[int]:
    try:
        instance_dimension = int(slot.get("array_instance_dimension") or 0)
    except (TypeError, ValueError):
        instance_dimension = 0
    if instance_dimension > 0:
        return [instance_dimension]
    features = dict(slot.get("array_features") or {})
    dims = {
        dim
        for candidate in (slot.get("candidates") or slot.get("candidate_pragmas") or [])
        for dim in [_pragma_int_arg(str(candidate), "dim")]
        if dim is not None and 1 <= dim <= 8
    }
    try:
        rank = int(features.get("rank") or 0)
    except (TypeError, ValueError):
        rank = 0
    if rank <= 0:
        rank = len(features.get("dimensions") or [])
    if rank > 0:
        dims.update(range(1, min(rank, 8) + 1))
    return sorted(dims)


def _slot_preferred_array_dims(slot: Dict[str, Any]) -> List[int]:
    allowed = _slot_array_dim_choices(slot)
    preferred = []
    for value in (slot.get("array_features") or {}).get("preferred_partition_dims") or []:
        try:
            dim = int(value)
        except (TypeError, ValueError):
            continue
        if dim in allowed and dim not in preferred:
            preferred.append(dim)
    return preferred + [dim for dim in allowed if dim not in preferred]


def _slot_array_partition_type_choices(slot: Dict[str, Any]) -> List[str]:
    choices = {
        kind
        for candidate in (slot.get("candidates") or slot.get("candidate_pragmas") or [])
        for kind in re.findall(r"\b(cyclic|block|complete)\b", str(candidate), re.I)
    }
    normalized = {str(value).lower() for value in choices}
    normalized.update({"cyclic", "block"})
    return [
        value
        for value in ("cyclic", "block", "complete")
        if value in normalized
    ]


def _slot_allowed_families(slot: Dict[str, Any], *, bounded: bool = False) -> List[str]:
    raw_candidates = slot.get("candidates") or slot.get("candidate_pragmas") or []
    fams = {_family_from_text(x) for x in raw_candidates}
    fams = {x for x in fams if x}
    kind = _family_from_text(str(slot.get("kind") or ""))
    if kind:
        fams.add(kind)
    site = str(slot.get("site") or "").lower()
    has_array = bool(slot.get("array_features")) or site.startswith(("array_", "code_array"))
    has_loop = bool(slot.get("loop_features")) or "loop" in site
    is_function = site.startswith(("function_entry", "code_function_entry", "top_fallback"))
    if has_array:
        fams &= _DSE_ARRAY_FAMILIES
    elif has_loop:
        fams &= _DSE_LOOP_FAMILIES
    elif is_function:
        fams &= _DSE_FUNCTION_FAMILIES
    else:
        fams &= _DSE_SAFE_FAMILIES
    fams -= set(_slot_forbidden_families(slot))
    effective_state = slot.get("baseline_effective_state") or {}
    fams -= set(effective_state.get("dominated_families") or [])
    return sorted(fams)


def _slot_is_local_buffer_like(slot: Dict[str, Any]) -> bool:
    af = dict(slot.get("array_features") or {})
    scope = str(af.get("scope") or "").lower()
    if scope in {"param", "global"}:
        return False
    if scope == "local":
        return True
    site = str(slot.get("site") or "").lower()
    anchor = str(slot.get("anchor") or "").lower()
    if "param" in site or "global" in site:
        return False
    if site.startswith("code_array") and scope not in {"param", "global"}:
        return True
    return bool(re.search(r"\b(static\s+)?[a-z_][a-z0-9_:<>]*\s+[a-z_]\w*\s*\[", anchor, flags=re.I))


def _bundle_has_local_memory_support(rows: List[Dict[str, Any]]) -> bool:
    return any(_slot_is_local_buffer_like(row) or _has_strong_memory_evidence(row) for row in rows or [])


def _slot_relaxation_policy(
    slot: Dict[str, Any],
    *,
    bundle_role: str = "",
    local_memory_support: bool = False,
) -> Dict[str, Any]:
    """Mechanism-level parameter bounds for goal prompts.

    This is deliberately narrower than open DSE. It opens high-impact factors
    only on slots with local evidence: strong QoR, small/static tripcount, or
    local buffer support.
    """
    explicit_policy = slot.get("mechanism_relaxation_policy")
    if isinstance(explicit_policy, dict) and explicit_policy:
        return dict(explicit_policy)

    fams = set(_slot_allowed_families(slot, bounded=False))
    tags = set(slot.get("risk_tags") or _slot_risk_tags(slot))
    trip = _static_loop_tripcount(slot)
    trip_class = slot.get("tripcount_class") or _slot_tripcount_class(slot)
    source_bounded_surface = bool(slot.get("source_bounded_parameter_surface"))
    strong_qor = False if source_bounded_surface else _strong_qor_row(slot)
    diagnostic = slot.get("diagnostic_evidence") or {}
    diagnostic_gate = diagnostic.get("criticality_gate") or {}
    strong_target_diagnostic = bool(
        not diagnostic_gate.get("hard_reject")
        and (
            diagnostic.get("memory_port_supported")
            or diagnostic.get("memory_access_path_supported")
            or diagnostic.get("loop_schedule_supported")
            or diagnostic.get("loop_parallelism_supported")
        )
    )
    diagnostic_impact = _criticality_records_impact_ratio(
        [record for record in (diagnostic_gate.get("records") or []) if isinstance(record, dict)]
    ) or 0.0
    protected = bool(str(slot.get("protected_reason") or "").strip())
    source_surface_memory_support = bool(slot.get("source_surface_memory_support"))
    strong_evidence = strong_qor or strong_target_diagnostic or (
        protected
        and (
            float(slot.get("evidence_match_score") or 0.0) >= 4.0
            or float(slot.get("kg_evidence_match_score") or 0.0) >= 8.0
        )
    )
    if source_bounded_surface:
        strong_evidence = strong_target_diagnostic
    local_buffer = _slot_is_local_buffer_like(slot)
    strong_memory = (
        bool(
            not diagnostic_gate.get("hard_reject")
            and (
                diagnostic.get("memory_port_supported")
                or diagnostic.get("memory_access_path_supported")
                or source_surface_memory_support
            )
        )
        if source_bounded_surface
        else _has_strong_memory_evidence(slot)
    )
    extent = _static_array_extent(str(slot.get("anchor") or ""))
    small_array = extent is not None and extent <= 64
    medium_array = extent is not None and extent <= 256
    role = str(bundle_role or "").strip() or "standalone"
    has_support = bool(
        local_memory_support
        or local_buffer
        or strong_memory
        or source_surface_memory_support
        or diagnostic.get("memory_port_supported")
        or diagnostic.get("memory_access_path_supported")
    )

    max_unroll = 2
    full_unroll = False
    allow_ii1 = False
    min_pipeline_ii = 2
    max_pipeline_ii = 4
    array_max = 4
    complete_array = False
    level = "conservative"
    reasons: List[str] = []
    dominated_families = set((slot.get("baseline_effective_state") or {}).get("dominated_families") or [])
    if dominated_families:
        reasons.append("dominated_by_effective_baseline:" + ",".join(sorted(dominated_families)))

    if trip is not None:
        if trip <= 16:
            max_unroll = 16
            full_unroll = True
            allow_ii1 = True
            min_pipeline_ii = 1
            level = "relaxed"
            reasons.append("small_static_tripcount")
            if strong_evidence or has_support or role in {"primary_loop", "support_unroll"}:
                reasons.append("small_tripcount_high_confidence")
        elif trip <= 64:
            max_unroll = 4
            allow_ii1 = True
            min_pipeline_ii = 1
            reasons.append("medium_static_tripcount")
            if strong_evidence or has_support or role in {"primary_loop", "support_unroll"}:
                max_unroll = 8
                level = "relaxed"
                reasons.append("medium_tripcount_supported")
            if strong_evidence and has_support:
                max_unroll = 16
                reasons.append("strong_qor_with_local_memory_support")
        else:
            max_unroll = 2
            min_pipeline_ii = 2
            reasons.append("large_tripcount_guard")
            if diagnostic.get("loop_parallelism_supported") and strong_evidence:
                max_unroll = 4
                level = "limited_relaxed"
                reasons.append("large_material_loop_bounded_parallelism")
            if strong_evidence and has_support:
                max_unroll = 4
                allow_ii1 = True
                min_pipeline_ii = 1
                level = "limited_relaxed"
                reasons.append("large_tripcount_strong_supported")
    else:
        max_unroll = 2
        min_pipeline_ii = 2
        reasons.append("symbolic_or_unknown_tripcount_guard")
        if diagnostic.get("loop_parallelism_supported") and strong_evidence:
            max_unroll = 4
            level = "limited_relaxed"
            reasons.append("symbolic_material_loop_bounded_parallelism")
        if strong_evidence and has_support:
            max_unroll = 4
            allow_ii1 = True
            min_pipeline_ii = 1
            level = "limited_relaxed"
            reasons.append("symbolic_tripcount_strong_supported")

    if tags & {"outer_or_top_loop", "function_entry", "symbolic_tripcount"}:
        material_outer_cap = bool(
            diagnostic.get("loop_parallelism_supported")
            and diagnostic_impact >= 0.10
            and trip is not None
            and trip <= 128
        )
        max_unroll = min(max_unroll, 4 if material_outer_cap else 2)
        full_unroll = False
        reasons.append("unsafe_loop_scope_guard")
    if "memory_bound_loop" in tags and not has_support:
        allow_ii1 = False
        min_pipeline_ii = max(min_pipeline_ii, 2)
        reasons.append("memory_bound_requires_support")
    if "symbolic_or_large_compute_pipeline" in tags and not (strong_evidence and has_support):
        allow_ii1 = False
        min_pipeline_ii = max(min_pipeline_ii, 2)
        reasons.append("symbolic_or_large_pipeline_guard")

    bounded_parallelism = slot.get("source_bounded_parallelism_support") or {}
    bounded_parallelism_max = int(bounded_parallelism.get("max_factor") or 0)
    if source_bounded_surface and bounded_parallelism_max >= 8:
        max_unroll = max(max_unroll, min(16, bounded_parallelism_max))
        level = "relaxed"
        reasons.append("static_leaf_loop_with_compatible_banking_extent")

    if local_buffer or strong_memory or small_array:
        array_max = 8
        complete_array = _bounded_allow_complete_array(slot)
        reasons.append("local_or_small_memory_slot")
        if source_surface_memory_support:
            reasons.append("source_bound_accessed_memory_support")
    if local_buffer and small_array:
        array_max = 16
        complete_array = True
        level = "relaxed"
        reasons.append("small_local_buffer")
    elif (local_buffer and medium_array and strong_memory) or (local_buffer and small_array and strong_evidence):
        array_max = 16
        level = "relaxed"
        reasons.append("local_buffer_high_bandwidth")
    bounded_banking_max = int(slot.get("source_bounded_banking_max_factor") or 0)
    if source_bounded_surface and bounded_banking_max >= 8:
        array_max = max(array_max, min(16, bounded_banking_max))
        level = "relaxed"
        reasons.append("static_array_extent_supports_bounded_banking")
    if not (local_buffer or strong_memory):
        complete_array = False

    explicit_pipeline_ii1 = any(
        _family_from_text(str(candidate)) == "pipeline"
        and (_pragma_int_arg(str(candidate), "II") in {None, 1})
        for candidate in (slot.get("candidates") or slot.get("candidate_pragmas") or [])
    )
    baseline_pipeline = (slot.get("baseline_effective_state") or {}).get("pipeline") or {}
    pipeline_ii1_probe_only = bool(
        explicit_pipeline_ii1
        and baseline_pipeline.get("pipelined") is False
        and diagnostic.get("loop_schedule_supported")
        and not diagnostic_gate.get("hard_reject")
    )
    if pipeline_ii1_probe_only:
        allow_ii1 = True
        reasons.append("report_confirmed_unpipelined_compile_risk_probe")
    if allow_ii1:
        min_pipeline_ii = 1
    if baseline_pipeline.get("explicit_ii_retuning_allowed"):
        allow_ii1 = False
        min_pipeline_ii = max(min_pipeline_ii, 2)
        reasons.append("material_auto_pipeline_explicit_ii_retuning")
    if source_bounded_surface:
        max_pipeline_ii = 64
    pipeline_ii_choices = [
        ii
        for ii in ((1, 2, 4, 8, 16, 32, 64) if source_bounded_surface else (1, 2, 4))
        if min_pipeline_ii <= ii <= max_pipeline_ii
    ]
    if "pipeline" not in fams:
        pipeline_ii_choices = []
    if "unroll" not in fams:
        max_unroll = 0
        full_unroll = False
    if not (fams & {"array_partition", "array_reshape"}):
        array_max = 0
        complete_array = False
    if trip is not None:
        nested_loop_count = _as_positive_int(
            (slot.get("loop_features") or {}).get("nested_loop_count")
        ) or 0
        descendant_expansion = slot.get("descendant_expansion") or {}
        descendant_bound = _as_positive_int(
            descendant_expansion.get("implicit_full_expansion_upper_bound")
        )
        bounded_factor16 = bool(
            source_bounded_surface
            and 1 < trip <= 16
            and (
                nested_loop_count == 0
                or (
                    descendant_expansion.get("statically_bounded")
                    and descendant_bound is not None
                    and 16 * descendant_bound <= 256
                )
            )
        )
        if bounded_factor16:
            # A factor above the static tripcount is still bounded by the leaf
            # loop extent. Keep factor=16 distinct from parent-loop PIPELINE,
            # whose implicit descendant expansion is handled separately.
            max_unroll = max(max_unroll, 16)
            full_unroll = True
            reasons.append("static_leaf_factor16_bounded_by_tripcount")
        else:
            max_unroll = min(max_unroll, trip)
        if trip <= 1:
            max_unroll = 0
            full_unroll = False

    heavy_share = float((slot.get("loop_features") or {}).get("kg_static_work_share") or 0.0)
    if heavy_share >= 0.25 and "unroll" in fams and trip is not None and trip > 1:
        # A loop carrying most of the static loop work (evidence-graph program
        # layer) may unroll further, within the same replication budget as the
        # factor-16 leaf rule above: factor x iterations nested below <= 256.
        inner = _as_positive_int((slot.get("loop_features") or {}).get("kg_inner_iterations")) or 1
        bound = min(16, trip, 256 // inner)
        widened = 1
        while widened * 2 <= bound:
            widened *= 2
        if widened > max_unroll:
            max_unroll = widened
            reasons.append("kg_heavy_loop_bounded_parallelism")
    # A value that a verified design point of this kernel uses on this slot,
    # inside a complete configuration that synthesized, stays legal
    # (kg_witness.annotate_witness_slots).  No QoR is consulted.
    for value in (slot.get("kg_witness") or {}).get("values") or []:
        family, params = str(value.get("family") or ""), dict(value.get("params") or {})
        if params.get("off"):
            continue
        if family == "unroll" and "unroll" in fams:
            factor = _as_positive_int(params.get("factor"))
            if factor and factor > max_unroll:
                max_unroll = factor
                reasons.append("kg_verified_witness_value")
            elif not factor and not full_unroll:
                full_unroll = True
                reasons.append("kg_verified_witness_value")
        elif family == "pipeline" and "pipeline" in fams:
            ii = _as_positive_int(params.get("ii")) or 1
            if ii not in pipeline_ii_choices:
                pipeline_ii_choices = sorted(set(pipeline_ii_choices) | {ii})
                min_pipeline_ii, max_pipeline_ii = pipeline_ii_choices[0], max(max_pipeline_ii, ii)
                reasons.append("kg_verified_witness_value")
        elif family in {"array_partition", "array_reshape"} and fams & {"array_partition", "array_reshape"}:
            factor = _as_positive_int(params.get("factor"))
            if str(params.get("type") or "") == "complete":
                if not complete_array:
                    complete_array = True
                    reasons.append("kg_verified_witness_value")
            elif factor and factor > array_max:
                array_max = factor
                reasons.append("kg_verified_witness_value")
    return {
        "level": level,
        "bundle_role": role,
        "tripcount_class": trip_class,
        "strong_qor": strong_qor,
        "strong_evidence": strong_evidence,
        "local_buffer": local_buffer,
        "local_memory_support": bool(local_memory_support),
        "max_unroll_factor": max_unroll,
        "full_unroll_allowed": full_unroll,
        "pipeline_ii_choices": pipeline_ii_choices,
        "min_pipeline_ii": min_pipeline_ii if pipeline_ii_choices else None,
        "max_pipeline_ii": max_pipeline_ii if pipeline_ii_choices else None,
        "allow_pipeline_ii1": bool(1 in pipeline_ii_choices),
        "pipeline_ii1_probe_only": pipeline_ii1_probe_only,
        "array_partition_max_factor": array_max,
        "complete_array_partition_allowed": complete_array,
        "array_dimension_choices": _slot_array_dim_choices(slot),
        "preferred_array_dimensions": _slot_preferred_array_dims(slot),
        "array_partition_type_choices": (
            list(dict.fromkeys(
                _slot_array_partition_type_choices(slot)
                + (["complete"] if complete_array else [])
            ))
            if fams & {"array_partition", "array_reshape"}
            else []
        ),
        "reasons": sorted(set(reasons)),
    }


def _slot_legal_candidate_pragmas(slot: Dict[str, Any], cands: List[str]) -> List[str]:
    out: List[str] = []
    for cand in cands or []:
        line = str(cand or "").strip()
        if not line:
            continue
        clean = _sanitize_dse_pragma_for_slot(
            line,
            slot,
            bounded=False,
            mechanism_relaxation=True,
        )
        if clean and clean not in out:
            out.append(clean)
    return out


def _slot_relaxation_examples(slot: Dict[str, Any], policy: Dict[str, Any], cands: List[str]) -> List[str]:
    fams = set(_slot_allowed_families(slot, bounded=False))
    out: List[str] = []

    def add(line: str) -> None:
        if line and line not in out:
            out.append(line)

    for line in _slot_legal_candidate_pragmas(slot, cands):
        add(line)

    if "pipeline" in fams:
        for ii in policy.get("pipeline_ii_choices") or []:
            add(f"#pragma HLS PIPELINE II={int(ii)}")
        if policy.get("allow_pipeline_ii1"):
            add("#pragma HLS PIPELINE")

    max_unroll = int(policy.get("max_unroll_factor") or 0)
    if "unroll" in fams and max_unroll > 0:
        for factor in (2, 4, 8, 16):
            if factor <= max_unroll:
                add(f"#pragma HLS UNROLL factor={factor}")
        if policy.get("full_unroll_allowed"):
            add("#pragma HLS UNROLL")

    var = _slot_allowed_variable(slot)
    array_max = int(policy.get("array_partition_max_factor") or 0)
    if var and array_max > 0:
        array_examples: List[str] = []
        dims = _slot_preferred_array_dims(slot) or [1]
        for fam, directive in (("array_partition", "ARRAY_PARTITION"), ("array_reshape", "ARRAY_RESHAPE")):
            if fam not in fams:
                continue
            for dim in dims:
                for factor in (2, 4, 8, 16):
                    if factor <= array_max:
                        line = f"#pragma HLS {directive} variable={var} cyclic factor={factor} dim={dim}"
                        if line not in array_examples:
                            array_examples.append(line)
                if policy.get("complete_array_partition_allowed"):
                    line = f"#pragma HLS {directive} variable={var} complete dim={dim}"
                    if line not in array_examples:
                        array_examples.append(line)
        if array_examples:
            out = array_examples + [line for line in out if line not in array_examples]

    return out[:10]


def _baseline_summary_number(summary: str, key: str) -> Optional[float]:
    match = re.search(rf"\b{re.escape(key)}\s*=\s*([0-9]+(?:\.[0-9]+)?)", str(summary or ""), flags=re.I)
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def _critical_seed_scale_profile(rows: List[Dict[str, Any]], baseline_summary: str = "") -> Dict[str, Any]:
    latency = _baseline_summary_number(baseline_summary, "latency_min")
    lut = _baseline_summary_number(baseline_summary, "lut")
    ff = _baseline_summary_number(baseline_summary, "ff")
    dsp = _baseline_summary_number(baseline_summary, "dsp")
    usable_slots = len([r for r in rows if r.get("slot_id")])

    scale = "small"
    if (
        (latency is not None and latency >= 50000)
        or (lut is not None and lut >= 150000)
        or (ff is not None and ff >= 200000)
        or (dsp is not None and dsp >= 512 and latency is not None and latency >= 10000)
    ):
        scale = "large"
    elif (
        (latency is not None and latency >= 10000)
        or (lut is not None and lut >= 50000)
        or (ff is not None and ff >= 80000)
        or (dsp is not None and dsp >= 256 and latency is not None and latency >= 5000)
        or usable_slots >= 36
    ):
        scale = "medium"

    if scale == "large":
        return {
            "scale": scale,
            "baseline_latency_min": latency,
            "baseline_lut": lut,
            "baseline_ff": ff,
            "baseline_dsp": dsp,
            "usable_slot_count": usable_slots,
            "risk_policy": "large_kernel_causal_evidence_only",
        }
    if scale == "medium":
        return {
            "scale": scale,
            "baseline_latency_min": latency,
            "baseline_lut": lut,
            "baseline_ff": ff,
            "baseline_dsp": dsp,
            "usable_slot_count": usable_slots,
            "risk_policy": "medium_kernel_causal_evidence_only",
        }
    return {
        "scale": scale,
        "baseline_latency_min": latency,
        "baseline_lut": lut,
        "baseline_ff": ff,
        "baseline_dsp": dsp,
        "usable_slot_count": usable_slots,
        "risk_policy": "small_kernel_causal_evidence_only",
    }


def _causal_slot_payload(row: Dict[str, Any], *, role: str, reason: str) -> Dict[str, Any]:
    """Describe a report-aligned action without prescribing its pragma parameters."""

    payload: Dict[str, Any] = {
        "slot_id": row.get("slot_id"),
        "role": role,
        "function_group": _slot_function_name(row),
        "slot_group_key": _slot_group_key(row),
        "location": row.get("location"),
        "kind": row.get("kind"),
        "preferred_families": _slot_allowed_families(row),
        "reason": reason,
    }
    allowed_var = _slot_allowed_variable(row)
    if allowed_var:
        payload["allowed_variable"] = allowed_var
    return payload


def _build_diagnostic_memory_closure_seed(
    rows: List[Dict[str, Any]],
    scale_profile: Dict[str, Any],
) -> Dict[str, Any]:
    """Build a report-scoped compute-memory mechanism without count quotas."""

    def matching_items(row: Dict[str, Any], item_types: set[str]) -> List[Dict[str, Any]]:
        diagnostic = row.get("diagnostic_evidence") or {}
        return [
            item
            for item in diagnostic.get("items") or []
            if isinstance(item, dict) and str(item.get("type") or "") in item_types
        ]

    def item_key(row: Dict[str, Any], item: Dict[str, Any]) -> Tuple[str, str, str, int]:
        try:
            operation_line = int(item.get("operation_line") or 0)
        except (TypeError, ValueError):
            operation_line = 0
        return (
            _slot_function_name(row),
            str(item.get("array") or "").lower(),
            str(item.get("loop_uid") or ""),
            operation_line,
        )

    usable = [
        row
        for row in rows
        if row.get("slot_id")
        and _prompt_candidate_pragmas(row, _row_raw_pragmas(row))
        and str(row.get("selection_policy") or _slot_selection_policy(row)) != "avoid"
    ]
    memory_by_key: Dict[Tuple[str, str, str, int], List[Dict[str, Any]]] = {}
    path_by_key: Dict[Tuple[str, str, str, int], List[Dict[str, Any]]] = {}
    for row in usable:
        diagnostic = row.get("diagnostic_evidence") or {}
        if diagnostic.get("memory_port_supported"):
            for item in matching_items(row, {"slot_memory_port_match"}):
                memory_by_key.setdefault(item_key(row, item), []).append(row)
        if diagnostic.get("memory_access_path_supported"):
            for item in matching_items(
                row,
                {"slot_is_reported_memory_limited_loop", "slot_contains_reported_memory_operation"},
            ):
                path_by_key.setdefault(item_key(row, item), []).append(row)

    closures: List[Tuple[float, Tuple[str, str, str, int], Dict[str, Any], Dict[str, Any], float]] = []
    for key, memory_rows in memory_by_key.items():
        path_rows = path_by_key.get(key) or []
        if not path_rows:
            continue
        memory = max(
            memory_rows,
            key=lambda row: (
                float(str(row.get("slot_source") or "") == "diagnostic_report"),
                float(row.get("selection_score") or 0.0),
                float(row.get("slot_score") or 0.0),
            ),
        )
        schedule_rows = [
            row
            for row in path_rows
            if "pipeline" in set(_slot_allowed_families(row))
            and "pipeline" not in set(row.get("forbidden_families") or _slot_forbidden_families(row))
        ]
        if not schedule_rows:
            continue
        schedule = max(
            schedule_rows,
            key=lambda row: (
                int((row.get("loop_features") or {}).get("depth") or 0),
                float(row.get("selection_score") or 0.0),
                float(row.get("slot_score") or 0.0),
            ),
        )
        gate = (memory.get("diagnostic_evidence") or {}).get("criticality_gate") or {}
        closure_impact = _criticality_records_impact_ratio(
            [
                record
                for row in (memory_rows + path_rows)
                for record in (
                    ((row.get("diagnostic_evidence") or {}).get("criticality_gate") or {}).get("records")
                    or []
                )
                if isinstance(record, dict)
            ]
        ) or 0.0
        score = (
            100.0 * float(str(gate.get("status") or "") == "MATERIAL")
            + 10.0 * closure_impact
            + float(memory.get("selection_score") or 0.0)
            + float(schedule.get("selection_score") or 0.0)
        )
        closures.append((score, key, schedule, memory, closure_impact))

    if not closures:
        return {}
    _, key, schedule, memory, closure_impact = max(closures, key=lambda item: item[0])
    schedule_action = _causal_slot_payload(
        schedule,
        role="diagnostic_compute_schedule",
        reason="schedule the innermost legal loop that contains the report-named memory operation",
    )
    memory_action = _causal_slot_payload(
        memory,
        role="diagnostic_memory_support",
        reason="bank the exact source array matched to the report-named memory-port limiter",
    )
    for action in (schedule_action, memory_action):
        action["selection_tier"] = "causal_core"
        action["optional"] = False

    profile = dict(scale_profile)
    profile.update({
        "risk_policy": "diagnostic_causal_closure",
        "mechanism_family": "compute_memory",
        "task_specific_rule": False,
    })
    selected = [schedule_action, memory_action]
    return {
        "intent": (
            "G1 diagnostic causal closure: pair the innermost legal schedule action containing the "
            "reported access with the exact report-matched source-array bandwidth action."
        ),
        "mechanism_family": "compute_memory",
        "selection_policy": (
            "use report scope, source-operation containment, and top-latency impact as mechanism evidence; "
            "choose legal actions and parameters independently from slot_candidates"
        ),
        "scale_profile": profile,
        "source_loop_impact_ratio": round(float(closure_impact), 6),
        "selected_slot_ids_priority_order": [action.get("slot_id") for action in selected],
        "core_slot_ids_priority_order": [action.get("slot_id") for action in selected],
        "core_actions": selected,
        "pipeline_actions": [schedule_action],
        "support_memory_actions": [memory_action],
        "guardrails": [
            "Do not transfer achieved II or other loop metrics from the reported parent loop to the contained child loop.",
            "The schedule action is valid only as part of the same report-matched compute-memory hypothesis.",
            "The closure identifies causal roles, not required fills or preferred parameter values.",
            "Choose every action and parameter from the corresponding slot-local mechanism_relaxation_policy.",
            "Do not add sibling loops or unrelated arrays to enlarge the candidate.",
        ],
    }


def _bounded_allow_complete_array(slot: Dict[str, Any]) -> bool:
    scope = str(((slot.get("array_features") or {}).get("scope") or "")).lower()
    if scope in {"global", "global_visible"}:
        return False
    extent = _static_array_extent(str(slot.get("anchor") or ""))
    if extent is None or extent > 64:
        return False
    return scope in {"local", "param"} or _has_strong_memory_evidence(slot)


def _dse_slot_space(
    slot: Dict[str, Any],
    *,
    bounded: bool = False,
    mechanism_relaxation: bool = False,
    bundle_role: str = "",
    local_memory_support: bool = False,
) -> Dict[str, Any]:
    constraints = _slot_constraints_summary(slot)
    space: Dict[str, Any] = {
        "allowed_families": _slot_allowed_families(slot, bounded=bounded),
        "candidate_pragmas_are_examples": True,
        "risk_tags": constraints["risk_tags"],
        "forbidden_families": constraints["forbidden_families"],
        "selection_policy": constraints["selection_policy"],
        "tripcount_class": constraints["tripcount_class"],
    }
    var = _slot_allowed_variable(slot)
    if var:
        space["allowed_variable"] = var
    lf = dict(slot.get("loop_features") or {})
    if lf:
        space["loop_tripcount_expr"] = lf.get("tripcount_expr")
        space["loop_role"] = lf.get("role")
    af = dict(slot.get("array_features") or {})
    if af:
        space["array_scope"] = af.get("scope")
        dim_choices = _slot_array_dim_choices(slot)
        if dim_choices:
            space["array_dim_choices"] = dim_choices
        preferred_dims = _slot_preferred_array_dims(slot)
        if preferred_dims:
            space["preferred_partition_dims"] = preferred_dims
        if af.get("diagnostic_access_indices"):
            space["diagnostic_access_indices"] = af.get("diagnostic_access_indices")
    return space


def _sanitize_dse_pragma_for_slot(
    line: str,
    slot: Dict[str, Any],
    *,
    bounded: bool = False,
    mechanism_relaxation: bool = False,
    direct_observed_parameter: bool = False,
) -> Optional[str]:
    ln = re.sub(r"\s+", " ", str(line or "").strip())
    if re.match(r"^set_directive_", ln, flags=re.I):
        ln = _tcl_directive_to_source_pragma(ln)
    if not ln or not _DSE_PRAGMA_RE.match(ln):
        return None
    if any(tok in ln for tok in ("`", "{", "}", ";")):
        return None
    fam = _pragma_family(ln)
    allowed = set(_slot_allowed_families(slot, bounded=bounded))
    if fam not in allowed:
        return None
    mechanism_policy = _slot_relaxation_policy(slot)
    observed = {
        re.sub(r"\s+", " ", str(value or "").strip()).lower()
        for value in mechanism_policy.get("direct_qor_observed_pragmas") or []
    }
    direct_observed_parameter = ln.lower() in observed

    if fam == "interface":
        allowed_port = _slot_allowed_variable(slot)
        got_port = _pragma_arg(ln, "port")
        if not allowed_port or got_port != allowed_port:
            return None
        mode = _pragma_arg(ln, "mode").lower()
        allowed_modes = {
            "ap_none",
            "ap_vld",
            "ap_ack",
            "ap_hs",
            "ap_ovld",
            "ap_memory",
            "bram",
            "axis",
            "s_axilite",
            "m_axi",
            "ap_fifo",
        }
        if not mode or mode not in allowed_modes:
            return None
        bundle = _pragma_arg(ln, "bundle")
        if "bundle=" in ln.lower() and not bundle:
            return None

    elif fam in _DSE_ARRAY_FAMILIES:
        allowed_var = _slot_allowed_variable(slot)
        got_var = _pragma_arg(ln, "variable")
        if not allowed_var or got_var != allowed_var:
            return None
        dim = _pragma_int_arg(ln, "dim")
        if dim is not None and not (1 <= dim <= 8):
            return None
        dim_choices = _slot_array_dim_choices(slot)
        if dim is not None and dim_choices and dim not in dim_choices:
            return None
        factor = _pragma_int_arg(ln, "factor")
        if factor is not None and not (2 <= factor <= 64):
            return None
        max_factor = int(mechanism_policy.get("array_partition_max_factor") or 0)
        if factor is not None and (max_factor <= 0 or factor > max_factor):
            return None
        has_complete = bool(re.search(r"\bcomplete\b", ln, flags=re.I))
        if has_complete and not mechanism_policy.get("complete_array_partition_allowed"):
            return None
        if fam in {"array_partition", "array_reshape"}:
            words = set(re.findall(r"\b(cyclic|block|complete)\b", ln, flags=re.I))
            if words and not {w.lower() for w in words} <= {"cyclic", "block", "complete"}:
                return None

    elif fam == "pipeline":
        ii = _pragma_int_arg(ln, "II")
        if ii is not None and not (1 <= ii <= 64):
            return None
        choices = [int(x) for x in (mechanism_policy.get("pipeline_ii_choices") or [])]
        effective_ii = ii if ii is not None else 1
        if not choices or effective_ii not in choices:
            return None
    elif fam == "unroll":
        factor = _pragma_int_arg(ln, "factor")
        if factor is not None and not (2 <= factor <= 64):
            return None
        tripcount = _static_loop_tripcount(slot)
        if tripcount is not None:
            if tripcount <= 1:
                return None
            bounded_by_envelope = bool(
                factor is not None
                and tripcount <= 16
                and int(mechanism_policy.get("max_unroll_factor") or 0) >= factor
                and (
                    mechanism_policy.get("full_unroll_allowed")
                    or "static_leaf_factor16_bounded_by_tripcount"
                    in set(mechanism_policy.get("reasons") or [])
                )
            )
            if (
                factor is not None
                and factor > tripcount
                and True
                and not bounded_by_envelope
            ):
                return None
        max_factor = int(mechanism_policy.get("max_unroll_factor") or 0)
        if factor is None:
            if not mechanism_policy.get("full_unroll_allowed"):
                return None
        elif max_factor <= 0 or factor > max_factor:
            return None
    elif fam in {"loop_tripcount", "latency"}:
        for arg in ("min", "max", "avg"):
            val = _pragma_int_arg(ln, arg)
            if val is not None and val < 0:
                return None

    return ln


def sanitize_fills_dse_decided(
    fills: Dict[str, Any],
    *,
    allowed_slot_ids: List[str],
    slot_rows: List[Dict[str, Any]],
    max_total_pragmas: int,
    bounded: bool = False,
    mechanism_relaxation: bool = False,
) -> Dict[str, str]:
    """Accept LLM-decided pragma parameters while preserving slot legality."""
    allowed_set = set(allowed_slot_ids)
    slot_by_id = {str(s.get("slot_id") or "").strip(): s for s in slot_rows or []}
    best_equiv: Dict[Tuple[str, str, str], Dict[str, Any]] = {}

    pending: List[Tuple[float, int, str, Dict[str, Any], str, str]] = []
    order = 0
    for k, v in (fills or {}).items():
        sid = str(k).strip()
        slot = slot_by_id.get(sid)
        if sid not in allowed_set or slot is None or v is None:
            continue
        seen_local = set()
        for ln in _pragma_lines_from_value(v):
            clean = _sanitize_dse_pragma_for_slot(
                ln,
                slot,
                bounded=bounded,
                mechanism_relaxation=True,
            )
            if not clean:
                continue
            fam = _pragma_family(clean)
            use_slot = slot
            use_sid = sid
            local_key = (use_sid, clean.lower())
            if local_key in seen_local:
                continue
            seen_local.add(local_key)
            pending.append((0.0, order, use_sid, use_slot, fam, clean))
            order += 1

    out: Dict[str, str] = {}
    total = 0
    family_counts: Dict[str, int] = {}
    function_family_counts: Dict[Tuple[str, str], int] = {}
    function_symbolic_pipeline_counts: Dict[str, int] = {}
    seen_location_family: set[Tuple[str, str]] = set()
    seen_by_slot: Dict[str, set[str]] = {}
    for _priority, _order, sid, slot, fam, clean in pending:
        func = _slot_function_name(slot)
        loc = str(slot.get("location") or "").strip()
        if max_total_pragmas > 0 and total >= max_total_pragmas:
            break
        seen = seen_by_slot.setdefault(sid, set())
        key = clean.lower()
        if key in seen:
            continue
        seen.add(key)
        if max_total_pragmas > 0 and total + 1 > max_total_pragmas:
            break
        out[sid] = out.get(sid, "") + clean + "\n"
        total += 1
        family_counts[fam] = family_counts.get(fam, 0) + 1
        function_family_counts[(func, fam)] = function_family_counts.get((func, fam), 0) + 1
        seen_location_family.add((loc, fam))
    return out


def propose_template_fills_loose(
    client: OllamaClient,
    llm_model: str,
    *,
    kernel_id: str,
    top_func: str,
    baseline_summary: str,
    evidence: str,
    kb_label: str,
    query_mode: str,
    retrieval_mode: str,
    validate_mode: str,
    slots: List[Dict[str, Any]],
    baseline_diagnostics: Optional[Dict[str, Any]] = None,
    template_views: Optional[List[Dict[str, str]]] = None,
    max_total_pragmas: int = 8,
    temperature: float = 0.35,
    seed: Optional[int] = None,
    response_format: Optional[Any] = None,
    llm_output_policy: str = "strict",
    selection_policy: str = "evidence_driven",
    slot_ablation_mode: str = "off",
    prompt_ablation_mode: str = "off",
    action_surface_mode: str = "",
    llm_num_predict: int = 0,
    enable_llm_repair: bool = False,
) -> Tuple[Dict[str, str], str, str, str]:
    """A permissive but evidence-grounded pragma-fill prompt kept separate from plan_llm.py.

    The output contract remains identical to propose_template_fills:
    {"fills": {"DP_0000": "#pragma HLS ...\n"}, "rationale": "..."}.
    """

    policy = str(selection_policy or "").strip().lower()
    slot_ablation_mode = str(slot_ablation_mode or "off").strip().lower()
    prompt_ablation_mode = str(prompt_ablation_mode or "off").strip().lower()
    action_surface_mode = str(action_surface_mode or prompt_ablation_mode).strip().lower()
    goal_prompt = True
    aggressive_v2 = False
    bounded_dse = False
    dse_policy = False
    typed_wide_policy = False
    open_family_policy = True
    wide_policy = typed_wide_policy
    candidate_limit = 6
    recommended_limit = 18
    priority_limit = 30
    protected_seed_limit = 24
    semantic_seed_limit = 16
    family_backup_per_kind = 2

    full_diagnostics = baseline_diagnostics or {}
    slot_candidates: Dict[str, List[str]] = {}
    slot_desc: List[Dict[str, Any]] = []
    kind_priority = {
        "pipeline": 0,
        "unroll": 1,
        "loop_flatten": 2,
        "array_partition": 3,
        "array_reshape": 4,
        "bind_storage": 5,
        "resource": 6,
        "interface": 7,
        "dependence": 8,
        "inline": 9,
        "dataflow": 10,
    }
    evidence_directives = _extract_evidence_directives(evidence)
    evidence_cards = extract_evidence_cards(evidence)
    freeze_action_space_evidence = True
    action_space_evidence_directives = (
        []
    )
    action_space_evidence_cards = (
        []
    )
    same_target_dse_cards: List[Dict[str, Any]] = [
        card
        for card in evidence_cards
        if str(card.get("evidence_role") or "")
        == "same_task_environment_matched_positive"
        and bool((card.get("qor_reliability") or {}).get("eligible_positive_prior"))
        and str((card.get("source_qor") or {}).get("polarity") or "") == "positive"
    ]
    for s in slots:
        sid = str(s.get("slot_id", "")).strip()
        if not sid:
            continue
        cands = [str(x).strip() for x in (s.get("candidates", []) or []) if str(x).strip()]
        slot_candidates[sid] = cands
        row = {
            "slot_id": sid,
            "current_kernel_id": kernel_id,
            "file_rel": str(s.get("file_rel", "")).strip(),
            "insert_before_line": s.get("insert_before_line"),
            "location": str(s.get("location", "")).strip(),
            "target": str(s.get("target", "")).strip(),
            "canonical_target": str(s.get("canonical_target", "")).strip(),
            "location_aliases": list(s.get("location_aliases", []) or [])[:10],
            "loop_label": str(s.get("loop_label", "")).strip(),
            "loop_uid": str(s.get("loop_uid", "")).strip(),
            "function": str(s.get("function", "")).strip(),
            "normalized_function": str(s.get("normalized_function", "")).strip(),
            "function_aliases": list(s.get("function_aliases") or [])[:6],
            "source_loop_identity": dict(s.get("source_loop_identity") or {}),
            "caller_functions": list(s.get("caller_functions") or [])[:8],
            "ancestor_functions": list(s.get("ancestor_functions") or [])[:12],
            "kind": str(s.get("kind", "")).strip(),
            "site": str(s.get("site", "")).strip(),
            "anchor": str(s.get("anchor", "")).strip()[:240],
            "candidates": cands[:candidate_limit],
            "candidate_targets": list(s.get("candidate_targets", []) or [])[:10],
            "frequency": int(s.get("freq", 1)),
            "slot_score": round(float(s.get("score", 0.0)), 3),
            "risk": str(s.get("risk", "")).strip(),
            "evidence_sources": list(s.get("evidence_sources", []) or [])[:6],
            "slot_source": str(s.get("slot_source", "")).strip(),
            "slot_confidence": float(s.get("slot_confidence") or 0.0),
            "loop_features": dict(s.get("loop_features", {}) or {}),
            "array_features": dict(s.get("array_features", {}) or {}),
            "physical_slot_id": str(s.get("physical_slot_id") or ""),
            "array_instance_dimension": s.get("array_instance_dimension"),
            "diagnostic_memory_targets": list(s.get("diagnostic_memory_targets") or [])[:4],
            "source_transform_preflight": list(
                s.get("source_transform_preflight") or []
            )[:4],
        }
        if s.get("kg_witness"):
            # Verified values of the target kernel's own design points (kg_witness).
            row["kg_witness"] = dict(s["kg_witness"])
        row["evidence_match_score"] = round(
            _slot_evidence_score(row, action_space_evidence_directives), 3
        )
        row["baseline_effective_state"] = _slot_effective_baseline_state(row, baseline_diagnostics)
        s["baseline_effective_state"] = row["baseline_effective_state"]
        row["diagnostic_evidence"] = _slot_diagnostic_evidence(row, baseline_diagnostics)
        kg_binding = _stronger_binding(
            _stronger_binding(
                _kg_card_slot_binding(row, action_space_evidence_cards),
                _kg_neighbor_slot_binding(row, action_space_evidence_cards),
            ),
            _kg_semantic_qor_slot_binding(row, action_space_evidence_cards),
        )
        target_gate = _target_side_qor_gate(row, kg_binding, action_space_evidence_cards)
        criticality_gate = dict((row.get("diagnostic_evidence") or {}).get("criticality_gate") or {})
        if target_gate.get("status") == "direct_or_validated_target_evidence" and target_gate.get("eligible_positive_qor"):
            criticality_gate.update({
                "status": "MATERIAL_BY_DIRECT_TARGET_QOR",
                "hard_reject": False,
                "reason": "direct_or_validated_target_qor_override",
            })
            row["diagnostic_evidence"]["criticality_gate"] = criticality_gate
            target_gate["criticality_gate"] = criticality_gate
        s["diagnostic_evidence"] = row["diagnostic_evidence"]
        s["criticality_gate"] = criticality_gate
        kg_binding["source_positive_qor"] = bool(kg_binding.get("positive_qor"))
        kg_binding["positive_qor"] = target_gate["eligible_positive_qor"]
        row["kg_evidence_match_score"] = round(float(kg_binding.get("score") or 0.0), 3)
        row["kg_binding_level"] = kg_binding.get("level")
        row["kg_binding_confidence"] = kg_binding.get("confidence")
        row["kg_positive_qor"] = kg_binding.get("positive_qor")
        row["kg_source_positive_qor"] = kg_binding.get("source_positive_qor")
        row["kg_target_applicability"] = target_gate
        row["kg_evidence_ids"] = kg_binding.get("evidence_ids", [])
        row["qor_score"] = _slot_qor_score(row)
        row["static_score"] = _slot_static_score(row)
        row["bottleneck_score"] = _slot_bottleneck_score(row)
        row["selection_score"] = _slot_selection_score(row)
        row["protected_reason"] = _protected_slot_reason(row)
        row.update(_slot_constraints_summary(row))
        card = _current_target_causal_action_card(
            row,
            candidate_examples=_prompt_candidate_pragmas(row, row.get("candidates") or []),
            relaxation_policy=_compact_relaxation_policy(_slot_relaxation_policy(row)),
        )
        row["current_target_causal_action_card"] = card
        s["current_target_causal_action_card"] = card
        slot_desc.append(row)

    direct_dse_legal_action_audit: Dict[str, Any] = {}
    slot_desc.sort(
        key=lambda x: (
            -float(x.get("selection_score", 0.0)),
            -float(x.get("bottleneck_score", 0.0)),
            -float(x.get("qor_score", 0.0)),
            -float(x.get("slot_score", 0.0)),
            -int(x.get("frequency", 1)),
            kind_priority.get(str(x.get("kind", "")), 9),
            str(x.get("slot_id", "")),
        )
    )
    kg_backed_slot_ids = [
        str(x.get("slot_id"))
        for x in sorted(slot_desc, key=lambda y: (-float(y.get("qor_score") or 0.0), -float(y.get("kg_evidence_match_score") or 0.0), -float(y.get("selection_score") or 0.0), str(y.get("slot_id") or "")))
        if x.get("kg_positive_qor")
        and float(x.get("kg_binding_confidence") or 0.0) >= 0.35
        and str(x.get("kg_binding_level") or "") in {"exact_target", "exact_function_leaf", "exact_array", "same_function", "semantic_task_structure_qor"}
        and x.get("candidates")
    ][:16]
    prompt_slot_desc = slot_desc

    def _unique_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        seen = set()
        out = []
        for r in rows:
            sid2 = str(r.get("slot_id") or "")
            if sid2 and sid2 not in seen:
                seen.add(sid2)
                out.append(r)
        return out

    priority_rows: List[Dict[str, Any]] = []
    # Preserve exact source-loop actions for the highest-impact reported loops
    # before generic prompt packing can truncate them.
    exact_high_latency_rows: List[Dict[str, Any]] = []
    loop_metrics = list((full_diagnostics.get("effective_baseline") or {}).get("loop_metrics") or [])
    loop_metrics.sort(
        key=lambda record: (
            -float(((record.get("top_latency_criticality") or {}).get("impact_upper_bound_ratio") or 0.0)),
            -float(((record.get("metrics") or {}).get("latency_max") or 0.0)),
            str(((record.get("scope") or {}).get("loop_uid") or "")),
        )
    )
    for record in loop_metrics[:4]:
        scope = record.get("scope") or {}
        loop_uid = str(scope.get("loop_uid") or "").strip()
        source_lines = set(_loop_record_source_lines(record))
        for row in slot_desc:
            card = row.get("current_target_causal_action_card") or {}
            row_uid = str(card.get("loop_uid") or row.get("loop_uid") or "").strip()
            try:
                row_line = int(card.get("source_line") or row.get("insert_before_line") or 0)
            except (TypeError, ValueError):
                row_line = 0
            if not (
                (loop_uid and row_uid == loop_uid)
                or (row_line and row_line in source_lines)
            ):
                continue
            if not (_row_candidate_families(row) & {"pipeline", "unroll", "loop_flatten"}):
                continue
            if _prompt_candidate_pragmas(row, row.get("candidates") or []):
                exact_high_latency_rows.append(row)
    priority_rows.extend(_unique_rows(exact_high_latency_rows))
    # MATERIAL causal diagnostics are the primary prompt-packing invariant.
    material_diagnostic_rows = [
        row
        for row in slot_desc
        if ((row.get("diagnostic_evidence") or {}).get("criticality_gate") or {}).get("status")
        == "MATERIAL"
        and set((row.get("diagnostic_evidence") or {}).get("causal_families_supported") or [])
        & _row_candidate_families(row)
    ]
    material_diagnostic_rows.sort(
        key=lambda row: (
            -float((row.get("diagnostic_evidence") or {}).get("support_score") or 0.0),
            -float(row.get("selection_score") or 0.0),
            str(row.get("slot_id") or ""),
        )
    )
    priority_rows.extend(material_diagnostic_rows)
    material_access_by_function: Dict[str, set[str]] = {}
    for row in material_diagnostic_rows:
        func = _slot_function_name(row)
        if not func:
            continue
        material_access_by_function.setdefault(func, set()).update(_loop_access_arrays(row))
    material_support_memory_rows: List[Dict[str, Any]] = []
    if material_access_by_function:
        for row in slot_desc:
            fams = _row_candidate_families(row)
            if not (fams & {"array_partition", "array_reshape", "bind_storage"}):
                continue
            gate = ((row.get("diagnostic_evidence") or {}).get("criticality_gate") or {})
            if gate.get("hard_reject"):
                continue
            allowed_var = _slot_allowed_variable(row)
            func = _slot_function_name(row)
            if not allowed_var or allowed_var not in material_access_by_function.get(func, set()):
                continue
            material_support_memory_rows.append(row)
    material_support_memory_rows.sort(
        key=lambda row: (
            -float(row.get("selection_score") or 0.0),
            -float(row.get("slot_score") or 0.0),
            str(row.get("slot_id") or ""),
        )
    )
    priority_rows.extend(material_support_memory_rows[: max(4, family_backup_per_kind * 3)])
    # A material function instance owns the legal loop actions in its source
    # body and statically discovered callees. Keep a small inner-loop set ahead
    # of generic top-K packing so hierarchical HLS modules do not become empty
    # action-graph nodes.
    hot_function_records = [
        item
        for item in list(full_diagnostics.get("bottlenecks") or [])
        if str(item.get("type") or "") == "high_latency_function_instance"
        and str(((item.get("scope") or {}).get("function") or "")).strip()
    ]
    hot_function_records.sort(
        key=lambda item: (
            -float(((item.get("top_latency_criticality") or {}).get("impact_upper_bound_ratio") or 0.0)),
            -float(item.get("latency_max") or 0.0),
            str((item.get("scope") or {}).get("function") or ""),
        )
    )
    hot_function_rows: List[Dict[str, Any]] = []
    for item in hot_function_records[:4]:
        reported_function = str((item.get("scope") or {}).get("function") or "").strip()
        source_function = re.sub(r"_\d+$", "", reported_function)
        matching_rows = []
        for row in slot_desc:
            row_function = _slot_function_name(row)
            ancestors = {str(value) for value in (row.get("ancestor_functions") or []) if str(value)}
            if not (
                row_function in {reported_function, source_function}
                or reported_function in ancestors
                or source_function in ancestors
            ):
                continue
            if not (_row_candidate_families(row) & {"pipeline", "unroll", "loop_flatten", "dataflow", "inline", "stream"}):
                continue
            if not _prompt_candidate_pragmas(row, row.get("candidates") or []):
                continue
            matching_rows.append(row)
        loop_groups: Dict[str, List[Dict[str, Any]]] = {}
        function_rows: List[Dict[str, Any]] = []
        for row in matching_rows:
            if row.get("loop_features") or row.get("loop_uid"):
                loop_groups.setdefault(_slot_group_key(row), []).append(row)
            else:
                function_rows.append(row)
        group_sort_key = lambda group: (
            -max(_pipeline_rank(row) for row in group),
            -max(_slot_loop_depth(row) for row in group),
            str(group[0].get("slot_id") or ""),
        )
        groups_by_function: Dict[str, List[List[Dict[str, Any]]]] = {}
        for group in loop_groups.values():
            groups_by_function.setdefault(_slot_function_name(group[0]), []).append(group)
        ranked_by_function = {
            source_function: sorted(groups, key=group_sort_key)[:2]
            for source_function, groups in groups_by_function.items()
        }

        def function_distance_key(source_function: str) -> Tuple[int, Tuple[Any, ...], str]:
            representative = ranked_by_function[source_function][0][0]
            normalized_reported_function = re.sub(r"_\d+$", "", reported_function)
            direct_callers = {
                str(value)
                for value in (representative.get("caller_functions") or [])
                if str(value)
            }
            distance = (
                0
                if source_function in {reported_function, normalized_reported_function}
                else 1
                if reported_function in direct_callers or normalized_reported_function in direct_callers
                else 2
            )
            return distance, group_sort_key(ranked_by_function[source_function][0]), source_function

        ordered_functions = sorted(ranked_by_function, key=function_distance_key)
        selected_groups = [ranked_by_function[func][0] for func in ordered_functions[:8]]
        for func in ordered_functions:
            if len(selected_groups) >= 8:
                break
            if len(ranked_by_function[func]) > 1:
                selected_groups.append(ranked_by_function[func][1])
        for group in selected_groups:
            hot_function_rows.extend(sorted(
                group,
                key=lambda row: (
                    -len(_row_candidate_families(row) & {"pipeline", "unroll", "loop_flatten"}),
                    -float(row.get("selection_score") or 0.0),
                    str(row.get("slot_id") or ""),
                ),
            )[:2])
        hot_function_rows.extend(function_rows[:2])
    priority_rows.extend(_unique_rows(hot_function_rows))
    # Other protected slots remain ahead of generic structural backups.
    priority_rows.extend(_interleave_protected_rows([x for x in slot_desc if x.get("protected_reason")]))
    # Static/hotspot proxy set.
    priority_rows.extend(sorted(slot_desc, key=lambda x: (-float(x.get("selection_score") or 0.0), -float(x.get("slot_score") or 0.0), str(x.get("slot_id") or "")))[:protected_seed_limit])
    # Semantic diversity backup: keep structurally different loop names instead
    # of filling the prompt with many variants of the same high-score pattern.
    sem_seen = set()
    for x in sorted(slot_desc, key=lambda y: (-float(y.get("static_score") or 0.0), -float(y.get("slot_score") or 0.0), str(y.get("slot_id") or ""))):
        key = (str(x.get("kind") or ""), str(x.get("file_rel") or ""), _semantic_slot_key(x))
        if key in sem_seen:
            continue
        sem_seen.add(key)
        priority_rows.append(x)
        if len(sem_seen) >= semantic_seed_limit:
            break
    # Small family diversity backup.
    for fam in ("pipeline", "unroll", "array_partition", "array_reshape", "dataflow", "bind_storage", "dependence", "loop_flatten", "inline", "stream"):
        priority_rows.extend([x for x in slot_desc if str(x.get("kind") or "") == fam][:family_backup_per_kind])
    current_target_rows = [
        x for x in slot_desc
        if (x.get("current_target_causal_action_card") or {}).get("recommended_use")
        in {"core", "explore_once", "optional_support"}
        and _prompt_candidate_pragmas(x, x.get("candidates") or [])
    ]
    priority_rows = (
        sorted(current_target_rows, key=_causal_card_priority_key)
        + _unique_rows(hot_function_rows)
        + priority_rows
    )
    priority_rows = _unique_rows(priority_rows)[:priority_limit]
    priority_rows = _risk_prefilter_rows(priority_rows, min_keep=min(12, max(4, len(slot_desc) // 4)))
    priority_rows = _include_array_dimension_companions(
        priority_rows,
        slot_desc,
    )
    allowed_prompt_slot_ids = [str(x.get("slot_id")) for x in priority_rows if str(x.get("slot_id"))]

    detailed_prompt_slot_desc: List[Dict[str, Any]] = []
    for item in priority_rows:
        cands = _prompt_candidate_pragmas(item, item.get("candidates") or [])
        if not cands:
            continue
        detailed_prompt_slot_desc.append({
            "slot_id": item.get("slot_id"),
            "kind": item.get("kind"),
            "file_rel": item.get("file_rel"),
            "location": item.get("location"),
            "anchor": item.get("anchor"),
            "candidates": cands[:candidate_limit],
            "slot_score": item.get("slot_score"),
            "selection_score": item.get("selection_score"),
            "bottleneck_score": item.get("bottleneck_score"),
            "qor_score": item.get("qor_score"),
            "static_score": item.get("static_score"),
            "slot_source": item.get("slot_source"),
            "kg_positive_qor": item.get("kg_positive_qor"),
            "kg_source_positive_qor": item.get("kg_source_positive_qor"),
            "kg_target_applicability": item.get("kg_target_applicability"),
            "kg_evidence_match_score": item.get("kg_evidence_match_score"),
                "evidence_match_score": item.get("evidence_match_score"),
                "diagnostic_evidence": item.get("diagnostic_evidence"),
                "kg_evidence_ids": item.get("kg_evidence_ids"),
            "protected_reason": item.get("protected_reason"),
            "risk": item.get("risk"),
            "risk_tags": item.get("risk_tags"),
            "forbidden_families": item.get("forbidden_families"),
            "selection_policy": item.get("selection_policy"),
            "tripcount_class": item.get("tripcount_class"),
            "guard_notes": item.get("guard_notes"),
            "current_target_causal_action_card": item.get("current_target_causal_action_card"),
        })

    allowed_pragma_map: Dict[str, List[str]] = {}
    recommended: List[Dict[str, Any]] = []
    recommended_rows = _include_array_dimension_companions(
        priority_rows[:recommended_limit],
        priority_rows,
    )
    for item in recommended_rows:
        cands = _prompt_candidate_pragmas(item, item.get("candidates") or [])
        if cands:
            allowed_pragma_map[str(item["slot_id"])] = [str(x) for x in cands[:candidate_limit]]
            recommended.append({
                "slot_id": item["slot_id"],
                "kind": item.get("kind"),
                "location": item.get("location"),
                "target": item.get("target"),
                "physical_slot_id": item.get("physical_slot_id"),
                "array_instance_dimension": item.get(
                    "array_instance_dimension"
                ),
                "location_aliases": item.get("location_aliases"),
                "evidence_match_score": item.get("evidence_match_score"),
                "diagnostic_evidence": item.get("diagnostic_evidence"),
                "kg_evidence_match_score": item.get("kg_evidence_match_score"),
                "kg_binding_level": item.get("kg_binding_level"),
                "kg_binding_confidence": item.get("kg_binding_confidence"),
                "kg_positive_qor": item.get("kg_positive_qor"),
                "kg_source_positive_qor": item.get("kg_source_positive_qor"),
                "kg_target_applicability": item.get("kg_target_applicability"),
                "kg_evidence_ids": item.get("kg_evidence_ids"),
                "selection_score": item.get("selection_score"),
                "bottleneck_score": item.get("bottleneck_score"),
                "qor_score": item.get("qor_score"),
                "static_score": item.get("static_score"),
                "protected_reason": item.get("protected_reason"),
                "slot_source": item.get("slot_source"),
                "slot_confidence": item.get("slot_confidence"),
                "frequency": item.get("frequency"),
                "loop_features": item.get("loop_features") or {},
                "array_features": item.get("array_features") or {},
                "target": item.get("target"),
                "site": item.get("site"),
                "candidates": cands[:candidate_limit],
                "candidate_pragmas": cands[:candidate_limit],
                "risk_tags": item.get("risk_tags"),
                "forbidden_families": item.get("forbidden_families"),
                "selection_policy": item.get("selection_policy"),
                "tripcount_class": item.get("tripcount_class"),
                "guard_notes": item.get("guard_notes"),
                "baseline_effective_state": item.get("baseline_effective_state") or {},
                "current_target_causal_action_card": item.get("current_target_causal_action_card"),
                "safety_note": _slot_context_note(item),
            })

    qor_supported_summary = [
        {
            "slot_id": item.get("slot_id"),
            "kind": item.get("kind"),
            "location": item.get("location"),
            "candidate_pragmas": _prompt_candidate_pragmas(item, item.get("candidates") or [])[:candidate_limit],
            "kg_binding_level": item.get("kg_binding_level"),
            "kg_binding_confidence": item.get("kg_binding_confidence"),
            "kg_evidence_ids": item.get("kg_evidence_ids"),
            "protected_reason": item.get("protected_reason"),
            "selection_score": item.get("selection_score"),
            "risk_tags": item.get("risk_tags"),
            "forbidden_families": item.get("forbidden_families"),
            "selection_policy": item.get("selection_policy"),
        }
        for item in priority_rows
        if item.get("kg_positive_qor") and _prompt_candidate_pragmas(item, item.get("candidates") or [])
    ][:16]

    max_pragmas = int(max_total_pragmas or 0)
    synth_safe = False
    evidence_driven = True
    evidence_strict = False
    pragma_budget_rule = (
        f"The CLI safety cap is {max_pragmas} pragma lines; stay within it without treating it as a target."
        if max_pragmas > 0
        else "No pragma-count target is active; select only actions required by the chosen causal mechanism set."
    )

    critical_sweep_seed: Dict[str, Any] = {}
    full_slot_diagnostic_rows = [
        r for r in slot_desc
        if r.get("slot_id")
        and _prompt_candidate_pragmas(r, _row_raw_pragmas(r))
        and str(r.get("selection_policy") or _slot_selection_policy(r)) != "avoid"
    ]
    preseed_profile = _critical_seed_scale_profile(priority_rows, baseline_summary)
    critical_sweep_seed = _build_diagnostic_memory_closure_seed(
        full_slot_diagnostic_rows,
        preseed_profile,
    )
    critical_sweep_slot_order = [
        str(x)
        for x in (
            critical_sweep_seed.get("selected_slot_ids_priority_order")
            or critical_sweep_seed.get("selected_slot_ids_ranked_order")
            or []
        )
        if str(x)
    ]
    critical_sweep_slot_ids = set(critical_sweep_slot_order)
    portfolio_frontier_flow = True
    capability_portfolio_flow = False
    llm_only_challenge_flow = False
    llm_only_multi_pragma_v1_flow = False
    llm_only_multi_pragma_v2_flow = False
    llm_only_multi_bottleneck_v3_flow = False
    complete_action_space_flow = False
    dse_anchor_flow = False
    r4_1_contract_fix_flow = False
    r4_2_residual_frontier_flow = False
    r5_verified_transform_flow = False
    r5a_verified_reduction_flow = False
    r5b_callee_risk_flow = False
    r4_3_callee_risk_flow = False
    r4_5_evidence_binding_flow = False
    source_bounded_surface_flow = True
    causal_bundle_binding_flow = True
    structured_evidence_binding_flow = True
    advisory_compile_risk_flow = bool(
        True
    )
    configuration_pragma_cap = min(
        20,
        max(1, max_pragmas),
    )
    callee_risk_flow = (
        source_bounded_surface_flow
    )
    residual_frontier_flow = (
        source_bounded_surface_flow
    )
    llm_only_cumulative_qor_flow = True
    coverage_contract_flow = True
    llm_only_sparse_qor_flow = False
    llm_only_single_config_qor_flow = True
    for row in slot_desc:
        row["source_bounded_parameter_surface"] = True
    callee_risk_by_slot: Dict[str, Dict[str, Any]] = {}
    _propagate_callee_expansion_risk(
        slot_desc,
        full_diagnostics.get("bottlenecks") or [],
    )
    callee_risk_by_slot = {
        str(row.get("slot_id") or ""): row.get("callee_expansion_risk")
        for row in slot_desc
        if row.get("callee_expansion_risk")
    }
    _annotate_bounded_parallelism_memory_support(slot_desc)
    llm_config_vector_v1_flow = False
    llm_anchor_qor_v1_flow = False
    llm_causal_binding_familyfix_v1_flow = False
    llm_monotonic_config_vector_flow = False
    llm_config_vector_flow = llm_monotonic_config_vector_flow
    llm_only_multi_pragma_flow = True
    verified_multi_pragma_flow = False
    high_perf_multi_pragma_flow = True
    simplified_mechanism_flow = False
    recommended_for_context = recommended
    source_bounded_selected_slot_ids: List[str] = []
    if critical_sweep_seed:
        row_by_id_for_context = {
            str(x.get("slot_id")): x
            for x in (slot_desc + priority_rows + recommended)
            if str(x.get("slot_id") or "")
        }
        seed_rows = [
            row_by_id_for_context[sid]
            for sid in critical_sweep_slot_order
            if sid in row_by_id_for_context
        ]
        if seed_rows:
            priority_rows = _unique_rows(seed_rows + priority_rows)
            allowed_prompt_slot_ids = [str(x.get("slot_id")) for x in priority_rows if str(x.get("slot_id"))]
        rest_rows = [
            x for x in recommended
            if str(x.get("slot_id") or "") not in critical_sweep_slot_ids
        ]
        target_diagnostic_rows = [
            x for x in rest_rows
            if str(x.get("protected_reason") or "") == "target_diagnostic_supported"
        ]
        recommended_for_context = _unique_rows(seed_rows + target_diagnostic_rows + rest_rows)[:24]
    def legal_prompt_examples_for_row(row: Dict[str, Any]) -> List[str]:
        examples = _prompt_candidate_pragmas(row, _row_raw_pragmas(row))
        examples = _slot_legal_candidate_pragmas(row, examples)
        examples = _slot_relaxation_examples(
            row,
            _slot_relaxation_policy(row),
            examples,
        )
        return examples

    def memory_name_overlaps(lhs: str, rhs: str) -> bool:
        return bool(
            lhs
            and rhs
            and (
                lhs == rhs
                or _memory_name_matches(lhs, rhs)
                or _memory_name_matches(rhs, lhs)
                or bool(_memory_aliases(lhs) & _memory_aliases(rhs))
            )
        )

    diagnostic_context_rows: List[Dict[str, Any]] = []
    accessed_arrays_by_function: Dict[str, set[str]] = {}
    touched_functions: set[str] = set()
    diagnostics_for_context = baseline_diagnostics or {}
    material_functions = {
        str((item.get("scope") or {}).get("function") or "").strip()
        for item in ((diagnostics_for_context.get("effective_baseline") or {}).get("loop_metrics") or [])
        if isinstance(item, dict)
        and str((item.get("top_latency_criticality") or {}).get("status") or "").upper().startswith("MATERIAL")
        and str((item.get("scope") or {}).get("function") or "").strip()
    }
    for row in slot_desc:
        if not row.get("slot_id") or str(row.get("selection_policy") or _slot_selection_policy(row)) == "avoid":
            continue
        if not legal_prompt_examples_for_row(row):
            continue
        diagnostic = row.get("diagnostic_evidence") or {}
        gate = diagnostic.get("criticality_gate") or {}
        fams = _row_candidate_families(row)
        has_explicit_limiter = bool(
            diagnostic.get("memory_port_supported")
            or diagnostic.get("memory_access_path_supported")
            or diagnostic.get("loop_schedule_supported")
        )
        has_material_parallelism = bool(
            diagnostic.get("loop_parallelism_supported")
            or (
                str(gate.get("status") or "").upper().startswith("MATERIAL")
                and fams & {"pipeline", "unroll", "loop_flatten"}
            )
            or (
                _slot_function_name(row) in material_functions
                and fams & {"pipeline", "unroll", "loop_flatten"}
                and bool(row.get("loop_features"))
            )
        )
        if has_explicit_limiter or has_material_parallelism:
            diagnostic_context_rows.append(row)
            func = _slot_function_name(row)
            if func:
                touched_functions.add(func)
                accessed_arrays_by_function.setdefault(func, set()).update(_loop_access_arrays(row))

    memory_support_rows: List[Dict[str, Any]] = []
    structure_rows: List[Dict[str, Any]] = []
    for row in slot_desc:
        if not row.get("slot_id") or str(row.get("selection_policy") or _slot_selection_policy(row)) == "avoid":
            continue
        if not legal_prompt_examples_for_row(row):
            continue
        fams = _row_candidate_families(row)
        func = _slot_function_name(row)
        allowed_var = _slot_allowed_variable(row)
        if fams & {"array_partition", "array_reshape", "bind_storage", "resource"}:
            touched_arrays = accessed_arrays_by_function.get(func, set())
            if allowed_var and any(memory_name_overlaps(allowed_var, arr) for arr in touched_arrays):
                memory_support_rows.append(row)
        if fams & {"loop_flatten", "dataflow", "inline", "stream"} and (not touched_functions or func in touched_functions):
            structure_rows.append(row)

    memory_support_rows.sort(
        key=lambda row: (
            -float((row.get("diagnostic_evidence") or {}).get("support_score") or 0.0),
            -float(row.get("selection_score") or 0.0),
            -float(row.get("slot_score") or 0.0),
            str(row.get("slot_id") or ""),
        )
    )
    structure_rows.sort(
        key=lambda row: (
            -float((row.get("diagnostic_evidence") or {}).get("support_score") or 0.0),
            -float(row.get("selection_score") or 0.0),
            str(row.get("slot_id") or ""),
        )
    )

    def family_covered_rows(
        rows: List[Dict[str, Any]],
        families: Tuple[str, ...],
        *,
        per_family: int,
        limit: int,
    ) -> List[Dict[str, Any]]:
        covered: List[Dict[str, Any]] = []
        for fam in families:
            for row in rows:
                if fam in _row_candidate_families(row):
                    covered.append(row)
                    if sum(1 for x in covered if fam in _row_candidate_families(x)) >= per_family:
                        break
        return _unique_rows(covered + rows)[:limit]

    structure_context_rows = family_covered_rows(
        structure_rows,
        ("loop_flatten", "dataflow", "inline", "stream"),
        per_family=2,
        limit=max(9, family_backup_per_kind * 3),
    )
    recommended_for_context = _unique_rows(
        _unique_rows(hot_function_rows)
        + diagnostic_context_rows
        + memory_support_rows[: max(12, family_backup_per_kind * 4)]
        + structure_context_rows
        + recommended_for_context
    )[: max(36, min(priority_limit, 56))]
    relevant_functions = set(material_functions)
    for diagnostic_item in list(
        diagnostics_for_context.get("causal_bottlenecks") or []
    ) + list(diagnostics_for_context.get("bottlenecks") or []):
        if not isinstance(diagnostic_item, dict):
            continue
        criticality = diagnostic_item.get("top_latency_criticality") or {}
        if str(criticality.get("status") or "UNKNOWN").upper() == "LOW":
            continue
        function = str(
            (diagnostic_item.get("scope") or {}).get("function") or ""
        ).strip()
        if function:
            relevant_functions.add(function)

    legal_rows = [
        row
        for row in slot_desc
        if row.get("slot_id")
        and str(
            row.get("selection_policy") or _slot_selection_policy(row)
        )
        != "avoid"
        and legal_prompt_examples_for_row(row)
    ]

    def expand_relevant_functions(functions: set[str]) -> set[str]:
        expanded = {str(function) for function in functions if str(function)}
        for _ in range(2):
            changed = False
            for row in legal_rows:
                function = _slot_function_name(row)
                if not function:
                    continue
                callers = {
                    str(value)
                    for value in (
                        list(row.get("caller_functions") or [])
                        + list(row.get("ancestor_functions") or [])
                    )
                    if str(value)
                }
                if callers & expanded and function not in expanded:
                    expanded.add(function)
                    changed = True
                if function not in expanded:
                    continue
                for callee in (row.get("loop_features") or {}).get(
                    "called_functions"
                ) or []:
                    callee = str(callee).strip()
                    if callee and callee not in expanded:
                        expanded.add(callee)
                        changed = True
            if not changed:
                break
        return expanded

    # Static loop work per slot from the evidence graph's program layer
    # (kg_structure.annotate_loop_slots).  Present only when the run
    # enables it; target-side information, no historical QoR.
    kg_work_share_by_slot = {
        str(slot.get("slot_id") or ""): float((slot.get("kg_loop_structure") or {}).get("work_share") or 0.0)
        for slot in slots
        if slot.get("kg_loop_structure")
    }
    if kg_work_share_by_slot:
        # A function holding a large share of the static loop work is
        # relevant even when the report attributes no latency to it
        # (sub-functions inlined into the top function report nothing).
        for row in legal_rows:
            if kg_work_share_by_slot.get(str(row.get("slot_id") or ""), 0.0) >= 0.10:
                function = _slot_function_name(row)
                if function:
                    relevant_functions.add(function)

    relevant_functions = expand_relevant_functions(relevant_functions)

    def source_surface_rank(row: Dict[str, Any]) -> Tuple[Any, ...]:
        diagnostic = row.get("diagnostic_evidence") or {}
        gate = diagnostic.get("criticality_gate") or {}
        source_rank = (
            0 if str(row.get("slot_source") or "") == "source_code_scan" else 1
        )
        return (
            0 if str(gate.get("status") or "").upper() == "MATERIAL" else 1,
            -float(diagnostic.get("support_score") or 0.0),
            source_rank,
            _slot_loop_header_line(row) or 1_000_000,
            str(row.get("slot_id") or ""),
        )

    loop_rows_by_family: Dict[str, List[Dict[str, Any]]] = {
        "pipeline": [],
        "unroll": [],
        "loop_flatten": [],
    }
    task_structure_rows_by_family: Dict[str, List[Dict[str, Any]]] = {
        "dataflow": [],
        "inline": [],
        "stream": [],
    }
    for row in legal_rows:
        function = _slot_function_name(row)
        gate = (row.get("diagnostic_evidence") or {}).get(
            "criticality_gate"
        ) or {}
        callers = {
            str(value)
            for value in (
                list(row.get("caller_functions") or [])
                + list(row.get("ancestor_functions") or [])
            )
            if str(value)
        }
        if (
            relevant_functions
            and function not in relevant_functions
            and not (callers & relevant_functions)
            and str(gate.get("status") or "").upper() != "MATERIAL"
        ):
            continue
        row_families = _row_candidate_families(row)
        if row.get("loop_features"):
            for family in loop_rows_by_family:
                if family in row_families:
                    loop_rows_by_family[family].append(row)
        elif str(row.get("slot_source") or "") == "source_code_scan":
            for family in task_structure_rows_by_family:
                if family in row_families:
                    task_structure_rows_by_family[family].append(row)
    task_structure_surface_rows: List[Dict[str, Any]] = []
    for family, limit in (
        ("dataflow", 2),
        ("inline", 8),
        ("stream", 8),
    ):
        rows = sorted(
            task_structure_rows_by_family[family],
            key=source_surface_rank,
        )
        for row in rows[:limit]:
            row["source_surface_task_structure_support"] = True
        task_structure_surface_rows.extend(rows[:limit])
    loop_surface_rows: List[Dict[str, Any]] = []
    for family, limit in (
        ("pipeline", 6),
        ("unroll", 8),
        ("loop_flatten", 4),
    ):
        rows = sorted(loop_rows_by_family[family], key=source_surface_rank)
        chosen = rows[:limit]
        if kg_work_share_by_slot:
            # The report-to-slot match fails when report line numbers are
            # offset from the baseline source, and the loops holding most of
            # the static work can then lose every slot to minor loops.  Keep
            # the selection, and add up to two slots of such loops (innermost
            # first) when none of them made it.
            heavy = [
                row for row in rows
                if kg_work_share_by_slot.get(str(row.get("slot_id") or ""), 0.0) >= 0.25
            ]
            if heavy and not any(row in chosen for row in heavy):
                heavy.sort(key=lambda row: (
                    -kg_work_share_by_slot.get(str(row.get("slot_id") or ""), 0.0),
                    -int((row.get("loop_features") or {}).get("depth") or 0),
                    _slot_loop_header_line(row) or 1_000_000,
                    str(row.get("slot_id") or ""),
                ))
                chosen = chosen + heavy[:2]
        loop_surface_rows.extend(chosen)

    surface_arrays: Dict[str, set[str]] = {}
    for row in loop_surface_rows:
        function = _slot_function_name(row)
        if function:
            surface_arrays.setdefault(function, set()).update(
                _loop_access_arrays(row)
            )

    memory_rows_by_key: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for row in legal_rows:
        function = _slot_function_name(row)
        variable = _slot_allowed_variable(row)
        if not function or not variable:
            continue
        variable_matches_surface = any(
            memory_name_overlaps(variable, array)
            for array in surface_arrays.get(function, set())
        )
        function_level_memory_support = (
            function in relevant_functions
            and bool(
                _row_candidate_families(row)
                & {
                    "array_partition",
                    "interface",
                    "resource",
                    "array_reshape",
                    "bind_storage",
                }
            )
        )
        if not (variable_matches_surface or function_level_memory_support):
            continue
        for family in (
            "array_partition",
            "interface",
            "resource",
            "array_reshape",
            "bind_storage",
        ):
            if family not in _row_candidate_families(row):
                continue
            key = (function, variable, family)
            previous = memory_rows_by_key.get(key)
            if previous is None or source_surface_rank(row) < source_surface_rank(
                previous
            ):
                memory_rows_by_key[key] = row

    family_limits = {
        "array_partition": 18,
        "interface": 6,
        "resource": 6,
        "array_reshape": 4,
        "bind_storage": 4,
    }
    memory_surface_rows: List[Dict[str, Any]] = []
    for family in (
        "array_partition",
        "interface",
        "resource",
        "array_reshape",
        "bind_storage",
    ):
        rows = [
            row
            for (_, _, row_family), row in memory_rows_by_key.items()
            if row_family == family
        ]
        rows.sort(
            key=lambda row: (
                0
                if (
                    family in {"array_partition", "array_reshape", "bind_storage"}
                    and _slot_is_local_buffer_like(row)
                )
                or (
                    family in {"interface", "resource"}
                    and not _slot_is_local_buffer_like(row)
                )
                else 1,
                source_surface_rank(row),
            )
        )
        memory_surface_rows.extend(rows[: family_limits[family]])
    for row in memory_surface_rows:
        row["source_surface_memory_support"] = True

    # This list depends only on the current source and synthesis report.
    # RAG may annotate/rank these primitives later but cannot add slots.
    # Exception, only when the run enables the evidence graph's witness
    # surface: slots that a verified design point of this kernel uses
    # (kg_witness) are kept, so a verified configuration can be expressed.
    witness_surface_rows = [row for row in legal_rows if row.get("kg_witness")]
    for row in witness_surface_rows:
        row["source_surface_kg_witness"] = True
    recommended_for_context = _unique_rows(
        task_structure_surface_rows + loop_surface_rows + memory_surface_rows
        + witness_surface_rows
    )
    source_bounded_selected_slot_ids = [
        str(row.get("slot_id") or "")
        for row in recommended_for_context
        if str(row.get("slot_id") or "")
    ]
    # Earlier ranking stages may carry compact row copies. Restore the full
    # source/report-derived metadata, then keep every legal dimension at a
    # selected physical array site. Evidence is not consulted here.
    full_source_row_by_id = {
        str(row.get("slot_id") or ""): row
        for row in slot_desc
        if str(row.get("slot_id") or "")
    }
    recommended_for_context = [
        {
            **full_source_row_by_id.get(str(row.get("slot_id") or ""), {}),
            **row,
        }
        for row in recommended_for_context
    ]
    recommended_for_context = _include_array_dimension_companions(
        recommended_for_context,
        slot_desc,
    )
    allowed_prompt_slot_ids = [
        str(x.get("slot_id"))
        for x in recommended_for_context
        if str(x.get("slot_id") or "")
    ]

    def compact_criticality_gate(gate: Dict[str, Any]) -> Dict[str, Any]:
        records = [item for item in gate.get("records") or [] if isinstance(item, dict)]
        impact_ratio = _criticality_records_impact_ratio(records)
        return {
            key: value
            for key, value in {
                "status": gate.get("status") or "UNKNOWN",
                "hard_reject": bool(gate.get("hard_reject")),
                "reason": gate.get("reason"),
                "impact_upper_bound_ratio": (
                    impact_ratio
                    if impact_ratio is not None
                    else _criticality_record_impact_ratio(gate)
                ),
            }.items()
            if value not in (None, "", [], {})
        }

    def compact_effective_state(state: Dict[str, Any]) -> Dict[str, Any]:
        pipeline = dict(state.get("pipeline") or {})
        partition = dict(state.get("array_partition") or {})
        compact_pipeline = {
            key: pipeline.get(key)
            for key in (
                "present",
                "origin",
                "loop",
                "target_ii",
                "achieved_ii",
                "latency_min",
                "latency_max",
                "iteration_latency",
                "tripcount",
                "pipelined",
            )
            if pipeline.get(key) not in (None, "", [], {})
        }
        criticality = compact_criticality_gate(pipeline.get("top_latency_criticality") or {})
        if criticality:
            compact_pipeline["top_latency_criticality"] = criticality
        compact_partition = {
            key: partition.get(key)
            for key in ("present", "origin", "type", "factor", "dim", "variable")
            if partition.get(key) not in (None, "", [], {})
        }
        return {
            "scope_match": state.get("scope_match") or "none",
            "pipeline": compact_pipeline or {"present": False},
            "array_partition": compact_partition or {"present": False},
            "dominated_families": state.get("dominated_families") or [],
        }

    def compact_relaxation_policy(relaxation: Dict[str, Any]) -> Dict[str, Any]:
        compact = _compact_parameter_envelope(relaxation)
        if relaxation.get("tripcount_class"):
            compact["tripcount_class"] = relaxation.get("tripcount_class")
        return compact

    def prompt_dim_alternate_examples(
        examples: List[str],
        pragma_space: Optional[Dict[str, Any]],
        *,
        max_examples: int = 4,
    ) -> List[str]:
        """Expose one high-throughput array example per legal dim when dim is ambiguous."""
        return examples[:max_examples]

    slot_memory_targets_by_id = {
        str(s.get("slot_id") or ""): [
            target for target in (s.get("diagnostic_memory_targets") or [])[:4]
            if isinstance(target, dict)
        ]
        for s in slots
        if str(s.get("slot_id") or "")
    }
    context_slots: List[Dict[str, Any]] = []
    current_target_causal_action_cards: List[Dict[str, Any]] = []
    unknown_high_impact_action_candidates: List[Dict[str, Any]] = []
    filtered_action_examples: List[Dict[str, Any]] = []

    for row in slot_desc + priority_rows + recommended_for_context:
        advisory_policy = _slot_relaxation_policy(row)
        if "pipeline" in set(_slot_allowed_families(row, bounded=False)):
            pipeline_choices = {
                int(value)
                for value in advisory_policy.get("pipeline_ii_choices") or []
                if str(value).isdigit()
            }
            pipeline_choices.add(1)
            advisory_policy["pipeline_ii_choices"] = sorted(pipeline_choices)
            advisory_policy["min_pipeline_ii"] = 1
            advisory_policy["allow_pipeline_ii1"] = True
        advisory_policy["compile_risk_selection"] = "advisory"
        advisory_policy["reasons"] = sorted(
            set(advisory_policy.get("reasons") or [])
            | {"compile_risk_is_synthesis_measured_not_pre_llm_excluded"}
        )
        row["mechanism_relaxation_policy"] = advisory_policy

    def physical_action_scope(
        row: Dict[str, Any],
    ) -> Tuple[str, str, str, str, int]:
        return (
            str(row.get("file_rel") or "").replace("\\", "/"),
            _slot_function_name(row),
            str(
                row.get("loop_uid")
                or row.get("location")
                or row.get("canonical_target")
                or ""
            ).strip(),
            _slot_allowed_variable(row),
            int(row.get("array_instance_dimension") or 0),
        )

    family_owner_rank: Dict[
        Tuple[Tuple[str, str, str, str, int], str],
        Tuple[int, int, str],
    ] = {}
    for row_index, row in enumerate(recommended_for_context):
        sid = str(row.get("slot_id") or "")
        kind_family = _family_from_text(str(row.get("kind") or ""))
        raw_families = {
            _family_from_text(str(example))
            for example in _prompt_candidate_pragmas(
                row,
                row.get("candidate_pragmas") or row.get("candidates") or [],
            )
        }
        for family in sorted(value for value in raw_families if value):
            key = (physical_action_scope(row), family)
            rank = (0 if family == kind_family else 1, row_index, sid)
            if key not in family_owner_rank or rank < family_owner_rank[key]:
                family_owner_rank[key] = rank
    for row in recommended_for_context:
        propagated_callee_risk = callee_risk_by_slot.get(
            str(row.get("slot_id") or "")
        )
        if propagated_callee_risk:
            row["callee_expansion_risk"] = propagated_callee_risk
        candidate_examples = _prompt_candidate_pragmas(
            row,
            row.get("candidate_pragmas") or row.get("candidates") or [],
        )
        legal_examples = _slot_legal_candidate_pragmas(row, candidate_examples)
        legal_examples = _slot_relaxation_examples(
            row,
            _slot_relaxation_policy(row),
            legal_examples,
        )
        legal_set = set(legal_examples)
        for example in candidate_examples:
            normalized = _tcl_directive_to_source_pragma(str(example)).strip()
            if normalized not in legal_set:
                filtered_action_examples.append({
                    "slot_id": row.get("slot_id"),
                    "example": example,
                    "reason": "outside_slot_or_effective_baseline_envelope",
                })
        candidate_examples = legal_examples
        if not candidate_examples:
            continue
        relaxation_policy = _slot_relaxation_policy(row)
        compile_risk_probe_examples: List[str] = []
        if relaxation_policy:
            if (
                any(
                    _family_from_text(str(example)) == "pipeline"
                    for example in candidate_examples
                )
            ):
                candidate_examples = _slot_relaxation_examples(
                    row,
                    relaxation_policy,
                    [str(example) for example in candidate_examples],
                )
            risk_slot = dict(row)
            risk_slot["mechanism_relaxation_policy"] = relaxation_policy
            pipeline_risk = _pipeline_compile_risk(risk_slot)
            unroll_risk = _unroll_compile_risk(risk_slot)
            safer_unroll = [
                int(value)
                for value in (unroll_risk.get("safer_unroll_factors") or [])
                if int(value) > 0
            ]
            max_safe_unroll = max(safer_unroll) if safer_unroll else 0
            verified_structure = bool(
                (row.get("structural_legality_evidence") or {}).get("verified")
            )
            source_backed_function_scope = bool(
                str(row.get("slot_source") or "") == "source_code_scan"
                and _slot_function_name(row)
                and not row.get("loop_features")
            )
            primary_examples: List[str] = []
            for example in candidate_examples:
                family = _family_from_text(str(example)) or _pragma_family(str(example))
                factor = _pragma_factor(str(example))
                reject_reason = ""
                if (
                    family == "loop_flatten"
                    and _loop_flatten_compile_risk(row).get("structural_probe_only")
                ):
                    reject_reason = "compile_risk_probe_only_loop_flatten"
                elif (
                    family in {"dataflow", "inline", "stream"}
                    and not verified_structure
                    and not source_backed_function_scope
                ):
                    reject_reason = "verified_structure_evidence_required"
                if reject_reason:
                    filtered_action_examples.append({
                        "slot_id": row.get("slot_id"),
                        "example": example,
                        "reason": reject_reason,
                    })
                else:
                    primary_examples.append(str(example))
            candidate_examples = primary_examples
        if relaxation_policy:
            relaxed_examples: List[str] = []
            for example in candidate_examples:
                clean = _sanitize_dse_pragma_for_slot(
                    str(example),
                    row,
                    mechanism_relaxation=True,
                )
                if clean:
                    if clean not in relaxed_examples:
                        relaxed_examples.append(clean)
                else:
                    filtered_action_examples.append({
                        "slot_id": row.get("slot_id"),
                        "example": example,
                        "reason": "outside_mechanism_relaxation_envelope",
                    })
            candidate_examples = relaxed_examples
            validated_probe_examples: List[str] = []
            for example in compile_risk_probe_examples:
                clean = _sanitize_dse_pragma_for_slot(
                    str(example),
                    row,
                    mechanism_relaxation=True,
                )
                if clean and clean not in validated_probe_examples:
                    validated_probe_examples.append(clean)
            compile_risk_probe_examples = validated_probe_examples
            if not candidate_examples and not compile_risk_probe_examples:
                continue
        sid = str(row.get("slot_id") or "")
        owned_families: Optional[set[str]] = None
        scope = physical_action_scope(row)
        owned_families = {
            family
            for (owner_scope, family), (_, _, owner_sid) in family_owner_rank.items()
            if owner_scope == scope and owner_sid == sid
        }
        family_filtered_examples: List[str] = []
        for example in candidate_examples:
            family = _family_from_text(str(example))
            if family in owned_families:
                family_filtered_examples.append(str(example))
            else:
                filtered_action_examples.append({
                    "slot_id": row.get("slot_id"),
                    "example": example,
                    "reason": "family_owned_by_canonical_physical_slot",
                })
        candidate_examples = family_filtered_examples
        compile_risk_probe_examples = [
            example
            for example in compile_risk_probe_examples
            if _family_from_text(str(example)) in owned_families
        ]
        if not candidate_examples and not compile_risk_probe_examples:
            continue
        pragma_space = _dse_slot_space(
            row,
            bounded=bounded_dse,
            mechanism_relaxation=False,
        )
        pragma_space = {
            key: pragma_space.get(key)
            for key in (
                "allowed_families",
                "allowed_variable",
                "candidate_pragmas_are_examples",
                "array_scope",
                "array_dim_choices",
                "preferred_partition_dims",
                "diagnostic_access_indices",
            )
            if pragma_space.get(key) not in (None, "", [], {})
        }
        high_performance_examples = None
        if relaxation_policy:
            if not critical_sweep_seed or sid in critical_sweep_slot_ids:
                high_performance_examples = _slot_relaxation_examples(
                    row,
                    relaxation_policy,
                    [str(x) for x in candidate_examples],
                )[:4 if critical_sweep_seed else 6]
                if owned_families is not None:
                    high_performance_examples = [
                        example
                        for example in high_performance_examples
                        if _family_from_text(str(example)) in owned_families
                    ]
        diagnostic_evidence = dict(row.get("diagnostic_evidence") or {})
        if diagnostic_evidence:
            diagnostic_evidence = {
                "support_score": diagnostic_evidence.get("support_score"),
                "risk_score": diagnostic_evidence.get("risk_score"),
                "memory_port_supported": diagnostic_evidence.get("memory_port_supported"),
                "memory_access_path_supported": diagnostic_evidence.get("memory_access_path_supported"),
                "memory_evidence_status": diagnostic_evidence.get("memory_evidence_status"),
                "loop_schedule_supported": diagnostic_evidence.get("loop_schedule_supported"),
                "loop_parallelism_supported": diagnostic_evidence.get("loop_parallelism_supported"),
                "complete_unroll_risk": diagnostic_evidence.get("complete_unroll_risk"),
                "limiting_factors": diagnostic_evidence.get("limiting_factors") or [],
                "causal_families_supported": diagnostic_evidence.get("causal_families_supported") or [],
                "criticality_gate": compact_criticality_gate(
                    diagnostic_evidence.get("criticality_gate") or {}
                ),
                "items": [
                    {
                        key: item.get(key)
                        for key in (
                            "type",
                            "array",
                            "source_loop",
                            "loop_uid",
                            "operation_line",
                            "action_hint",
                            "parent_loop_metrics_not_inherited",
                        )
                        if item.get(key) not in (None, "", [], {})
                    }
                    for item in diagnostic_evidence.get("items") or []
                    if isinstance(item, dict)
                ][:2],
            }
        raw_memory_targets = (
            row.get("diagnostic_memory_targets")
            or slot_memory_targets_by_id.get(str(row.get("slot_id") or ""), [])
            or []
        )
        syntax_source_examples = (high_performance_examples or []) + candidate_examples
        if relaxation_policy:
            syntax_source_examples = _slot_relaxation_examples(
                row,
                relaxation_policy,
                [str(value) for value in syntax_source_examples],
            )
        syntax_examples = _family_covering_syntax_examples(
            syntax_source_examples,
            (pragma_space or {}).get("allowed_families") or [],
            max_examples=3,
        )
        syntax_examples = prompt_dim_alternate_examples(
            syntax_examples,
            pragma_space,
            max_examples=4,
        )
        if owned_families is not None:
            syntax_examples = [
                example
                for example in syntax_examples
                if _family_from_text(str(example)) in owned_families
            ]
            if isinstance(pragma_space, dict) and pragma_space.get("allowed_families"):
                pragma_space["allowed_families"] = [
                    family
                    for family in pragma_space.get("allowed_families") or []
                    if family in owned_families
                ]
        target_applicability = dict(row.get("kg_target_applicability") or {})
        causal_action_card: Dict[str, Any] = {}
        causal_action_card = _current_target_causal_action_card(
            row,
            candidate_examples=[
                str(x)
                for x in candidate_examples + compile_risk_probe_examples
            ],
            relaxation_policy=compact_relaxation_policy(relaxation_policy or {}),
        )
        if causal_action_card:
            row["current_target_causal_action_card"] = causal_action_card
            current_target_causal_action_cards.append(causal_action_card)
        context_slot = {
            "slot_id": row.get("slot_id"),
            "kind": row.get("kind"),
            "file_rel": row.get("file_rel"),
            "location": row.get("location"),
            "target": row.get("target"),
            "physical_slot_id": row.get("physical_slot_id"),
            "array_instance_dimension": row.get("array_instance_dimension"),
            "array_features": row.get("array_features") or {},
            "function_group": _slot_function_name(row),
            "normalized_function": row.get("normalized_function") or _slot_function_name(row),
            "function_aliases": list(row.get("function_aliases") or [])[:6],
            "source_loop_identity": row.get("source_loop_identity") or {},
            "caller_functions": list(row.get("caller_functions") or [])[:8],
            "ancestor_functions": list(row.get("ancestor_functions") or [])[:12],
            "called_functions": list(
                (row.get("loop_features") or {}).get("called_functions") or []
            )[:8],
            "callee_expansion_risk": row.get("callee_expansion_risk") or {},
            "source_transform_preflight": list(
                row.get("source_transform_preflight") or []
            )[:2],
            "loop_label": row.get("loop_label"),
            "loop_uid": row.get("loop_uid"),
            "source_line": _slot_loop_header_line(row),
            "loop_role": (row.get("loop_features") or {}).get("role"),
            "loop_depth": (row.get("loop_features") or {}).get("depth"),
            "loop_features": {
                key: (row.get("loop_features") or {}).get(key)
                for key in (
                    "header_line",
                    "end_line",
                    "depth",
                    "tripcount_expr",
                    "tripcount_value",
                    "array_reads",
                    "array_writes",
                    "called_functions",
                    "nested_loop_count",
                )
                if (row.get("loop_features") or {}).get(key)
                not in (None, "", [], {})
            },
            "tripcount_class": row.get("tripcount_class"),
            "risk_tags": row.get("risk_tags") or [],
            "forbidden_families": row.get("forbidden_families") or [],
            "selection_policy": row.get("selection_policy") or "normal",
            "slot_role": _typed_wide_row_role(row),
            "syntax_examples": syntax_examples,
            "compile_risk_probe_examples": compile_risk_probe_examples,
            "compile_risk": _compact_prompt_compile_risk(
                _slot_compile_risk_payload(
                    row,
                    [],
                    {
                        family
                        for family in (
                            _family_from_text(str(example))
                            for example in candidate_examples
                            + compile_risk_probe_examples
                        )
                        if family
                    },
                )
            ),
            "pragma_space": pragma_space,
            "mechanism_relaxation_policy": compact_relaxation_policy(relaxation_policy or {}),
            "same_target_direct_qor_actions": (
                row.get("same_target_direct_qor_actions") or []
            )[:4],
            "baseline_effective_state": compact_effective_state(
                row.get("baseline_effective_state") or {}
            ),
            "evidence": {
                "kg_positive_qor": row.get("kg_positive_qor"),
                "kg_source_positive_qor": row.get("kg_source_positive_qor"),
                "kg_target_applicability": {
                    key: target_applicability.get(key)
                    for key in (
                        "status",
                        "source_positive_qor",
                        "eligible_positive_qor",
                        "target_supported",
                        "evidence_ids",
                    )
                    if target_applicability.get(key) not in (None, "", [], {})
                },
                "kg_binding_level": row.get("kg_binding_level"),
                "kg_binding_confidence": row.get("kg_binding_confidence"),
                "kg_evidence_ids": row.get("kg_evidence_ids"),
                "evidence_match_score": row.get("evidence_match_score"),
                "selection_score": row.get("selection_score"),
                "bottleneck_score": row.get("bottleneck_score"),
                "diagnostic_evidence": diagnostic_evidence,
                "protected_reason": row.get("protected_reason"),
                "slot_source": row.get("slot_source"),
            },
            "diagnostic_memory_targets": [
                {
                    key: target.get(key)
                    for key in ("report_array", "source_array", "loop_uid", "operation_line", "criticality")
                    if target.get(key) not in (None, "", [], {})
                }
                for target in raw_memory_targets[:4]
                if isinstance(target, dict)
            ],
        }
        if (
            causal_action_card
            and True
        ):
            context_slot["current_target_causal_action_card"] = causal_action_card
        context_slots.append(context_slot)
    context_slot_by_id = {
        str(slot.get("slot_id")): slot
        for slot in context_slots
        if str(slot.get("slot_id") or "")
    }
    bundle_rows: List[Dict[str, Any]] = []
    for row in priority_rows:
        context_slot = context_slot_by_id.get(str(row.get("slot_id") or ""))
        if not context_slot:
            continue
        visible_examples = list(context_slot.get("syntax_examples") or [])
        if not visible_examples:
            continue
        visible_families = {
            family
            for family in (
                _family_from_text(str(example)) for example in visible_examples
            )
            if family
        }
        bundle_row = dict(row)
        bundle_row["candidates"] = visible_examples
        bundle_row["candidate_pragmas"] = visible_examples
        bundle_row["forbidden_families"] = sorted(
            set(_slot_forbidden_families(row))
            | (set(_slot_allowed_families(row)) - visible_families)
        )
        bundle_rows.append(bundle_row)
    mechanism_bundles = (
        []
        if critical_sweep_seed
        else (_build_mechanism_bundles(bundle_rows, max_bundles=10))
    )
    mechanism_bundles_for_context = mechanism_bundles
    negative_selection_hints = [
        {
            "slot_id": x.get("slot_id"),
            "kind": x.get("kind"),
            "location": x.get("location"),
            "selection_policy": x.get("selection_policy") or _slot_selection_policy(x),
            "risk_tags": x.get("risk_tags") or _slot_risk_tags(x),
            "forbidden_families": x.get("forbidden_families") or _slot_forbidden_families(x),
            "guard_notes": x.get("guard_notes") or [],
            "candidate_pragmas_after_filter": _prompt_candidate_pragmas(x, x.get("candidates") or [])[:4],
        }
        for x in slot_desc
        if (
            str(x.get("selection_policy") or _slot_selection_policy(x)) != "normal"
            or x.get("guard_notes")
            or not _prompt_candidate_pragmas(x, x.get("candidates") or [])
        )
    ][:18]
    compact_evidence_cards = []
    for card in (evidence_cards or [])[:12]:
        qsum = card.get("qor_summary") or {}
        compact_evidence_cards.append({
            "id": card.get("evidence_id") or card.get("id"),
            "kernel_id": card.get("kernel_id") or card.get("task") or card.get("source_kernel"),
            "source": card.get("source"),
            "evidence_role": card.get("evidence_role"),
            "source_qor": card.get("source_qor"),
            "target_applicability": card.get("target_applicability"),
            "mechanism": _action_free_mechanism(card.get("mechanism")),
            "mechanism_closure_prior": card.get("mechanism_closure_prior"),
            "qor_reliability": card.get("qor_reliability"),
            "transfer_score": card.get("transfer_score"),
            "transferable_qor_score": card.get("transferable_qor_score"),
            "transfer_contract": card.get("transfer_contract"),
            "target_type": card.get("target_type"),
            "target_node": card.get("target_node"),
            "slot_id": card.get("slot_id"),
            "qor_summary": qsum,
            "qor_evidence": _kg_card_qor_evidence(card),
            "speedup": card.get("speedup") or card.get("speedup_vs_baseline") or qsum.get("best_speedup"),
            "latency": card.get("latency"),
            "resource_delta": card.get("resource_delta") or card.get("resources"),
            "kg_retrieval_score": card.get("kg_retrieval_score"),
            "matched_slots": card.get("matched_slots") or card.get("slot_ids"),
            "dataflow_neighbors": (card.get("code_dataflow_neighbors") or [])[:3],
            "slot_context_neighbors": (card.get("slot_context_neighbors") or [])[:3],
        })
    seed_loop_ids = [
        str(x.get("slot_id"))
        for x in (critical_sweep_seed.get("pipeline_actions") or [])
        if str(x.get("slot_id") or "")
    ]
    all_critical_loop_ids = [
        x.get("slot_id") for x in context_slots if x.get("slot_role") == "critical_loop_candidate"
    ]
    critical_loop_candidate_slot_ids = seed_loop_ids + [
        x for x in all_critical_loop_ids if str(x) not in set(seed_loop_ids)
    ]
    if critical_sweep_seed:
        mechanism_bundle_policy = (
            "For G1_throughput, use CONTEXT_JSON.critical_sweep_seed only as report-aligned causal-role evidence. "
            "It does not prescribe fills or parameters; choose those from the corresponding slot_candidates."
        )
    elif mechanism_bundles_for_context:
        mechanism_bundle_policy = (
            "For each independently generated goal candidate, choose a coherent mechanism_bundles design anchor. "
            "A complete candidate may preserve that anchor while adding graph-exposed actions for independent MATERIAL bottlenecks. "
            "Use only causally supported or strongly QoR-backed complementary roles, and do not combine unrelated sibling loop bundles."
        )
    else:
        mechanism_bundle_policy = ""

    diagnostic_supported_slot_ids = [
        x.get("slot_id")
        for x in context_slots
        if ((x.get("evidence") or {}).get("diagnostic_evidence") or {}).get("support_score", 0) > 0
    ]
    diagnostic_memory_supported_slot_ids = [
        x.get("slot_id")
        for x in context_slots
        if ((x.get("evidence") or {}).get("diagnostic_evidence") or {}).get("memory_port_supported")
    ]
    diagnostic_memory_access_path_slot_ids = [
        x.get("slot_id")
        for x in context_slots
        if ((x.get("evidence") or {}).get("diagnostic_evidence") or {}).get("memory_access_path_supported")
    ]
    diagnostic_weak_memory_slot_ids = [
        x.get("slot_id")
        for x in context_slots
        if any(
            str(item.get("type") or "") in {"weak_memory_without_port_evidence", "memory_slot_not_named_in_port_pressure"}
            for item in (((x.get("evidence") or {}).get("diagnostic_evidence") or {}).get("items") or [])
            if isinstance(item, dict)
        )
    ]
    diagnostic_unknown_memory_slot_ids = [
        x.get("slot_id")
        for x in context_slots
        if ((x.get("evidence") or {}).get("diagnostic_evidence") or {}).get("memory_evidence_status") == "UNKNOWN"
    ]
    diagnostic_low_impact_slot_ids = [
        x.get("slot_id")
        for x in context_slots
        if (((x.get("evidence") or {}).get("diagnostic_evidence") or {}).get("criticality_gate") or {}).get("hard_reject")
    ]
    top_latency_impact_candidates = []
    for slot in context_slots:
        diagnostic = (slot.get("evidence") or {}).get("diagnostic_evidence") or {}
        gate = diagnostic.get("criticality_gate") or {}
        records = gate.get("records") or []
        impact_ratio = _criticality_records_impact_ratio(
            [record for record in records if isinstance(record, dict)]
        )
        if gate.get("hard_reject"):
            continue
        if not records and float(diagnostic.get("support_score") or 0.0) <= 0.0:
            continue
        top_latency_impact_candidates.append({
            "slot_id": slot.get("slot_id"),
            "location": slot.get("location"),
            "status": gate.get("status") or "UNKNOWN",
            "impact_upper_bound_ratio": impact_ratio,
            "diagnostic_support_score": diagnostic.get("support_score"),
            "causal_families_supported": diagnostic.get("causal_families_supported") or [],
        })
    top_latency_impact_candidates.sort(
        key=lambda item: (
            0 if item.get("status") == "MATERIAL" else 1,
            -float(item.get("impact_upper_bound_ratio") or 0.0),
            -float(item.get("diagnostic_support_score") or 0.0),
            str(item.get("slot_id") or ""),
        )
    )

    full_diagnostics = baseline_diagnostics or {}
    effective_baseline = full_diagnostics.get("effective_baseline") or {}
    inferred_actions = [x for x in effective_baseline.get("inferred_actions") or [] if isinstance(x, dict)]
    effective_loops = [x for x in effective_baseline.get("loop_metrics") or [] if isinstance(x, dict)]
    prompt_baseline_diagnostics = {
        "available": bool(full_diagnostics.get("available")),
        "function_metrics": full_diagnostics.get("function_metrics") or {},
        "bottlenecks": [
            _prompt_bottleneck_record(item)
            for item in full_diagnostics.get("bottlenecks") or []
            if isinstance(item, dict)
        ],
        "arrays_with_port_pressure": full_diagnostics.get("arrays_with_port_pressure") or [],
        "loops_with_ii_gap": full_diagnostics.get("loops_with_ii_gap") or [],
        "top_latency_criticality_policy": full_diagnostics.get("top_latency_criticality_policy") or {},
        "effective_baseline_summary": {
            "automatic_pipeline_count": sum(x.get("family") == "pipeline" for x in inferred_actions),
            "automatic_partition_count": sum(x.get("family") == "array_partition" for x in inferred_actions),
            "reported_loop_count": len(effective_loops),
            "reported_achieved_ii1_count": sum(
                (x.get("metrics") or {}).get("achieved_ii") == 1 for x in effective_loops
            ),
            "policy": "Use slot_candidates.baseline_effective_state for slot-aligned delta actions.",
        },
        "prompt_policy": full_diagnostics.get("prompt_policy") or "",
    }

    def compact_seed_action(action: Dict[str, Any]) -> Dict[str, Any]:
        return {
            key: action.get(key)
            for key in (
                "slot_id",
                "role",
                "reason",
                "selection_tier",
                "optional",
                "preferred_families",
                "parameter_guidance",
            )
            if action.get(key) not in (None, "", [], {})
        }

    prompt_critical_sweep_seed: Dict[str, Any] = {}
    if critical_sweep_seed:
        prompt_critical_sweep_seed = {
            key: critical_sweep_seed.get(key)
            for key in (
                "intent",
                "mechanism_family",
                "selection_policy",
                "source_loop_impact_ratio",
                "selected_slot_ids_priority_order",
                "core_slot_ids_priority_order",
                "optional_slot_ids_priority_order",
                "hard_negative_slot_ids",
                "optional_selection_rules",
                "guardrails",
            )
            if critical_sweep_seed.get(key) not in (None, "", [], {})
        }
        prompt_critical_sweep_seed["scale_profile"] = {
            key: (critical_sweep_seed.get("scale_profile") or {}).get(key)
            for key in (
                "scale",
                "risk_policy",
                "mechanism_family",
            )
            if (critical_sweep_seed.get("scale_profile") or {}).get(key) is not None
        }
        for key in (
            "core_actions",
            "pipeline_actions",
            "support_unroll_actions",
            "support_memory_actions",
            "optional_actions",
        ):
            actions = [compact_seed_action(x) for x in critical_sweep_seed.get(key) or [] if isinstance(x, dict)]
            if actions:
                prompt_critical_sweep_seed[key] = actions

    context_slot_by_id = {
        str(slot.get("slot_id")): slot
        for slot in context_slots
        if str(slot.get("slot_id") or "")
    }

    def build_mechanism_seed() -> Dict[str, Any]:
        if prompt_critical_sweep_seed:
            return {
                key: value
                for key, value in {
                    "source": "target_diagnostics",
                    "mechanism_family": prompt_critical_sweep_seed.get("mechanism_family"),
                    "intent": prompt_critical_sweep_seed.get("intent"),
                    "parent_bottleneck_impact_ratio": prompt_critical_sweep_seed.get("source_loop_impact_ratio"),
                    "priority_slot_ids": prompt_critical_sweep_seed.get("selected_slot_ids_priority_order"),
                    "core_actions": prompt_critical_sweep_seed.get("core_actions"),
                    "required_support_actions": (
                        prompt_critical_sweep_seed.get("support_memory_actions")
                        or prompt_critical_sweep_seed.get("support_unroll_actions")
                    ),
                    "guardrails": prompt_critical_sweep_seed.get("guardrails"),
                    "parameter_selection_policy": [
                        "For a compute-memory closure, use the strongest legal schedule target for the seed loop "
                        "(lowest exposed PIPELINE II) unless target diagnostics mark it illegal or dominated.",
                        "For the paired memory action, prefer a RAG/prior-backed factor and dimension for the same "
                        "directive family before inventing a larger banking factor.",
                        "Do not weaken a high-impact seed only because a child slot has local_impact_unmeasured; "
                        "synth/no-regression is the acceptance gate for legal high-throughput choices.",
                    ],
                    "selection_contract": (
                        "Target diagnostics choose this mechanism seed. Select legal actions only from its "
                        "core and required-support slot roles unless all seed actions are illegal; use RAG only "
                        "for parameter and risk priors."
                    ),
                }.items()
                if value not in (None, "", [], {})
            }
        if not top_latency_impact_candidates:
            return {}
        primary = top_latency_impact_candidates[0]
        sid = str(primary.get("slot_id") or "")
        slot = context_slot_by_id.get(sid) or {}
        card = slot.get("current_target_causal_action_card") or {}
        return {
            key: value
            for key, value in {
                "source": "target_diagnostics",
                "mechanism_family": card.get("causal_role") or "single_target_mechanism",
                "intent": "Use the highest-ranked target diagnostic as the primary mechanism seed.",
                "parent_bottleneck_impact_ratio": primary.get("impact_upper_bound_ratio"),
                "priority_slot_ids": [sid] if sid else [],
                "core_actions": [
                    {
                        "slot_id": sid,
                        "role": card.get("causal_role") or "diagnostic_core_action",
                        "preferred_families": card.get("direct_action_families")
                        or (primary.get("causal_families_supported") or []),
                    }
                ] if sid else [],
                "parameter_selection_policy": [
                    "If this is a MATERIAL memory-bandwidth seed without a paired schedule action, use the "
                    "largest legal non-complete banking factor on a preferred dimension unless RAG gives a "
                    "more target-relevant positive parameter prior.",
                    "If this is a MATERIAL loop-schedule seed, use the strongest legal schedule target exposed "
                    "by the slot unless diagnostics mark it illegal or dominated.",
                    "Treat synth/no-regression as the final risk gate; do not abstain from a legal high-impact "
                    "seed only to be conservative.",
                ],
                "selection_contract": (
                    "Target diagnostics choose this single-slot mechanism seed. Use RAG only for parameter "
                    "and risk priors; abstain if the seed has no legal positive-latency hypothesis."
                ),
            }.items()
            if value not in (None, "", [], {})
        }

    def build_mechanism_frontier() -> List[Dict[str, Any]]:
        groups: List[Dict[str, Any]] = []
        used_signatures: set[str] = set()

        def impact_value(value: Any) -> float:
            try:
                return max(0.0, float(value or 0.0))
            except Exception:
                return 0.0

        def slot_payload(sid: str) -> Dict[str, Any]:
            slot = context_slot_by_id.get(str(sid) or "") or {}
            card = slot.get("current_target_causal_action_card") or {}
            return {
                key: value
                for key, value in {
                    "slot_id": sid,
                    "role": card.get("causal_role") or slot.get("slot_role") or "frontier_action",
                    "preferred_families": card.get("direct_action_families")
                    or ((slot.get("evidence") or {}).get("diagnostic_evidence") or {}).get("causal_families_supported")
                    or [],
                    "impact_upper_bound_ratio": card.get("impact_upper_bound_ratio"),
                    "local_evidence_state": card.get("local_evidence_state"),
                    "allowed_variable": card.get("allowed_variable"),
                    "parameter_envelope": card.get("parameter_envelope") or slot.get("mechanism_relaxation_policy"),
                    "function_group": card.get("function_group") or slot.get("function_group"),
                    "slot_group_key": card.get("slot_group_key"),
                }.items()
                if value not in (None, "", [], {})
            }

        def slot_group_impact(slot_ids: List[str]) -> float:
            values: List[float] = []
            for sid in slot_ids or []:
                slot = context_slot_by_id.get(str(sid) or "") or {}
                card = slot.get("current_target_causal_action_card") or {}
                diagnostic = (slot.get("evidence") or {}).get("diagnostic_evidence") or {}
                gate = diagnostic.get("criticality_gate") or {}
                values.append(impact_value(card.get("impact_upper_bound_ratio")))
                values.append(impact_value(_criticality_records_impact_ratio([
                    record for record in (gate.get("records") or [])
                    if isinstance(record, dict)
                ])))
            return max(values) if values else 0.0

        def add_group(
            *,
            source: str,
            slot_ids: List[str],
            mechanism_family: str,
            impact: float,
            reason: str,
            required_support_slot_ids: Optional[List[str]] = None,
        ) -> None:
            clean_slot_ids = []
            for sid in slot_ids:
                sid = str(sid or "").strip()
                if sid and sid in context_slot_by_id and sid not in clean_slot_ids:
                    clean_slot_ids.append(sid)
            if not clean_slot_ids:
                return
            signature = "|".join(clean_slot_ids)
            if signature in used_signatures:
                return
            used_signatures.add(signature)
            if impact <= 0.0:
                impact = slot_group_impact(clean_slot_ids)
            support_ids = [
                sid for sid in (required_support_slot_ids or [])
                if sid in clean_slot_ids
            ]
            actions = [slot_payload(sid) for sid in clean_slot_ids]
            groups.append({
                "group_id": f"F{len(groups):02d}",
                "source": source,
                "mechanism_family": mechanism_family or "frontier_mechanism",
                "impact_upper_bound_ratio": round(float(impact or 0.0), 6),
                "seed_slot_ids": clean_slot_ids,
                "required_support_slot_ids": support_ids,
                "core_actions": actions,
                "conflict_group": "|".join(
                    str((context_slot_by_id.get(sid) or {}).get("function_group") or "")
                    for sid in clean_slot_ids
                ),
                "reason": reason,
            })

        seed_ids = [
            str(x)
            for x in (prompt_mechanism_seed.get("priority_slot_ids") or [])
            if str(x)
        ]
        if seed_ids:
            support_ids = [
                str(x.get("slot_id") or "")
                for x in (prompt_mechanism_seed.get("required_support_actions") or [])
                if isinstance(x, dict) and str(x.get("slot_id") or "")
            ]
            add_group(
                source="target_diagnostics_primary_seed",
                slot_ids=seed_ids,
                mechanism_family=str(prompt_mechanism_seed.get("mechanism_family") or ""),
                impact=impact_value(prompt_mechanism_seed.get("parent_bottleneck_impact_ratio")),
                reason="primary diagnostic closure seed",
                required_support_slot_ids=support_ids,
            )

        for item in top_latency_impact_candidates:
            if len(groups) >= 10:
                break
            sid = str(item.get("slot_id") or "").strip()
            if not sid or sid in seed_ids:
                continue
            slot = context_slot_by_id.get(sid) or {}
            card = slot.get("current_target_causal_action_card") or {}
            impact = impact_value(item.get("impact_upper_bound_ratio") or card.get("impact_upper_bound_ratio"))
            support_score = impact_value(item.get("diagnostic_support_score"))
            if impact <= 0.0 and support_score <= 0.0:
                continue
            add_group(
                source="target_diagnostics_frontier",
                slot_ids=[sid],
                mechanism_family=str(card.get("causal_role") or "single_slot_frontier"),
                impact=impact,
                reason=(
                    f"{item.get('status') or 'UNKNOWN'} target diagnostic with support_score="
                    f"{item.get('diagnostic_support_score')}"
                ),
            )
            cumulative = sum(impact_value(group.get("impact_upper_bound_ratio")) for group in groups)
            if len(groups) >= 6 and cumulative >= 0.95:
                break

        return groups[:10]

    transferable_qor_index, transferable_qor_audit = _transferable_qor_prior_index(
        action_space_evidence_cards,
        target_kernel_id=kernel_id,
    )

    def build_bottleneck_action_graph() -> List[Dict[str, Any]]:

        def impact_from_criticality(criticality: Dict[str, Any]) -> float:
            values = [
                criticality.get("impact_upper_bound_ratio"),
                criticality.get("impact_lower_bound_ratio"),
            ]
            for value in values:
                try:
                    if value is not None:
                        return max(0.0, float(value))
                except Exception:
                    continue
            return 0.0

        def action_anchor_ranking(
            action: Dict[str, Any],
            *,
            impact_ratio: float,
        ) -> Dict[str, Any]:
            tier = str(action.get("evidence_tier") or "")
            supported = tier in {"report_backed", "source_backed"}
            risk_within_budget = not _action_exceeds_anchor_risk_budget(action)
            exact = bool(action.get("exact_loop_match"))
            support_score = min(1.0, max(0.0, float(action.get("support_score") or 0.0)))
            binding_floor = 0.95 if exact else 0.85 if tier == "report_backed" else 0.65
            families = [
                str(value).strip().lower()
                for value in (
                    [action.get("kind")]
                    + list(action.get("direct_action_families") or [])
                )
                if str(value or "").strip()
            ]
            prior = next(
                (transferable_qor_index[family] for family in families if family in transferable_qor_index),
                None,
            )
            qor_prior = float((prior or {}).get("qor_prior") or 1.0)
            evidence_confidence = 1.0 if prior else 0.85
            causal_confidence = min(1.0, max(binding_floor, support_score) * evidence_confidence)
            impact = min(1.0, max(0.05, float(impact_ratio or 0.0)))
            eligible = bool(supported and risk_within_budget)
            return {
                "eligible": eligible,
                "impact": round(impact, 6),
                "causal_confidence": round(causal_confidence, 6),
                "transferable_qor": round(qor_prior, 6),
                "score": round(impact * causal_confidence * qor_prior, 6) if eligible else 0.0,
                "support_gate": tier if supported else "unsupported",
                "risk_gate": "within_budget" if risk_within_budget else "high_compile_risk",
                "qor_evidence_state": "comparable_cross_task" if prior else "neutral_unknown",
                "qor_evidence_ids": list((prior or {}).get("evidence_ids") or []),
            }

        def source_owned_loop_bindings(item: Dict[str, Any]) -> List[Dict[str, Any]]:
            bindings: List[Dict[str, Any]] = []
            seen_uids: set[str] = set()
            for slot in context_slots:
                matched, reason = _source_owned_loop_match(slot, item)
                if not matched:
                    continue
                card = slot.get("current_target_causal_action_card") or {}
                loop_uid = str(card.get("loop_uid") or slot.get("loop_uid") or "").strip()
                if not loop_uid or loop_uid in seen_uids:
                    continue
                seen_uids.add(loop_uid)
                bindings.append({
                    "loop_uid": loop_uid,
                    "function": (
                        slot.get("normalized_function")
                        or slot.get("function_group")
                        or card.get("function_group")
                    ),
                    "source_line": slot.get("source_line") or card.get("source_line"),
                    "file_rel": slot.get("file_rel"),
                    "source_loop_identity": slot.get("source_loop_identity") or {},
                    "binding_reason": reason,
                })
            bindings.sort(key=lambda binding: (
                str(binding.get("file_rel") or ""),
                int(binding.get("source_line") or 0),
                str(binding.get("loop_uid") or ""),
            ))
            return bindings

        def diag_key(item: Dict[str, Any]) -> str:
            source_bindings = source_owned_loop_bindings(item)
            if source_bindings:
                return "source_loop:" + ",".join(
                    str(binding.get("loop_uid") or "")
                    for binding in source_bindings
                )
            scope = item.get("scope") or {}
            loop_uid = str(scope.get("loop_uid") or "").strip()
            if loop_uid:
                return f"loop:{loop_uid}"
            func = str(scope.get("function") or "").strip()
            loop = str(scope.get("loop") or item.get("loop") or "").strip()
            if func and loop:
                return f"loop:{func}|label:{loop}"
            array = str(item.get("array") or item.get("variable") or "").strip()
            if func and array:
                return f"array:{func}|{array}"
            return json.dumps({
                "type": item.get("type"),
                "loop": loop,
                "array": array,
                "function": func,
            }, sort_keys=True)

        def clean_bottleneck(item: Dict[str, Any]) -> Dict[str, Any]:
            scope = item.get("scope") or {}
            criticality = item.get("top_latency_criticality") or {}
            source_bindings = source_owned_loop_bindings(item)
            return {
                key: value
                for key, value in {
                    "type": item.get("type"),
                    "related_types": item.get("related_types"),
                    "loop": item.get("loop") or scope.get("loop"),
                    "loop_uid": scope.get("loop_uid"),
                    "function": scope.get("function"),
                    "source_file": scope.get("source_file"),
                    "source_lines": _loop_record_source_lines(item),
                    "source_owner_loop_uids": [
                        binding.get("loop_uid") for binding in source_bindings
                    ],
                    "source_owner_functions": sorted({
                        str(binding.get("function") or "")
                        for binding in source_bindings
                        if str(binding.get("function") or "")
                    }),
                    "array": item.get("array") or item.get("variable"),
                    "related_arrays": item.get("related_arrays"),
                    "operation": item.get("operation"),
                    "achieved_ii": item.get("achieved_ii"),
                    "target_ii": item.get("target_ii"),
                    "constraint_ii": item.get("constraint_ii") or item.get("ii"),
                    "latency_max": item.get("latency_max"),
                    "tripcount": item.get("tripcount"),
                    "pipelined": item.get("pipelined"),
                    "impact_ratio": impact_from_criticality(criticality),
                    "criticality_status": criticality.get("status"),
                    "candidate_mechanisms": item.get("candidate_mechanisms") or [],
                    "confidence": item.get("confidence"),
                }.items()
                if value not in (None, "", [], {})
            }

        def bottleneck_actionability_rank(item: Dict[str, Any]) -> int:
            btype = str(item.get("type") or "").strip()
            if btype == "memory_port" or "dependence" in btype:
                return 0
            if btype == "high_latency_unpipelined_loop":
                return 1
            if "ii" in btype or "schedule" in btype:
                return 1
            if btype == "reported_material_loop":
                return 4
            if btype == "interface_port":
                return 5
            return 2

        def bottleneck_constraint_value(item: Dict[str, Any]) -> float:
            for key in ("constraint_ii", "achieved_ii", "ii", "target_ii"):
                try:
                    value = item.get(key)
                    if value is not None:
                        return max(0.0, float(value))
                except Exception:
                    continue
            return 0.0

        def criticality_sort_tuple(criticality: Dict[str, Any]) -> Tuple[float, int]:
            status = str(criticality.get("status") or "").upper()
            status_rank = {"MATERIAL": 2, "UNKNOWN": 1, "LOW": 0}.get(status, 0)
            return (impact_from_criticality(criticality), status_rank)

        def merge_bottleneck_records(
            existing: Dict[str, Any],
            incoming: Dict[str, Any],
        ) -> Dict[str, Any]:
            existing_key = (
                bottleneck_actionability_rank(existing),
                -bottleneck_constraint_value(existing),
                -impact_from_criticality(existing.get("top_latency_criticality") or {}),
            )
            incoming_key = (
                bottleneck_actionability_rank(incoming),
                -bottleneck_constraint_value(incoming),
                -impact_from_criticality(incoming.get("top_latency_criticality") or {}),
            )
            primary, secondary = (
                (incoming, existing) if incoming_key < existing_key else (existing, incoming)
            )
            merged = dict(primary)
            for key in (
                "achieved_ii",
                "target_ii",
                "constraint_ii",
                "ii",
                "operation",
                "latency_max",
                "tripcount",
                "pipelined",
            ):
                if merged.get(key) in (None, "", [], {}):
                    value = secondary.get(key)
                    if value not in (None, "", [], {}):
                        merged[key] = value
            primary_crit = primary.get("top_latency_criticality") or {}
            secondary_crit = secondary.get("top_latency_criticality") or {}
            if criticality_sort_tuple(secondary_crit) > criticality_sort_tuple(primary_crit):
                merged["top_latency_criticality"] = secondary_crit

            mechanisms: List[str] = []
            for source in (secondary, primary):
                for mechanism in source.get("candidate_mechanisms") or []:
                    if mechanism not in mechanisms:
                        mechanisms.append(mechanism)
            if mechanisms:
                merged["candidate_mechanisms"] = mechanisms

            related_types = {
                str(x)
                for source in (existing, incoming)
                for x in list(source.get("related_types") or []) + [source.get("type")]
                if str(x or "").strip()
            }
            related_arrays = {
                str(x)
                for source in (existing, incoming)
                for x in list(source.get("related_arrays") or []) + [source.get("array") or source.get("variable")]
                if str(x or "").strip()
            }
            if related_types:
                merged["related_types"] = sorted(related_types)
            if related_arrays:
                merged["related_arrays"] = sorted(related_arrays)
            return merged

        def bottleneck_sort_key(item: Dict[str, Any]) -> Tuple[int, float, int, float, int, str]:
            criticality = item.get("top_latency_criticality") or {}
            impact = impact_from_criticality(criticality)
            try:
                ii_gap = max(0.0, float(item.get("achieved_ii") or item.get("constraint_ii") or item.get("ii") or 0.0))
            except Exception:
                ii_gap = 0.0
            access_count = len(material_loop_access_arrays(item))
            btype = str(item.get("type") or "")
            priority_band = (
                0
                if impact >= 0.05
                else 1
                if btype in {"memory_port", "interface_port", "carried_dependence"}
                else 2
            )
            return (
                priority_band,
                -impact,
                bottleneck_actionability_rank(item),
                -ii_gap,
                -access_count,
                diag_key(item),
            )

        material_access_cache: Dict[str, set[str]] = {}

        def material_loop_access_arrays(item: Dict[str, Any]) -> set[str]:
            key = diag_key(item)
            cached = material_access_cache.get(key)
            if cached is not None:
                return cached
            scope = item.get("scope") or {}
            b_loop_uid = str(scope.get("loop_uid") or "").strip()
            b_func = str(scope.get("function") or "").strip()
            b_lines = set(_loop_record_source_lines(item))
            arrays: set[str] = set()
            fallback_arrays: set[str] = set()
            for candidate in context_slots:
                card = candidate.get("current_target_causal_action_card") or {}
                slot_func = str(candidate.get("function_group") or card.get("function_group") or "").strip()
                slot_owner = str(candidate.get("normalized_function") or slot_func).strip()
                aliases = {
                    str(value).strip()
                    for value in (candidate.get("function_aliases") or [])
                    if str(value).strip()
                }
                aliases.add(slot_owner)
                source_owned_match, _ = _source_owned_loop_match(candidate, item)
                normalized_b_func = slot_owner if b_func in aliases else b_func
                if normalized_b_func and slot_owner and normalized_b_func != slot_owner and not source_owned_match:
                    continue
                slot_uid = str(card.get("loop_uid") or candidate.get("loop_uid") or "").strip()
                try:
                    slot_line = int(card.get("source_line") or candidate.get("source_line") or 0)
                except (TypeError, ValueError):
                    slot_line = 0
                descendant_match = bool(
                    source_contained_descendant_match(candidate, item)
                )
                same_loop = bool(
                    (b_loop_uid and slot_uid == b_loop_uid)
                    or (slot_line and slot_line in b_lines)
                    or source_owned_match
                    or descendant_match
                )
                candidate_arrays = {str(x) for x in (card.get("access_arrays") or []) if str(x)}
                if b_func and slot_func == b_func and candidate_arrays and candidate.get("loop_features"):
                    fallback_arrays.update(candidate_arrays)
                if not same_loop:
                    continue
                arrays.update(candidate_arrays)
            if (
                not arrays
                and str(item.get("type") or "") == "reported_material_loop"
                and not b_lines
                and fallback_arrays
            ):
                arrays.update(fallback_arrays)
            material_access_cache[key] = arrays
            return arrays

        def source_contained_descendant_match(
            slot: Dict[str, Any], item: Dict[str, Any]
        ) -> bool:
            for owner in context_slots:
                owner_match, _ = _source_owned_loop_match(owner, item)
                if not owner_match:
                    continue
                if _source_contained_descendant_loop(
                    slot,
                    owner,
                    allow_nested=causal_bundle_binding_flow,
                ):
                    return True
            return False

        def slot_bottleneck_match(slot: Dict[str, Any], item: Dict[str, Any]) -> Tuple[bool, List[str]]:
            reasons: List[str] = []
            scope = item.get("scope") or {}
            btype = str(item.get("type") or "").strip()
            b_loop_uid = str(scope.get("loop_uid") or "").strip()
            b_loop = str(scope.get("loop") or item.get("loop") or "").strip()
            b_func = str(scope.get("function") or "").strip()
            b_lines = set(_loop_record_source_lines(item))
            b_array = str(
                item.get("array")
                or item.get("variable")
                or item.get("port")
                or ""
            ).strip()
            b_aliases = _memory_aliases(b_array) if b_array else set()
            card = slot.get("current_target_causal_action_card") or {}
            evidence = (slot.get("evidence") or {}).get("diagnostic_evidence") or {}
            slot_loop_uid = str(card.get("loop_uid") or "").strip()
            slot_group_key = str(card.get("slot_group_key") or "").strip()
            slot_func = str(slot.get("function_group") or card.get("function_group") or "").strip()
            slot_owner = str(slot.get("normalized_function") or slot_func).strip()
            function_aliases = {
                str(value).strip()
                for value in (slot.get("function_aliases") or [])
                if str(value).strip()
            }
            function_aliases.add(slot_owner)
            normalized_b_func = slot_owner if b_func in function_aliases else b_func
            same_function_owner = bool(
                normalized_b_func and slot_owner and normalized_b_func == slot_owner
            )
            slot_ancestors = {
                str(value)
                for value in (slot.get("ancestor_functions") or [])
                if str(value)
            }
            try:
                slot_line = int(card.get("source_line") or slot.get("source_line") or 0)
            except (TypeError, ValueError):
                slot_line = 0
            allowed_var = str(card.get("allowed_variable") or "").strip()
            access_arrays = {str(x) for x in (card.get("access_arrays") or []) if str(x)}
            slot_families = set(card.get("direct_action_families") or [])
            slot_families.add(str(slot.get("kind") or "").strip())
            loop_scoped_slot = bool(slot.get("loop_features") or slot_loop_uid)
            explicit_loop_mismatch = bool(
                loop_scoped_slot
                and b_lines
                and slot_line
                and slot_line not in b_lines
            )

            source_owned_match, source_owned_reason = _source_owned_loop_match(slot, item)
            if source_owned_match and source_owned_reason:
                reasons.append(source_owned_reason)
            if (
                source_contained_descendant_match(slot, item)
            ):
                reasons.append(
                    "reported_source_contained_descendant_loop"
                )

            if same_function_owner and b_loop_uid and (
                slot_loop_uid == b_loop_uid or b_loop_uid in slot_group_key
            ):
                reasons.append("same_report_loop")
            elif same_function_owner and slot_line and slot_line in b_lines:
                reasons.append("same_report_source_line")
            elif same_function_owner and b_loop and slot_group_key.endswith(f"|{b_loop}"):
                reasons.append("same_named_loop")
            elif same_function_owner and b_loop:
                slot_label = slot_group_key.rsplit("|", 1)[-1] if "|" in slot_group_key else ""
                slot_label = slot_label.replace("label:", "")
                fused_parts = {part for part in re.split(r"[_+:/]+", b_loop) if part}
                slot_label_digits = re.sub(r"\D+", "", slot_label)
                if slot_label and (slot_label in fused_parts or (slot_label_digits and slot_label_digits in fused_parts)):
                    reasons.append("same_fused_report_loop")

            source_b_func = re.sub(r"_\d+$", "", b_func)
            hot_function_match = bool(
                b_func
                and (
                    slot_func in {b_func, source_b_func}
                    or b_func in slot_ancestors
                    or source_b_func in slot_ancestors
                )
            )
            if btype == "high_latency_function_instance" and hot_function_match:
                if loop_scoped_slot:
                    reasons.append(
                        "same_reported_hot_function_loop"
                        if slot_func in {b_func, source_b_func}
                        else "reported_hot_function_descendant_loop"
                    )
                elif slot_families & {"dataflow", "inline", "stream"}:
                    reasons.append("same_function_structure_scope")

            if b_aliases:
                if same_function_owner and allowed_var in b_aliases:
                    reasons.append("same_report_array")
                elif same_function_owner and access_arrays & b_aliases:
                    reasons.append("same_loop_access_array")
            if (
                allowed_var
                and same_function_owner
                and (
                    causal_bundle_binding_flow
                    or btype == "reported_material_loop"
                )
            ):
                for source_array in material_loop_access_arrays(item):
                    if (
                        allowed_var == source_array
                        or _memory_name_matches(source_array, allowed_var)
                        or _memory_name_matches(allowed_var, source_array)
                    ):
                        reasons.append(
                            "same_bottleneck_descendant_access_array"
                        )
                        break
            if same_function_owner and slot_families & {"dataflow", "inline", "stream"}:
                reasons.append("same_function_structure_scope")
            if (
                btype == "reported_material_loop"
                and not b_lines
                and same_function_owner
                and (slot.get("loop_features") or access_arrays)
                and slot_families & {"pipeline", "unroll", "loop_flatten"}
            ):
                reasons.append("same_function_material_loop_fallback")

            for detail in evidence.get("items") or []:
                if not isinstance(detail, dict):
                    continue
                if (
                    not explicit_loop_mismatch
                    and same_function_owner
                    and b_loop_uid
                    and str(detail.get("loop_uid") or "") == b_loop_uid
                ):
                    reasons.append("diagnostic_loop_match")
                if (
                    not explicit_loop_mismatch
                    and same_function_owner
                    and b_loop
                    and str(detail.get("source_loop") or detail.get("loop") or "") == b_loop
                ):
                    reasons.append("diagnostic_loop_label_match")
                detail_array = str(detail.get("array") or detail.get("source_array") or detail.get("report_array") or "")
                if same_function_owner and b_aliases and detail_array in b_aliases:
                    reasons.append("diagnostic_array_match")

            return bool(reasons), sorted(set(reasons))

        def action_bucket_families(slot: Dict[str, Any]) -> List[Tuple[str, str]]:
            kind = str(slot.get("kind") or "").strip()
            card = slot.get("current_target_causal_action_card") or {}
            candidate_families = [
                _family_from_text(value)
                for value in (
                    list(slot.get("syntax_examples") or [])
                    + list(slot.get("compile_risk_probe_examples") or [])
                    + (
                        list(
                            slot.get("candidates")
                            or slot.get("candidate_pragmas")
                            or []
                        )
                    )
                )
            ]
            families = list(dict.fromkeys(
                str(value).strip()
                for value in (
                    list(card.get("direct_action_families") or [])
                    + candidate_families
                    + ([kind])
                )
                if str(value or "").strip()
            ))
            family_bucket = {
                "pipeline": "schedule_actions",
                "unroll": "parallelism_actions",
                "array_partition": "bandwidth_actions",
                "array_reshape": "bandwidth_actions",
                "bind_storage": "bandwidth_actions",
                "resource": "bandwidth_actions",
                "interface": "interface_actions",
                "loop_flatten": "structure_actions",
                "dataflow": "structure_actions",
                "inline": "structure_actions",
                "stream": "structure_actions",
                "dependence": "dependence_actions",
            }
            pairs = [
                (family_bucket.get(family, "other_actions"), family)
                for family in families
            ]
            return list(dict.fromkeys(pairs))

        def bucket_allowed_for_bottleneck(bucket: str, item: Dict[str, Any]) -> bool:
            return True

        def slot_action_payload(
            slot: Dict[str, Any],
            reasons: List[str],
            action_family: str,
        ) -> Dict[str, Any]:
            card = slot.get("current_target_causal_action_card") or {}
            evidence = (slot.get("evidence") or {}).get("diagnostic_evidence") or {}
            slot_kind = str(slot.get("kind") or "").strip().lower()
            support_score = float(evidence.get("support_score") or 0.0)
            allowed_var = str(card.get("allowed_variable") or "").strip()
            direct_families = list(card.get("direct_action_families") or [])
            candidate_pragmas = list(
                slot.get("candidates") or slot.get("candidate_pragmas") or []
            )
            candidate_families = {
                _family_from_text(candidate)
                for candidate in candidate_pragmas
                if _family_from_text(candidate)
            }
            identity = (
                {}
            )
            action_kind = str(action_family or identity.get("canonical_family") or slot_kind)
            action_families = [action_kind]
            compile_risk = _slot_compile_risk_payload(
                slot,
                action_families,
                {action_kind},
            )
            memory_targets = [
                target for target in (slot.get("diagnostic_memory_targets") or [])
                if isinstance(target, dict)
            ]
            backing_targets = [
                target for target in memory_targets
                if str(target.get("source_array") or "") == allowed_var
                and str(target.get("report_array") or "") != allowed_var
            ]
            report_exact_targets = [
                target for target in memory_targets
                if str(target.get("report_array") or "") == allowed_var
            ]
            reason_set = set(reasons)
            exact_loop_reasons = {
                "same_report_loop",
                "same_report_source_line",
                "same_named_loop",
                "same_fused_report_loop",
            "same_source_owned_loop_line",
            "same_source_owned_loop_label",
            "same_flattened_source_line",
            "same_flattened_callee_function",
            "diagnostic_loop_match",
            "diagnostic_loop_label_match",
            }
            report_backed_reasons = exact_loop_reasons | {
                "same_report_array",
                "diagnostic_array_match",
            }
            source_backed_reasons = {
                "same_loop_access_array",
                "same_material_loop_access_array",
                "same_bottleneck_descendant_access_array",
                "same_function_structure_scope",
                "same_reported_hot_function_loop",
                "reported_hot_function_descendant_loop",
                "reported_source_contained_direct_descendant_loop",
                "reported_source_contained_descendant_loop",
            }
            if reason_set & report_backed_reasons:
                evidence_tier = "report_backed"
            elif (
                reason_set
                & {
                    "same_reported_hot_function_loop",
                    "reported_hot_function_descendant_loop",
                    "reported_source_contained_direct_descendant_loop",
                    "reported_source_contained_descendant_loop",
                }
                and action_kind in {"pipeline", "unroll", "loop_flatten"}
            ):
                evidence_tier = "source_backed"
            elif reason_set & source_backed_reasons and action_kind in {
                "array_partition",
                "array_reshape",
                "bind_storage",
                "resource",
                "interface",
                "loop_flatten",
                "dataflow",
                "inline",
                "stream",
            }:
                evidence_tier = "source_backed"
            else:
                evidence_tier = "unknown_probe"
            return {
                key: value
                for key, value in {
                    "slot_id": slot.get("slot_id"),
                    "kind": action_kind,
                    "canonical_family": identity.get("canonical_family"),
                    "canonical_families": identity.get("canonical_families"),
                    "canonical_family_source": identity.get("canonical_family_source"),
                    "slot_kind": identity.get("slot_kind"),
                    "location": slot.get("location"),
                    "source_loop_identity": slot.get("source_loop_identity") or {},
                    "source_confirmed_nested_loop": (
                        _loop_flatten_structurally_legal(slot)
                        if action_kind == "loop_flatten"
                        else None
                    ),
                    "nested_loop_count": (
                        int((slot.get("loop_features") or {}).get("nested_loop_count") or 0)
                        if action_kind == "loop_flatten"
                        else None
                    ),
                    "role": card.get("causal_role"),
                    "direct_action_families": action_families,
                    "allowed_variable": card.get("allowed_variable"),
                    "physical_slot_id": slot.get("physical_slot_id"),
                    "array_instance_dimension": slot.get(
                        "array_instance_dimension"
                    ),
                    "diagnostic_memory_targets": memory_targets[:3],
                    "source_backing_array_for_report_name": bool(backing_targets),
                    "report_name_exact_array": bool(report_exact_targets),
                    "access_arrays": card.get("access_arrays") or [],
                    "loop_depth": (
                        (slot.get("loop_features") or {}).get("depth")
                        or slot.get("loop_depth")
                    ),
                    "parameter_envelope": card.get("parameter_envelope") or slot.get("mechanism_relaxation_policy"),
                    "compile_risk": compile_risk,
                    "support_score": support_score,
                    "memory_evidence_status": evidence.get("memory_evidence_status"),
                    "match_reasons": reasons,
                    "evidence_tier": evidence_tier,
                    "exact_loop_match": bool(reason_set & exact_loop_reasons),
                    "extension_eligible": evidence_tier in {"report_backed", "source_backed"},
                }.items()
                if value not in (None, "", [], {})
            }

        raw_bottleneck_by_key: Dict[str, Dict[str, Any]] = {}
        for item in list(full_diagnostics.get("causal_bottlenecks") or []) + list(full_diagnostics.get("bottlenecks") or []):
            if not isinstance(item, dict):
                continue
            key = diag_key(item)
            if key in raw_bottleneck_by_key:
                raw_bottleneck_by_key[key] = merge_bottleneck_records(
                    raw_bottleneck_by_key[key],
                    item,
                )
            else:
                raw_bottleneck_by_key[key] = item
        effective = full_diagnostics.get("effective_baseline") or {}
        for loop_record in effective.get("loop_metrics") or []:
            if not isinstance(loop_record, dict):
                continue
            scope = loop_record.get("scope") or {}
            metrics = loop_record.get("metrics") or {}
            criticality = loop_record.get("top_latency_criticality") or {}
            impact = impact_from_criticality(criticality)
            if impact <= 0.0 and criticality.get("status") != "MATERIAL":
                continue
            loop_name = scope.get("loop") or ""
            synthetic = {
                "type": "reported_material_loop",
                "scope": scope,
                "loop": loop_name,
                "achieved_ii": metrics.get("achieved_ii"),
                "target_ii": metrics.get("target_ii"),
                "latency_max": metrics.get("latency_max"),
                "tripcount": metrics.get("tripcount"),
                "top_latency_criticality": criticality,
                "candidate_mechanisms": [
                    "pipeline_or_ii_tuning",
                    "bounded_unroll_or_parallelism",
                    "supporting_memory_bandwidth_for_arrays_used_by_this_loop",
                ],
                "confidence": "medium",
            }
            key = diag_key(synthetic)
            if key in raw_bottleneck_by_key:
                raw_bottleneck_by_key[key] = merge_bottleneck_records(
                    raw_bottleneck_by_key[key],
                    synthetic,
                )
            else:
                raw_bottleneck_by_key[key] = synthetic
        raw_bottlenecks = list(raw_bottleneck_by_key.values())
        raw_bottlenecks.sort(key=bottleneck_sort_key)

        graph: List[Dict[str, Any]] = []
        for item in raw_bottlenecks[:10]:
            buckets: Dict[str, List[Dict[str, Any]]] = {
                "schedule_actions": [],
                "parallelism_actions": [],
                "bandwidth_actions": [],
                "interface_actions": [],
                "structure_actions": [],
                "dependence_actions": [],
                "other_actions": [],
            }
            for slot in context_slots:
                matched, reasons = slot_bottleneck_match(slot, item)
                if not matched:
                    continue
                reason_set = set(reasons)
                loop_reason = any(
                    reason in reason_set
                    for reason in {
                        "same_report_loop",
                        "same_report_source_line",
                        "same_named_loop",
                        "same_fused_report_loop",
                        "same_source_owned_loop_line",
                        "same_source_owned_loop_label",
                        "diagnostic_loop_match",
                        "diagnostic_loop_label_match",
                        "same_function_structure_scope",
                        "same_function_material_loop_fallback",
                        "same_reported_hot_function_loop",
                        "reported_hot_function_descendant_loop",
                        "reported_source_contained_direct_descendant_loop",
                        "reported_source_contained_descendant_loop",
                    }
                )
                array_reason = any(
                    reason in reason_set
                    for reason in {
                        "same_report_array",
                        "same_loop_access_array",
                        "same_material_loop_access_array",
                        "same_bottleneck_descendant_access_array",
                        "diagnostic_array_match",
                    }
                )
                for bucket, action_family in action_bucket_families(slot):
                    if not bucket_allowed_for_bottleneck(bucket, item):
                        continue
                    if bucket in {"schedule_actions", "parallelism_actions", "structure_actions"} and not loop_reason:
                        continue
                    if bucket in {"bandwidth_actions", "interface_actions"} and not (
                        array_reason or loop_reason
                    ):
                        continue
                    buckets[bucket].append(
                        slot_action_payload(slot, reasons, action_family)
                    )
            for bucket_name, actions in buckets.items():
                actions.sort(key=_prompt_action_priority)
                if bucket_name == "bandwidth_actions":
                    bucket_limit = 16
                elif bucket_name == "interface_actions":
                    bucket_limit = 8
                else:
                    bucket_limit = 8
                buckets[bucket_name] = (
                    actions[:bucket_limit]
                )
            btype = str(item.get("type") or "")
            if btype == "memory_port":
                bandwidth_actions = buckets.get("bandwidth_actions") or []
                has_source_path_binding = any(
                    action.get("source_backing_array_for_report_name")
                    for action in bandwidth_actions
                )
                if has_source_path_binding:
                    for action in bandwidth_actions:
                        if (
                            action.get("report_name_exact_array")
                            and not action.get("source_backing_array_for_report_name")
                        ):
                            action["alias_evidence"] = "lexical_report_name_shadowed_by_source_access_path"
                            action["evidence_tier"] = "unknown_probe"
                            action["extension_eligible"] = False
                    bandwidth_actions.sort(key=_prompt_action_priority)
            has_bound_actions = any(buckets.values())
            related_types = {
                str(x)
                for x in list(item.get("related_types") or []) + [btype]
                if str(x or "").strip()
            }
            gid = f"B{len(graph):02d}"
            scope = item.get("scope") or {}
            b_func = str(scope.get("function") or "").strip()
            b_loop_uid = str(scope.get("loop_uid") or "").strip()
            b_access_arrays = sorted(material_loop_access_arrays(item))
            unresolved_limiters: List[Dict[str, Any]] = []
            source_transform_hints: List[str] = []
            if not has_bound_actions:
                unresolved_limiters.append({
                    "type": "source_action_binding_missing",
                    "reason": "no legal source loop/array slot could be bound to this reported bottleneck",
                    "policy": "keep the bottleneck visible as unresolved; do not substitute an unrelated slot",
                })
            if any("dependence" in x for x in related_types) and not buckets.get("dependence_actions"):
                unresolved_limiters.append({
                    "type": "carried_dependence",
                    "reason": "no legal dependence pragma slot is exposed for this limiter",
                    "policy": "do not claim schedule or memory support fully resolves this dependence",
                })
                source_transform_hints.extend([
                    "dependency_or_recurrence_reduction",
                    "loop_restructure_if_allowed",
                    "local_buffering_or_reassociation_if_verified",
                ])
            if (
                "interface_port" in related_types
                and not buckets.get("interface_actions")
            ):
                unresolved_limiters.append({
                    "type": "interface_port",
                    "reason": "no local source pragma closure can prove external interface relief",
                    "policy": "use local banking/scheduling only as an explored partial mechanism",
                })
                source_transform_hints.append("interface_or_buffering_restructure_if_verified")
            try:
                achieved_ii_for_transform = int(item.get("achieved_ii") or 0)
            except (TypeError, ValueError):
                achieved_ii_for_transform = 0
            transform_targets = [
                target
                for target in [
                    gid,
                    f"function:{b_func}" if b_func else "",
                    f"loop_uid:{b_loop_uid}" if b_loop_uid else "",
                ]
                if target
            ]
            source_transform_options: List[Dict[str, Any]] = []
            reduction_preflight = next(
                (
                    preflight
                    for slot in context_slots
                    if str(slot.get("function_group") or "") == b_func
                    for preflight in (slot.get("source_transform_preflight") or [])
                    if str(preflight.get("kind") or "") == "reduction_tree"
                    and str(preflight.get("function") or "") == b_func
                ),
                None,
            )
            if (
                btype == "reported_material_loop"
                and achieved_ii_for_transform == 1
                and len(b_access_arrays) >= 3
                and b_func
            ):
                source_transform_hints.extend([
                    "reduction_tree_if_perfect_array_reduction",
                    "local_buffering_if_reduction_reassociation_passes_csim",
                    "loop_interchange_if_reduction_loop_is_not_in_output_index",
                ])
                source_transform_options.extend([
                    {
                        "kind": "reduction_tree",
                        "targets": transform_targets,
                        "parameters": [{"name": "factor", "values": ["4", "8"]}],
                        "access_arrays": b_access_arrays[:6],
                        "mechanism_prior": (
                            "Prefer over plain loop unroll when an II=1 material loop is a perfect array reduction: "
                            "independent partial accumulators shorten the recurrence path while bounded unroll alone "
                            "may preserve the same accumulation dependence."
                        ),
                        "expected_report_effect": (
                            "reduce reduction depth and material-loop latency; factor 4 is the lower-risk anchor and "
                            "factor 8 is the aggressive legal probe"
                        ),
                        "risk": "resource growth and reassociation sensitivity; require static legality and CSim",
                        "legality_checks": [
                            "target function contains a perfect three-level loop nest",
                            "innermost body is a single array accumulation lhs += rhs",
                            "exactly one loop variable is absent from lhs indexes and present in rhs",
                            "lhs array is not read in rhs",
                            "CSim must pass before this candidate is scored",
                        ],
                    },
                    {
                        "kind": "local_buffering",
                        "targets": transform_targets,
                        "parameters": [{"name": "factor", "values": ["4", "8"]}],
                        "access_arrays": b_access_arrays[:6],
                        "mechanism_prior": (
                            "Use when the reduction recurrence is legal to reassociate and repeated source accesses "
                            "need partitioned local partial sums; prefer reduction_tree when no reuse or port limiter "
                            "requires an explicit buffer."
                        ),
                        "expected_report_effect": "remove recurrence and memory-port pressure inside the reduction region",
                        "risk": "higher BRAM/register use than reduction_tree; require static legality and CSim",
                        "legality_checks": [
                            "same legality as reduction_tree",
                            "local partial sums must be completely partitioned",
                            "CSim must pass before this candidate is scored",
                        ],
                    },
                    {
                        "kind": "loop_interchange",
                        "targets": transform_targets,
                        "parameters": [],
                        "access_arrays": b_access_arrays[:6],
                        "mechanism_prior": (
                            "Use only when moving the reduction loop changes locality or exposes a more parallel "
                            "innermost loop without violating output-index or dependence constraints."
                        ),
                        "expected_report_effect": "improve locality or expose a legal inner parallel loop",
                        "risk": "may worsen locality or leave the recurrence unchanged; require static legality and CSim",
                        "legality_checks": [
                            "target function contains a perfect three-level loop nest",
                            "innermost body is a single array accumulation lhs += rhs",
                            "the reduction variable is not used in lhs indexes",
                            "CSim must pass before this candidate is scored",
                        ],
                    },
                ])
            elif (
                any("dependence" in x for x in related_types)
                and b_func
            ):
                source_transform_options.append({
                    "kind": "local_buffering",
                    "targets": transform_targets,
                    "parameters": [{"name": "factor", "values": ["2", "4"]}],
                    "access_arrays": b_access_arrays[:6],
                    "legality_checks": [
                        "only execute if static analysis proves a legal local-buffer or reduction-reassociation region",
                        "do not transform function-call bodies or pointer-aliasing regions without a matched primitive",
                        "CSim must pass before this candidate is scored",
                    ],
                })
            primitive_actions = [
                action
                for actions in buckets.values()
                for action in actions
                if isinstance(action, dict)
            ]
            criticality = item.get("top_latency_criticality") or {}
            bottleneck_impact = impact_from_criticality(criticality)
            target_causal_bundles = (
                _target_causal_bundle_candidates(
                    buckets,
                    parent_impact_ratio=bottleneck_impact,
                )
            )
            supported_actions = [
                action
                for action in primitive_actions
                if action.get("extension_eligible")
            ]
            unknown_probe_actions = [
                action
                for action in primitive_actions
                if action.get("evidence_tier") == "unknown_probe"
            ]
            exact_loop_actions = [
                action
                for action in primitive_actions
                if action.get("exact_loop_match")
                and str(action.get("kind") or "") in {"pipeline", "unroll", "loop_flatten"}
            ]
            report_memory_actions = [
                action
                for action in supported_actions
                if action.get("evidence_tier") == "report_backed"
                and str(action.get("kind") or "") in {
                    "array_partition",
                    "array_reshape",
                    "bind_storage",
                    "resource",
                }
            ]
            hot_function_loop_actions = [
                action
                for action in supported_actions
                if btype == "high_latency_function_instance"
                and str(action.get("kind") or "") in {"pipeline", "unroll", "loop_flatten"}
                and set(action.get("match_reasons") or [])
                & {"same_reported_hot_function_loop", "reported_hot_function_descendant_loop"}
            ]
            anchor_actions = [
                action
                for action in exact_loop_actions
                if action.get("evidence_tier") in {"report_backed", "source_backed"}
            ] + report_memory_actions + hot_function_loop_actions
            anchor_transform_kinds = [
                str(option.get("kind") or "")
                for option in source_transform_options
                if isinstance(option, dict) and str(option.get("kind") or "")
            ]
            loop_limiter = bool(
                btype in {"reported_material_loop", "high_latency_unpipelined_loop"}
                or "ii" in btype
                or "schedule" in btype
            )
            memory_parallelism_core = bool(
                btype == "memory_port"
                and achieved_ii_for_transform > 1
                and buckets.get("parallelism_actions")
                and not buckets.get("schedule_actions")
            )
            if loop_limiter and not exact_loop_actions:
                unresolved_limiters.append({
                    "type": "exact_loop_action_missing",
                    "reason": "no legal schedule/parallelism/flatten slot exactly matches the reported loop",
                    "policy": "do not use same-function fallback actions as a causal anchor",
                })
            causal_bundle_selection_policy = (
                "Evaluate target_causal_bundles before isolated primitives. A bundle transfers the "
                "parent bottleneck impact to source-contained compute loops and their source-accessed "
                "memory support. Prefer a schedule/parallelism bundle over outer LOOP_FLATTEN when "
                "flatten does not remove the diagnosed limiter. The bundles contain no required "
                "closure or parameter answer; independently choose the final subset and parameters."
                if target_causal_bundles
                else ""
            )
            graph_item = {
                "bottleneck_id": gid,
                "bottleneck": clean_bottleneck(item),
                "legal_action_closure": {
                    key: value for key, value in buckets.items() if value
                },
                "target_causal_bundles": target_causal_bundles,
                "action_space_view": (
                    "primitive_target_bundle_no_dse_closure"
                ),
                "selection_policy": causal_bundle_selection_policy or (
                    (
                        "For an already-pipelined composite loop with achieved II above target and an explicit memory-port "
                        "limiter, the high-performance core is bounded parallelism on exact member loops plus report/source-"
                        "backed bandwidth. LOOP_FLATTEN does not add memory ports and must not replace this core; use it only "
                        "when no exact bounded parallelism action is exposed."
                        if memory_parallelism_core
                        else
                        "For a memory_port bottleneck, use report-linked bandwidth as core support. If schedule_actions are "
                        "exposed for the same access path, the high-performance core closure is schedule plus bandwidth; "
                        "parallelism_actions are optional support and never replace that core. Prefer source-level backing "
                        "arrays when source_backing_array_for_report_name=true; report-name exact actions may be Vitis internal names."
                    )
                    if btype == "memory_port"
                    else (
                        "For a reported material loop, choose the family by its current state: if achieved II is already 1, "
                        "prefer bounded parallelism or supporting memory only when exposed; if II is above target, prefer the "
                        "limiting schedule/bandwidth/dependence closure."
                    )
                    if btype == "reported_material_loop"
                    else (
                        "For a high-latency unpipelined loop, minimal_core should try one legal schedule action "
                        "on that exact loop first. Add same-loop bandwidth support only when report-linked or "
                        "source-access arrays are exposed; use unroll only as a follow-up probe after the schedule action."
                    )
                    if btype == "high_latency_unpipelined_loop"
                    else (
                        "For an achieved-II bottleneck, do not add a redundant PIPELINE pragma if the baseline already has "
                        "the same pipeline intent; pair schedule with the limiting memory/dependence action when exposed."
                    )
                    if "ii" in btype
                    else "Choose only actions in this closure whose family directly matches the diagnosed limiter."
                ),
                "actionability": {
                    "actionable": bool(supported_actions or anchor_transform_kinds),
                    "anchor_eligible": bool(anchor_actions or anchor_transform_kinds),
                    "anchor_slot_ids": list(dict.fromkeys(
                        str(action.get("slot_id") or "")
                        for action in anchor_actions
                        if str(action.get("slot_id") or "")
                    )),
                    "anchor_transform_kinds": anchor_transform_kinds,
                    "supported_action_count": len(supported_actions),
                    "unknown_probe_action_count": len(unknown_probe_actions),
                    "exact_loop_action_available": bool(exact_loop_actions),
                    "policy": (
                        "report/source-backed actions may extend the anchor; at most one unknown probe may be added"
                    ),
                },
            }
            if unresolved_limiters:
                graph_item["unresolved_limiters"] = unresolved_limiters
            if source_transform_hints:
                graph_item["source_transform_hints"] = sorted(set(source_transform_hints))
            graph.append(graph_item)
            if len(graph) >= 8:
                break
        _rerank_target_causal_bundles(graph)
        return graph

    prompt_mechanism_seed = {}
    prompt_mechanism_frontier = build_mechanism_frontier()
    prompt_bottleneck_action_graph = build_bottleneck_action_graph()
    rag_evidence_projection: List[Dict[str, Any]] = []
    target_bound_evidence_bundles: List[Dict[str, Any]] = []
    canonical_family_audit: Dict[str, Any] = {}
    _synchronize_target_bundle_actionability(prompt_bottleneck_action_graph)
    (
        diagnostic_supported_slot_ids,
        diagnostic_memory_supported_slot_ids,
        top_latency_impact_candidates,
    ) = _merge_target_bundle_diagnostic_rows(
        graph=prompt_bottleneck_action_graph,
        context_slot_by_id=context_slot_by_id,
        diagnostic_supported_slot_ids=diagnostic_supported_slot_ids,
        diagnostic_memory_supported_slot_ids=diagnostic_memory_supported_slot_ids,
        top_latency_impact_candidates=top_latency_impact_candidates,
    )
    prompt_mechanism_frontier = build_mechanism_frontier()
    if evidence_cards:
        prompt_bottleneck_action_graph, rag_evidence_projection = (
            _project_rag_evidence_to_action_graph(
                evidence_cards,
                prompt_bottleneck_action_graph,
                preserve_group_ids=True,
                # Bind evidence against the complete source/report-derived legal
                # universe.  Visibility remains controlled by the shared action
                # graph; retrieval cannot create or promote target actions.
                target_slot_catalog=slot_desc,
            )
        )
        target_bound_evidence_bundles = _build_target_bound_evidence_bundles(
            evidence_cards,
            prompt_bottleneck_action_graph,
            rag_evidence_projection,
            limit=3,
        )

    def build_llm_prefix_bundle_contract() -> Dict[str, Any]:
        return {}

    prompt_llm_prefix_bundle_contract = build_llm_prefix_bundle_contract()

    def build_llm_multi_bottleneck_contract() -> Dict[str, Any]:
        return {}

    prompt_llm_multi_bottleneck_contract = build_llm_multi_bottleneck_contract()

    def build_llm_config_vector_contract() -> Dict[str, Any]:
        return {}

    prompt_llm_config_vector_contract = build_llm_config_vector_contract()

    def unmatched_nonbandwidth_limiters() -> List[Dict[str, Any]]:
        unresolved: List[Dict[str, Any]] = []
        seen_unresolved: set[Tuple[str, str, str, str]] = set()
        for item in list(full_diagnostics.get("causal_bottlenecks") or []) + list(full_diagnostics.get("bottlenecks") or []):
            if not isinstance(item, dict):
                continue
            btype = str(item.get("type") or "").strip()
            if not ("dependence" in btype or btype == "interface_port"):
                continue
            matched = False
            for graph_item in prompt_bottleneck_action_graph:
                bottleneck = graph_item.get("bottleneck") or {}
                related = {str(x) for x in (bottleneck.get("related_types") or []) if str(x)}
                related.add(str(bottleneck.get("type") or ""))
                closure = graph_item.get("legal_action_closure") or {}
                if btype not in related and not ("dependence" in btype and any("dependence" in x for x in related)):
                    continue
                if "dependence" in btype and closure.get("dependence_actions"):
                    matched = True
                    break
                if btype == "interface_port":
                    matched = bool(closure.get("structure_actions") or closure.get("bandwidth_actions"))
                    break
            if not matched:
                scope = item.get("scope") or {}
                unresolved_key = (
                    btype,
                    str(scope.get("loop_uid") or ""),
                    str(item.get("loop") or scope.get("loop") or ""),
                    str(item.get("array") or item.get("variable") or ""),
                )
                if unresolved_key in seen_unresolved:
                    continue
                seen_unresolved.add(unresolved_key)
                unresolved.append({
                    "type": btype,
                    "loop": item.get("loop") or scope.get("loop"),
                    "loop_uid": scope.get("loop_uid"),
                    "array": item.get("array") or item.get("variable"),
                    "policy": "mark unresolved; do not clear same-bottleneck legal memory/schedule/structure candidates",
                })
        return unresolved

    unresolved_nonbandwidth_limiters = unmatched_nonbandwidth_limiters()
    rag_mechanism_priors = (
        _compact_rag_mechanism_priors(evidence_cards, limit=8)
    )
    historical_dse_documents = _compact_historical_dse_documents(
        evidence_cards,
        limit=3,
    )
    if prompt_mechanism_frontier:
        frontier_slot_ids = {
            str(sid)
            for group in prompt_mechanism_frontier
            for sid in (group.get("seed_slot_ids") or [])
            if str(sid)
        }
        frontier_slot_ids.update(
            str(action.get("slot_id"))
            for group in prompt_bottleneck_action_graph
            for actions in (group.get("legal_action_closure") or {}).values()
            for action in actions
            if str(action.get("slot_id") or "")
        )
        if frontier_slot_ids:
            context_slots = [
                slot for slot in context_slots
                if str(slot.get("slot_id") or "") in frontier_slot_ids
            ]
            allowed_prompt_slot_ids = [
                sid for sid in allowed_prompt_slot_ids
                if str(sid) in frontier_slot_ids
            ]

    def prune_mechanism_seed_to_context_slots(seed: Dict[str, Any]) -> Dict[str, Any]:
        if not seed:
            return {}
        exposed_ids = {
            str(slot.get("slot_id") or "").strip()
            for slot in context_slots
            if str(slot.get("slot_id") or "").strip()
        }
        if not exposed_ids:
            return {}

        def keep_actions(actions: Any) -> List[Dict[str, Any]]:
            return [
                action
                for action in (actions or [])
                if isinstance(action, dict)
                and str(action.get("slot_id") or "").strip() in exposed_ids
            ]

        out = dict(seed)
        for key in ("priority_slot_ids", "seed_slot_ids", "core_slot_ids_priority_order"):
            if key in out:
                out[key] = [
                    str(sid)
                    for sid in (out.get(key) or [])
                    if str(sid).strip() in exposed_ids
                ]
        for key in ("core_actions", "required_support_actions", "optional_actions"):
            if key in out:
                out[key] = keep_actions(out.get(key))
        if not (out.get("priority_slot_ids") or out.get("core_actions")):
            return {}
        return {
            key: value
            for key, value in out.items()
            if value not in (None, "", [], {})
        }

    prompt_mechanism_seed = prune_mechanism_seed_to_context_slots(prompt_mechanism_seed)
    if not (prompt_bottleneck_action_graph or prompt_mechanism_frontier):
        prompt_mechanism_seed = {}

    dse_anchor_nomination: Dict[str, Any] = {}
    dse_anchor_eligible = bool(
        dse_anchor_nomination.get("status")
        == "eligible_same_target_dse_anchor"
    )
    prompt_mode_label = (
        prompt_ablation_mode
    )

    context_json = {
        "task": {
            "kernel_id": kernel_id,
            "top_function": top_func,
            "strategy": {
                "kb": kb_label,
                "query": query_mode,
                "retrieval": retrieval_mode,
                "validation": validate_mode,
                "selection_policy": selection_policy,
            },
        },
        "ablation_modes": (
            {
                "slot_ablation_mode": slot_ablation_mode,
                "prompt_ablation_mode": prompt_mode_label,
                "action_surface_mode": action_surface_mode,
                "mainline_unchanged": False,
            }
        ),
        "baseline_summary": baseline_summary,
        "baseline_diagnostics": prompt_baseline_diagnostics,
        "prompt_flow": (
            {}
        ),
        "mechanism_seed": prompt_mechanism_seed,
        "mechanism_frontier": prompt_mechanism_frontier,
        "bottleneck_action_graph": prompt_bottleneck_action_graph,
        "llm_prefix_bundle_contract": prompt_llm_prefix_bundle_contract,
        "llm_multi_bottleneck_contract": prompt_llm_multi_bottleneck_contract,
        "llm_config_vector_contract": prompt_llm_config_vector_contract,
        "unresolved_limiters": unresolved_nonbandwidth_limiters[:8],
        "frontier_portfolio_policy": (
            (
            {
                "named_ablation": prompt_mode_label,
                "primary_metric": "llm_only_best_retained_speedup",
                "max_frontier_groups": 10,
                "max_variants": (
                    1
                ),
                "max_pragmas_per_variant": configuration_pragma_cap,
                "coverage_goal": (
                    "LLM emits exactly one complete cumulative QoR configuration. It locks the strongest "
                    "legal anchor, then appends only justified non-conflicting residual actions in the "
                    "same pragma list."
                ),
                "variant_contract": [
                    "Return one cumulative_qor config containing the complete pragma list for synthesis; never return alternatives in one generation",
                    "Choose the anchor by bottleneck impact and exact target binding; RAG provides mechanism, parameter, and risk priors but cannot override target diagnostics",
                    "Keep the required anchor unchanged; optional_extension_group_ids are ranked opportunities, not a coverage quota",
                    "Append an extension only when its legal non-conflicting actions are expected to reduce residual latency; unresolved groups are never padding",
                    "When banking dimension or factor is ambiguous, choose one defensible option in this generation; independent best-of-3 samples provide alternatives",
                ],
                "forbidden_main_metric_help": [
                    "verified_expander variants",
                    "deterministic expert variants",
                    "single_fallback variants",
                    "precomputed strongest closure recipes",
                    "task-specific kernel-name rules",
                ],
            }
            )
        ),
        "slot_candidates": context_slots,
        "current_target_causal_action_cards": (
            current_target_causal_action_cards[:24]
        ),
        "unknown_high_impact_action_candidates": (
            []
        ),
        "critical_loop_candidate_slot_ids": critical_loop_candidate_slot_ids,
        "memory_support_candidate_slot_ids": [
            x.get("slot_id") for x in context_slots if x.get("slot_role") == "memory_support_candidate"
        ],
        "diagnostic_supported_slot_ids": diagnostic_supported_slot_ids,
        "diagnostic_memory_supported_slot_ids": diagnostic_memory_supported_slot_ids,
        "diagnostic_memory_access_path_slot_ids": diagnostic_memory_access_path_slot_ids,
        "diagnostic_weak_memory_slot_ids": diagnostic_weak_memory_slot_ids,
        "diagnostic_unknown_memory_slot_ids": (
            diagnostic_unknown_memory_slot_ids
        ),
        "diagnostic_low_impact_slot_ids": diagnostic_low_impact_slot_ids,
        "top_latency_impact_candidates": _preserve_target_bundle_top_candidates(
            top_latency_impact_candidates,
            prompt_bottleneck_action_graph,
            non_bundle_limit=6,
        ),
        "target_selection_policy": (
            (
                "Reject only proven LOW targets. Rank MATERIAL targets by conservative top-latency impact, "
                "then use causal diagnostic support. UNKNOWN remains eligible but must have a concrete causal hypothesis. "
                "Pragma count and slot count are consequences of the selected mechanism, never optimization targets."
            )
        ),
        "anchor_selection_policy": (
            (
            {}
            )
        ),
        "transferable_qor_audit": (
            {}
        ),
        "qor_supported_slot_ids": [x.get("slot_id") for x in context_slots if (x.get("evidence") or {}).get("kg_positive_qor")],
        "kg_backed_slot_ids": kg_backed_slot_ids,
        "critical_sweep_seed": (
            prompt_critical_sweep_seed
        ),
        "mechanism_bundles": (
            mechanism_bundles_for_context
        ),
        "mechanism_bundle_policy": (
            mechanism_bundle_policy
        ),
        "negative_selection_hints": negative_selection_hints,
        "action_space_audit": {
            "valid": True,
            "source_bounded_selected_slot_ids": source_bounded_selected_slot_ids,
            "same_target_direct_qor_legal_actions": direct_dse_legal_action_audit,
            "canonical_family_audit": canonical_family_audit,
            "filtered_examples": filtered_action_examples[:24],
            "policy": "Only sanitizer-accepted examples are exposed; effective-baseline-dominated families are removed.",
            "compile_risk_policy": {
                "pipeline_ii1_low_tripcount_max": 64,
                "pipeline_ii1_high_tripcount_min_exclusive": 256,
                "high_risk_signals": [
                    "outer_or_top_loop",
                    "nested_loop_context",
                    "multi_array_access_count_ge_4",
                    "unknown_or_symbolic_tripcount",
                    "baseline_reported_unpipelined",
                    "memory_bound_loop",
                    "diagnostic_complete_unroll_risk",
                    "full_unroll_unknown_or_symbolic_tripcount",
                    "full_unroll_tripcount_gt_16",
                    "high_unroll_factor_ge_8",
                ],
                "unroll_high_factor_threshold": 8,
                "policy": (
                    "Compile/resource risk is advisory for the R4.8 pass@1 policy. A statically legal PIPELINE II=1 "
                    "or bounded high-factor UNROLL may be selected when it directly addresses the current target's "
                    "highest-impact limiter. Structural legality, baseline dominance, conflicts, static tripcount "
                    "bounds, and slot parameter envelopes remain hard constraints; synthesis measures the risk."
                ),
                "selection_gate": (
                    "advisory_synthesis_measured"
                ),
            },
            "hard_rules": [
                "Reject a PIPELINE target no stronger than the effective baseline target II.",
                "Reject conflicting PIPELINE or UNROLL parameterizations on the same loop.",
                "Reject UNROLL factors above a proven static tripcount.",
                "Reject slots whose conservative top-latency impact upper bound is LOW; UNKNOWN criticality remains selectable.",
                "Do not impose a pragma-count or slot-count cap unless max_total_pragmas is explicitly positive.",
            ],
            "legal_combinations": "PIPELINE plus UNROLL and loop plus memory support remain legal when each action is independently causal and slot-valid.",
        },
        "rag_mechanism_priors": (
            []
        ),
        "evidence_cards": (
            []
        ),
        "historical_dse_documents": historical_dse_documents,
        "chunk_continuity_policy": (
            "Returned chunks carry zero-based half-open source-view token/character offsets. "
            "For the same historical parent and view_sha256, chunk_order gives source order; "
            "intersecting ranges contain repeated context, and consecutive token ranges connect. "
            "Missing neighbors indicate unavailable text. Overlapping chunks from one parent describe one DSE point."
        ),
        "rag_evidence_projection": rag_evidence_projection,
        "target_bound_evidence_bundles": target_bound_evidence_bundles,
        "target_bound_evidence_policy": (
            "Positive RAG evidence is rebound onto current-target legal slot_ids by causal role. "
            "It is a non-exclusive mechanism/QoR prior: target diagnostics, target_causal_bundles, "
            "and cumulative_coverage_contract remain the primary action surface. Do not drop legal "
            "current-target companion schedule, parallelism, banking, interface, or structure slots "
            "only because they are absent from a retrieved card. Historical documents retain source "
            "pragma lists and paired QoR as experience. Learn useful configurations and parameter choices "
            "from that experience, check their applicability to the current source and legal slots, "
            "and emit the complete target configuration in fills."
        ),
        "evidence_policy": (
            (
                "Learn from the historical pragma configurations and their paired QoR. "
                "Use the current source, bottlenecks and legal slots to choose applicable actions and parameters. "
                "A supported target configuration may match a successful historical configuration."
                if same_target_dse_cards
                else (
                    "Raw retrieved directives and action closures are omitted. Source QoR polarity and target applicability "
                    "are separate; a positive card supports only a causal family that the current target diagnostics justify."
                )
            )
        ),
        "same_target_dse_policy": (
            {
                "enabled": True,
                "regime": "dataset_seen",
                "evidence_ids": [
                    str(card.get("evidence_id") or "")
                    for card in same_target_dse_cards
                    if str(card.get("evidence_id") or "")
                ],
                "use": (
                    "full legal closure may nominate the anchor; otherwise retain diagnostics B00"
                    if dse_anchor_eligible
                    else "empirical configuration-role and parameter prior"
                ),
                "mapping_gate": "each chosen action must map to a current report/source-backed legal slot",
                "llm_authorship_required": True,
                "anchor_nomination": (
                    dse_anchor_nomination if dse_anchor_eligible else {}
                ),
            }
            if same_target_dse_cards
            else {}
        ),
    }

    def prune_empty_prompt_values(value: Any) -> Any:
        if isinstance(value, dict):
            compact = {
                key: prune_empty_prompt_values(item)
                for key, item in value.items()
                if item not in (None, "", [], {})
            }
            return {
                key: item
                for key, item in compact.items()
                if item not in (None, "", [], {})
            }
        if isinstance(value, list):
            return [prune_empty_prompt_values(item) for item in value]
        return value

    context_json = prune_empty_prompt_values(context_json)
    context_json = _compact_portfolio_prompt_context(
        context_json,
        target_chars=(
            40000
        ),
        preserve_supported_actions=complete_action_space_flow,
    )
    context_json = _synchronize_graph_slots(context_json, context_slots)
    context_json["target_bound_evidence_bundles"] = (
        _filter_target_bound_evidence_bundles(
            context_json.get("target_bound_evidence_bundles") or [],
            _graph_referenced_slot_ids(
                context_json.get("bottleneck_action_graph") or []
            ),
            limit=3,
        )
    )
    allowed_prompt_slot_ids = list(dict.fromkeys(
        str(slot.get("slot_id") or "").strip()
        for slot in (context_json.get("slot_candidates") or [])
        if isinstance(slot, dict) and str(slot.get("slot_id") or "").strip()
    ))
    context_json["allowed_prompt_slot_ids"] = allowed_prompt_slot_ids
    _finalize_kg_aligned_configuration(context_json)
    _finalize_kg_verified_region(context_json, slot_desc)
    _finalize_kg_witnesses(context_json, slot_desc)
    nest_evidence = _extract_kg_nest_evidence(evidence)
    if nest_evidence:
        # Second retrieval channel (kg_nest.py): loop-nest units retrieved by structure.
        context_json["kg_nest_evidence"] = nest_evidence
    array_evidence = _extract_kg_marker_block(evidence, "HLS_KG_ARRAY_EVIDENCE:")
    if array_evidence:
        # Array access-signature channel (kg_array.py).
        context_json["kg_array_evidence"] = array_evidence
    graphrag_evidence = _extract_kg_marker_block(evidence, "HLS_KG_GRAPHRAG_EVIDENCE:")
    if graphrag_evidence:
        context_json["kg_graphrag_evidence"] = graphrag_evidence  # kg_graphrag.py (baseline)
    subgraph_evidence = _extract_kg_marker_block(evidence, "HLS_KG_SUBGRAPH_EVIDENCE:")
    if subgraph_evidence:
        context_json["kg_subgraph_evidence"] = subgraph_evidence  # kg_gretriever.py (baseline)
    transition_evidence = _extract_kg_marker_block(evidence, "HLS_KG_TRANSITION_EVIDENCE:")
    if transition_evidence:
        context_json["kg_transition_evidence"] = transition_evidence  # kg_transition.py
    coupled_evidence = _extract_kg_marker_block(evidence, "HLS_KG_COUPLED_EVIDENCE:")
    if coupled_evidence:
        context_json["kg_coupled_nest_evidence"] = coupled_evidence  # kg_couple.py
    function_evidence = _extract_kg_marker_block(evidence, "HLS_KG_FUNCTION_EVIDENCE:")
    if function_evidence:
        context_json["kg_function_evidence"] = function_evidence  # kg_func.py
    # Synchronize after the final slot surface is established, including
    # slots outside ranked graph groups. Never filter the legal slots here.
    context_json["rag_evidence_projection"] = _filter_rag_evidence_projection(
        context_json.get("rag_evidence_projection") or [], set(allowed_prompt_slot_ids)
    )
    context_json["cumulative_coverage_contract"] = _cumulative_coverage_contract(
        context_json.get("bottleneck_action_graph") or [],
        allowed_prompt_slot_ids,
        maximum_actions=configuration_pragma_cap,
        anchor_group_id=(
            str(dse_anchor_nomination.get("nominated_group_id") or "")
            if dse_anchor_eligible
            else ""
        ),
        direct_loop_impact_by_uid=(
            _direct_loop_impact_ratios(full_diagnostics)
        ),
        residual_frontier=residual_frontier_flow,
        source_bundle_memory_anchors=structured_evidence_binding_flow,
    )
    context_json["compile_risk_execution_contract"] = {
        "mode": "advisory_risk_with_anchor_eligibility",
        "hard_probe_only_rejection_enabled": False,
        "precedence": (
            "This mode-specific contract governs candidate admission over legacy "
            "probe_only and allowed_variant wording in individual risk records."
        ),
        "anchor_eligibility": (
            "Probe-only actions cannot independently qualify a coverage anchor. "
            "A group may qualify through its existing legal memory-support actions; "
            "this does not certify the safety of its schedule actions."
        ),
        "candidate_execution": (
            "Compile-risk labels are advisory for this mode's complete candidate. "
            "The executor does not delete actions solely for those labels. "
            "Legal selected actions proceed to the fixed synthesis budget."
        ),
        "risk_interpretation": (
            "A larger requested pipeline II does not establish bounded descendant "
            "expansion. Risk labels are neither syntax illegality nor synthesis success."
        ),
    }
    context_json["target_action_surface_contract"] = (
        target_action_surface_contract(
            context_json.get("slot_candidates") or [],
            context_json.get("bottleneck_action_graph") or [],
        )
    )

    sys = (
        "You are a practical Vitis HLS optimization expert. "
        "Your job is to read retrieved HLS reports, directives, QoR deltas, and source slots, "
        "then choose pragmas that are likely to change the current kernel's latency-critical schedule. "
        "You must output one valid JSON object only. No markdown. No explanation outside JSON."
    )
    sys = (
        "You are a practical Vitis HLS C/C++ source-pragma optimization expert. "
        "You are editing marked C/C++ source slots, so every fill value must be a '#pragma HLS ...' source pragma. "
        "The token 'set_directive' is forbidden. Return one valid JSON object only."
    )

    goal_id = {
        "goal_mid_synthesis_safe": "G0_synthesis_safe",
        "goal_mid_throughput": "G1_throughput",
        "goal_mid_throughput_resource_balance": "G2_throughput_resource_balance",
    }[policy]
    prompt_module = get_mid_goal_prompt_module(goal_id)
    sys = str(prompt_module.SYSTEM_PROMPT)
    user = prompt_module.render_user_prompt(context_json).strip()
    user = user.replace(
        "Preserve a compute-memory causal closure when a selected schedule depends on report-matched bandwidth support; omit optional siblings and unrelated buffers.",
        "Preserve the required anchor and add only causal same-limiter support or independent residual actions listed in extension_frontier.",
    )
    extension_rule = (
        "- For the required anchor group, evaluate target_causal_bundles before isolated actions. "
        "Each bundle is a target-source compatibility hypothesis, not a required closure: independently "
        "choose its legal schedule, bounded parallelism, and accessed-array support, including parameters. "
        "Treat structure_alternative slots as alternatives, not substitutes for schedule or bandwidth. "
        "Add independent residual groups only when they are expected to reduce remaining latency."
    )
    pipeline_risk_rule = (
        "- Treat compile/resource risk as an advisory ranking feature, not a pre-LLM exclusion. A statically legal "
        "PIPELINE II=1 or bounded high-factor UNROLL may be used when it directly attacks the selected target limiter "
        "and positive retrieved QoR evidence supports the same bound role. Explain the risk; HLS synthesis measures "
        "success or failure. Check structural legality against the current target slot envelope."
    )
    user += """

ABLATED API_NATIVE_LLM_ONLY_CUMULATIVE_QOR_V1 POLICY
- Objective: maximize post-synthesis latency speedup. Return exactly one complete configuration in {"decision":"optimize|abstain","config":{"name":"cumulative_qor","fills":[{"slot_id":"DP_0000","pragma":"#pragma HLS ..."}],"rationale":"...","frontier_group_ids":["B00"],"expected_effect":"...","source_transform_plan":{"kind":"none","targets":[],"parameters":[],"legality_checks":[]}},"rationale":"...","evidence_ids":["E1"]}. Never return variants[], configs[], candidates[], or top-level fills.
- First select one anchor action set for the actionable bottleneck with the largest diagnosed latency impact and the strongest exact loop/array binding. Target diagnostics decide the site; RAG supplies only transferable mechanism, parameter, and risk priors.
__EXTENSION_RULE__
- When an optional extension is selected, include its complete causal support in the same fills list. Mark unsupported bottlenecks unresolved instead of padding the configuration.
- DATAFLOW and INLINE are extension actions, not standalone anchors, unless the graph also exposes the loop schedule/parallelism actions that make the structural change causal. Mark unsupported bottlenecks unresolved instead of padding the configuration.
- Prefer exact-loop schedule actions and report/source-backed array actions. For an ARRAY_PARTITION/RESHAPE choice, infer the useful dimension from the target access pattern and source declaration before using a cross-kernel RAG prior. When banking supports bounded UNROLL on multiple nested exact members, size its factor for their total concurrent lanes, capped by the slot envelope. For UNROLL, include graph-exposed accessed-array bandwidth support when the action graph indicates it is required.
- For an already-pipelined composite/fused loop with achieved II above target and an explicit memory-port limiter, anchor on bounded UNROLL of the exact member loop(s) plus report/source-backed banking. Do not substitute LOOP_FLATTEN, which changes loop structure but does not add memory ports, unless no exact bounded parallelism action is exposed.
__PIPELINE_RISK_RULE__
- If parameter or banking dimension evidence is ambiguous, choose one defensible legal setting in this generation. Best-of-3 obtains alternatives through independent generations; a single response must not contain an internal portfolio.
- Every pragma must be authored in config.fills. The benchmark does not add, merge, repair, or complete pragmas. HLS only verifies the returned configuration and selects the best independently generated candidate.
- Exclude verified_expander, system expert, deterministic fallback, precomputed closure recipes, repair, and single_fallback from the main metric.
""".replace("__EXTENSION_RULE__", extension_rule).replace(
        "__PIPELINE_RISK_RULE__", pipeline_risk_rule
    ).strip()
    user += (
        "\n- R4.7 target-bundle rule: target_causal_bundles are derived only from the current source and HLS report. "
        "They expose compatible role/slot bindings. Use historical configurations and measured QoR "
        "to inform the actions and parameters selected for current legal slots."
    )
    user += (
        "\n- R4.8 target-bound evidence rule: read CONTEXT_JSON.target_bound_evidence_bundles before selecting a positive-RAG mechanism. "
        "A high-QoR evidence card is a role bundle, not a single-family hint: if you select one bound role, decide whether the same "
        "current bottleneck also needs its bound schedule, parallelism, banking, interface, or structure support slots in the same fills list. "
        "Do not omit a graph-exposed bound companion solely because its compile/resource risk is high; omit it only when current-target "
        "diagnostics show a causal conflict, the role is unnecessary for the selected mechanism, or its slot/parameter is structurally illegal. "
        "If a required role is marked missing, do not invent it; explain the unsupported role in rationale and use only graph-exposed slot_ids."
    )
    if dse_anchor_eligible:
        user += "\n" + """
- DSE direct-evidence rule: same_target_dse_policy.anchor_nomination has passed environment, source, positive-QoR, full-closure, exact-slot, and parameter-legality gates. It is target-specific empirical evidence, not a transferable prior, and therefore overrides diagnostics-only suppression for the mapped actions.
- Use anchor_nomination.capacity_action_plan as the primary highest-QoR configuration hypothesis. Explicitly author each selected plan entry in config.fills; the system does not add it. When the full mapped closure exceeds the 20-action schema capacity, use the complete capacity_action_plan and do not replace its banking actions with weaker diagnostics-only actions.
- Do not drop a mapped banking, interface, resource, schedule, or parallelism action merely because current diagnostics did not independently rediscover that support role: the matched positive target synthesis is direct evidence for the complete mechanism. Current baseline dominance, an invalid slot, or an explicit compile-risk gate may still reject an action.
- The required_group_ids field remains the authoritative anchor. Held-out evidence and fallback_diagnostics_anchor do not receive this direct-evidence precedence.
""".strip()

    options: Dict[str, Any] = {"temperature": float(temperature)}
    if seed is not None:
        options["seed"] = int(seed)
    if int(llm_num_predict or 0) > 0:
        options["num_predict"] = int(llm_num_predict)

    effective_response_format = response_format
    effective_response_format = _single_config_schema_with_coverage(
        response_format,
        context_json.get("cumulative_coverage_contract") or {},
        context_json.get("allowed_prompt_slot_ids") or [],
    )

    llm_raw = client.chat(
        llm_model,
        [{"role": "system", "content": sys}, {"role": "user", "content": user}],
        options=options,
        format=effective_response_format if effective_response_format is not None else "json",
        timeout=None,
    )

    data = _extract_json(llm_raw) or {}
    if isinstance(data, list):
        fills_obj = data
        rationale = ""
    elif isinstance(data, dict):
        rationale = str(data.get("rationale", "")).strip()
        fills_obj = data.get("fills", {})
        if not fills_obj and isinstance(data.get("config"), dict):
            config = data["config"]
            fills_obj = config.get("fills", {})
            config_rationale = str(config.get("rationale", "")).strip()
            if config_rationale and config_rationale not in rationale:
                rationale = (rationale + " " + config_rationale).strip()
    else:
        fills_obj = {}
        rationale = ""

    allowed_slot_ids = [str(x).strip() for x in allowed_prompt_slot_ids if str(x).strip()]
    if isinstance(fills_obj, list):
        fills_raw = _fills_list_to_dict(fills_obj)
    elif isinstance(fills_obj, dict):
        fills_raw = fills_obj
    else:
        fills_raw = {}

    if not fills_raw:
        fills_raw = _parse_slot_pragma_lines(llm_raw, allowed_slot_ids, slot_candidates)
        if fills_raw and not rationale:
            rationale = "Recovered explicit slot/pragma lines from model output."

    fills = sanitize_fills_dse_decided(
        fills_raw if isinstance(fills_raw, dict) else {},
        allowed_slot_ids=allowed_slot_ids,
        slot_rows=priority_rows,
        max_total_pragmas=max_pragmas,
        bounded=bounded_dse,
        mechanism_relaxation=goal_prompt,
    )

    if not fills and not rationale:
        rationale = "Loose prompt returned no valid slot pragma fills."
    return fills, rationale, llm_raw, user


def propose_template_fills_goal_mid_throughput(*args: Any, **kwargs: Any) -> Tuple[Dict[str, str], str, str, str]:
    kwargs["selection_policy"] = "goal_mid_throughput"
    return propose_template_fills_loose(*args, **kwargs)
