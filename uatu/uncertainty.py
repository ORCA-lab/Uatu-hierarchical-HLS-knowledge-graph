from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional


def _clip(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(x)))


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _softmax(xs: List[float], temperature: float = 0.12) -> List[float]:
    if not xs:
        return []
    t = max(float(temperature), 1e-6)
    mx = max(xs)
    exps = [math.exp((x - mx) / t) for x in xs]
    z = sum(exps) or 1.0
    return [e / z for e in exps]


def _entropy01(ps: List[float]) -> float:
    if len(ps) <= 1:
        return 0.0
    h = -sum(p * math.log(max(p, 1e-12)) for p in ps)
    return _clip(h / math.log(len(ps)))


def retrieval_confidence_from_meta(rmeta: Dict[str, Any], *, expected_topk: int = 12) -> Dict[str, Any]:
    """Kernel-level retrieval confidence from ranked evidence.

    The score follows the CRAG/ARES/RAGAS intuition with three
    terms: relevance, ranking margin, and evidence coverage.
    """
    rows = list(rmeta.get("rank_debug") or [])
    if not rows:
        return {
            "confidence": 0.0,
            "uncertainty": 1.0,
            "reason": "no retrieved rank_debug rows",
        }

    def score_of(row: Dict[str, Any]) -> float:
        for key in ("quality_adjusted_score", "hybrid_rank_score", "sparse_rank_score", "dense_rank_score", "hybrid_score", "fused_rrf_score", "rrf_score", "dense_score"):
            v = row.get(key)
            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                return float(v)
        return 0.0

    scores = [score_of(r) for r in rows]
    ps = _softmax(scores)
    p1 = ps[0] if ps else 0.0
    p2 = ps[1] if len(ps) > 1 else 0.0
    prob_margin = _clip(p1 - p2)
    concentration = 1.0 - _entropy01(ps)

    qualities = []
    for r in rows[:expected_topk]:
        q = r.get("quality_score")
        if isinstance(q, (int, float)) and math.isfinite(float(q)):
            qualities.append(_clip((float(q) + 0.25) / 0.90))
    quality_mean = sum(qualities) / len(qualities) if qualities else 0.0

    dense_vals = [float(r.get("dense_score")) for r in rows[: min(5, len(rows))] if isinstance(r.get("dense_score"), (int, float))]
    dense_margin = 0.0
    if len(dense_vals) >= 2:
        dense_margin = _clip((dense_vals[0] - dense_vals[1] + 0.05) / 0.20)

    context_records = list(rmeta.get("context_records") or [])
    context_count_coverage = _clip(len(context_records) / max(1, expected_topk))
    evidence_records = [
        r for r in context_records[:expected_topk]
        if r.get("doc_kind") in {"dsepoint", "design_point"} or r.get("directive_types")
    ]
    designpoint_coverage = _clip(len(evidence_records) / max(1, min(expected_topk, len(context_records) or expected_topk)))
    family_set = {
        str(f).lower()
        for r in context_records[:expected_topk]
        for f in (r.get("directive_types") or [])
        if str(f).strip()
    }
    family_coverage = _clip(len(family_set) / 4.0)
    coverage = _clip(0.50 * context_count_coverage + 0.30 * designpoint_coverage + 0.20 * family_coverage)
    mode_bonus = 0.0  # single query, rank fusion only

    s_rel = _clip(0.55 * p1 + 0.30 * quality_mean + 0.15 * concentration)
    s_margin = _clip(0.70 * prob_margin + 0.30 * dense_margin)
    s_coverage = coverage
    confidence = _clip(0.45 * s_rel + 0.25 * s_margin + 0.30 * s_coverage)
    return {
        "confidence": confidence,
        "uncertainty": 1.0 - confidence,
        "S_rel": s_rel,
        "S_margin": s_margin,
        "S_coverage": s_coverage,
        "top_probability": p1,
        "top_margin": prob_margin,
        "score_concentration": concentration,
        "quality_mean": quality_mean,
        "dense_margin": dense_margin,
        "coverage": coverage,
        "context_count_coverage": context_count_coverage,
        "designpoint_coverage": designpoint_coverage,
        "family_coverage": family_coverage,
        "retrieved_directive_families": sorted(family_set),
        "mode_bonus": mode_bonus,
        "debug_legacy_terms": {
            "p_top": p1,
            "prob_margin": prob_margin,
            "score_concentration": concentration,
            "quality_mean": quality_mean,
            "dense_margin": dense_margin,
            "mode_bonus": mode_bonus,
        },
        "formula": "C_ret=0.45*S_rel+0.25*S_margin+0.30*S_coverage; U_ret=1-C_ret",
    }


def _pragma_family(line: str) -> str:
    s = str(line or "").strip().lower()
    s = re.sub(r"^\s*#\s*pragma\s+hls\s+", "", s)
    m = re.match(r"set_directive_([a-z0-9_]+)", s)
    if m:
        fam = m.group(1)
    else:
        fam = re.split(r"\s+", s.strip(), maxsplit=1)[0]
    aliases = {
        "bind": "bind_storage",
        "bind_op": "bind_op",
        "bind_storage": "bind_storage",
        "loop_flatten": "loop_flatten",
        "array_partition": "array_partition",
        "array_reshape": "array_reshape",
    }
    return aliases.get(fam, fam)


def gemm_static_check_score(static_checks: Optional[Dict[str, Any]] = None, *, unknown_value: float = 0.5) -> Dict[str, Any]:
    """Score GEMM-specific static legality checks.

    Missing checks are treated as unknown rather than passed. These checks are
    deliberately GEMM-specific because source-level tiling/interchange/buffering
    can preserve syntax while breaking reduction coverage or accumulation policy.
    """
    checks = static_checks or {}
    required = [
        "loop_coverage",
        "tile_boundary",
        "shape_consistency",
        "partial_sum_init",
        "accumulation_policy",
        "output_write_policy",
        "dependency_legal",
        "array_bounds",
        "alias_or_inplace_safety",
        "fp_tolerance_policy",
    ]
    weights = {
        "loop_coverage": 0.12,
        "tile_boundary": 0.12,
        "shape_consistency": 0.12,
        "partial_sum_init": 0.12,
        "accumulation_policy": 0.11,
        "output_write_policy": 0.10,
        "dependency_legal": 0.10,
        "array_bounds": 0.09,
        "alias_or_inplace_safety": 0.07,
        "fp_tolerance_policy": 0.05,
    }
    score = 0.0
    eta_unknown = _clip(float(unknown_value))
    missing = []
    failed = []
    passed = []
    for key in required:
        val = checks.get(key)
        if val is True:
            score += weights[key]
            passed.append(key)
        elif val is False:
            failed.append(key)
        else:
            score += weights[key] * eta_unknown
            missing.append(key)
    if failed:
        score = min(score, 0.25)
    return {
        "score": _clip(score),
        "uncertainty": 1.0 if failed else 1.0 - _clip(score),
        "eta_unknown": eta_unknown,
        "passed": passed,
        "failed": failed,
        "missing": missing,
        "required": required,
    }


def _transformation_risk(transform_class: str, families: List[str], rewrite_type: str = "") -> Dict[str, Any]:
    """Calibratable prior risk for the transformation type itself."""
    fams = {str(f).lower() for f in families}
    rw = str(rewrite_type or "").lower()
    algorithmic_markers = {"systolic", "new_accumulation", "algorithmic", "winograd"}
    safe_directives = {"pipeline", "unroll", "array_partition", "array_reshape", "loop_flatten"}
    risky_directives = {"dependence", "dataflow", "interface", "bind_storage", "bind", "resource", "allocation", "inline"}
    if transform_class == "source_rewrite" and any(m in rw for m in algorithmic_markers):
        cls = "algorithmic_rewrite"
        risk = 0.90
    elif transform_class == "source_rewrite":
        cls = "source_level_rewrite"
        risk = 0.72
    elif fams & risky_directives:
        cls = "risky_directive"
        risk = 0.48
    elif fams and fams <= safe_directives:
        cls = "safe_directive_only"
        risk = 0.18
    else:
        cls = transform_class or "unknown_transformation"
        risk = 0.55
    return {
        "risk": risk,
        "risk_class": cls,
        "priors": {
            "safe_directive_only": 0.18,
            "risky_directive": 0.48,
            "source_level_rewrite": 0.72,
            "algorithmic_rewrite": 0.90,
            "unknown_transformation": 0.55,
        },
    }


def generation_uncertainty_from_retrieval(
    *,
    families: List[str],
    rewrite_type: str = "",
    retrieval_meta: Optional[Dict[str, Any]] = None,
    topk: int = 12,
) -> Dict[str, Any]:
    """Single-sample generation uncertainty from support in retrieved evidence.

    Instead of sampling the LLM multiple times, compare the generated
    transformation semantics against retrieved design-point/code evidence.
    """
    rmeta = retrieval_meta or {}
    records = list(rmeta.get("context_records") or [])
    rank_debug = list(rmeta.get("rank_debug") or [])
    rank_by_chunk = {r.get("chunk_id"): r for r in rank_debug if r.get("chunk_id") is not None}

    wanted = {f for f in (str(x).lower() for x in families) if f}
    rw = str(rewrite_type or "").lower()
    if rw:
        if "tile" in rw:
            wanted.add("tiling")
        if "interchange" in rw:
            wanted.add("loop_interchange")
        if "buffer" in rw:
            wanted.add("buffering")
        if "systolic" in rw:
            wanted.add("systolic")
    if not wanted:
        return {
            "uncertainty": 1.0,
            "support": 0.0,
            "supported_families": [],
            "missing_families": [],
            "reason": "no generated transformation semantics to compare against retrieval",
        }

    support_by_family = {f: 0.0 for f in wanted}
    evidence = []
    for rec in records[: max(1, topk)]:
        rank = int(rec.get("rank") or 999)
        rank_weight = 1.0 / math.log2(rank + 1.0)
        dbg = rank_by_chunk.get(rec.get("chunk_id"), {})
        quality = dbg.get("quality_score")
        quality_weight = 1.0 + _clip((float(quality) + 0.25) / 0.90) if isinstance(quality, (int, float)) else 1.0
        rec_fams = {str(x).lower() for x in (rec.get("directive_types") or [])}
        for fam in wanted:
            matched = fam in rec_fams
            if not matched and fam == "bind_storage":
                matched = "bind" in rec_fams or "resource" in rec_fams
            if matched:
                s = rank_weight * quality_weight
                support_by_family[fam] = max(support_by_family[fam], s)
                evidence.append({"family": fam, "rank": rank, "chunk_id": rec.get("chunk_id"), "support": s})

    max_possible = 2.0
    normalized = {k: _clip(v / max_possible) for k, v in support_by_family.items()}
    support = sum(normalized.values()) / max(1, len(normalized))
    supported = sorted([k for k, v in normalized.items() if v > 0.0])
    missing = sorted([k for k, v in normalized.items() if v <= 0.0])
    return {
        "uncertainty": 1.0 - support,
        "support": support,
        "support_by_family": normalized,
        "supported_families": supported,
        "missing_families": missing,
        "evidence": evidence[:10],
        "formula": "U_gen=1-mean_f retrieval_support(f), where support is rank/quality weighted evidence for generated transformation families",
    }


def missing_static_evidence_uncertainty(static_checks: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    checks = static_checks or {}
    indicators = {
        "no_ast_parse": 0.0 if checks.get("ast_parse") is True else 1.0,
        "no_loop_bound_analysis": 0.0 if checks.get("loop_bound_analysis") is True or checks.get("loop_coverage") is not None else 1.0,
        "no_array_bound_analysis": 0.0 if checks.get("array_bound_analysis") is True or checks.get("array_bounds") is not None else 1.0,
        "no_dependency_analysis": 0.0 if checks.get("dependency_analysis") is True or checks.get("dependency_legal") is not None else 1.0,
        "no_alias_analysis": 0.0 if checks.get("alias_analysis") is True or checks.get("alias_or_inplace_safety") is not None else 1.0,
    }
    weights = {
        "no_ast_parse": 0.20,
        "no_loop_bound_analysis": 0.20,
        "no_array_bound_analysis": 0.20,
        "no_dependency_analysis": 0.20,
        "no_alias_analysis": 0.20,
    }
    u = sum(weights[k] * indicators[k] for k in weights)
    return {
        "uncertainty": _clip(u),
        "indicators": indicators,
        "weights": weights,
        "formula": "U_missing=sum_k mu_k I_k over missing AST/loop/array/dependency/alias evidence",
    }


def functional_equivalence_uncertainty(
    *,
    fills: Optional[Dict[str, str]],
    llm_raw: str = "",
    apply_ok: bool = False,
    applied_counts: Optional[Dict[str, int]] = None,
    source_rewrite: bool = False,
    rewrite_type: str = "",
    static_checks: Optional[Dict[str, Any]] = None,
    differential_pass_rate: Optional[float] = None,
    differential_max_abs_error: Optional[float] = None,
    differential_max_rel_error: Optional[float] = None,
    differential_eps_abs: float = 1e-5,
    differential_eps_rel: float = 1e-4,
    differential_coverage: Optional[float] = None,
    differential_pass: Optional[bool] = None,
    csim_pass: Optional[bool] = None,
    cosim_pass: Optional[bool] = None,
    formal_pass: Optional[bool] = None,
    formal_result: str = "not_run",
    retrieval_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Pre-simulation functional uncertainty for deciding whether to simulate.

    The primary score is U_func_pre, a simulation gate over transformation
    risk, static semantic legality uncertainty, retrieval-grounded generation
    uncertainty, and missing static evidence.
    """
    fills = fills or {}
    if not fills and not source_rewrite:
        return {
            "uncertainty": 1.0,
            "confidence": 0.0,
            "need_testbench": True,
            "need_csim": True,
            "need_cosim": False,
            "reason": "no LLM pragma fills and no source rewrite candidate",
        }

    pragmas = [ln.strip() for text in fills.values() for ln in str(text).splitlines() if ln.strip()]
    families = [_pragma_family(p) for p in pragmas]
    risky_families = {"dependence", "dataflow", "inline", "allocation", "resource", "bind", "bind_storage", "interface"}
    risky = sum(1 for f in families if f in risky_families)
    transform_class = "source_rewrite" if source_rewrite else ("risky_directive" if risky else "directive_only")
    static = gemm_static_check_score(static_checks)
    trans = _transformation_risk(transform_class, families, rewrite_type)
    gen = generation_uncertainty_from_retrieval(families=families, rewrite_type=rewrite_type, retrieval_meta=retrieval_meta)
    missing = missing_static_evidence_uncertainty(static_checks)

    formal_state = str(formal_result or "not_run").strip().lower()
    if formal_pass is True:
        formal_state = "proved_equivalent"
    elif formal_pass is False and formal_state in {"not_run", "unknown", ""}:
        formal_state = "counterexample"

    rel_err = None if differential_max_rel_error is None else max(0.0, float(differential_max_rel_error))
    abs_err = None if differential_max_abs_error is None else max(0.0, float(differential_max_abs_error))
    tolerance_pass = (
        (abs_err is not None and abs_err <= max(float(differential_eps_abs), 0.0))
        or (rel_err is not None and rel_err <= max(float(differential_eps_rel), 0.0))
    )
    diff_pass_known = differential_pass is not None or abs_err is not None or rel_err is not None
    diff_pass_effective = differential_pass is True or (differential_pass is None and tolerance_pass)

    if differential_pass is False or csim_pass is False or cosim_pass is False or formal_state == "counterexample" or static["failed"]:
        return {
            "uncertainty": 1.0,
            "confidence": 0.0,
            "need_testbench": True,
            "need_csim": True,
            "need_cosim": True,
            "transform_class": transform_class,
            "rewrite_type": rewrite_type,
            "pragma_count": len(pragmas),
            "risky_pragma_count": risky,
            "pragma_families": families,
            "static_checks": static,
            "reason": "functional verification or static legality check failed",
            "formal_result": formal_state,
            "simulation_gate_components": {
                "R_trans": trans,
                "U_static": static["uncertainty"],
                "U_gen": gen,
                "U_missing": missing,
            },
        }
    if formal_state == "proved_equivalent":
        return {
            "uncertainty": 0.02,
            "confidence": 0.98,
            "need_testbench": False,
            "need_csim": False,
            "need_cosim": False,
            "transform_class": transform_class,
            "rewrite_type": rewrite_type,
            "pragma_count": len(pragmas),
            "risky_pragma_count": risky,
            "pragma_families": families,
            "static_checks": static,
            "verification_evidence": ["formal_pass"],
            "formal_result": formal_state,
            "calibration_status": "uncalibrated_engineering_prior",
            "formula": "hard rule: formal equivalence pass => U_func=0.02 under checked assumptions",
        }

    tau = max(2.0 * float(differential_eps_rel), 1e-12)
    if diff_pass_effective:
        pass_rate = 1.0 if differential_pass_rate is None else _clip(float(differential_pass_rate))
        coverage = 1.0 if differential_coverage is None else _clip(float(differential_coverage))
        rel_for_score = 0.0 if rel_err is None else rel_err
        s_diff = pass_rate * math.exp(-rel_for_score / tau) * coverage
    else:
        s_diff = 0.0
    s_csim = 1.0 if csim_pass is True else 0.0
    s_cosim = 1.0 if cosim_pass is True else 0.0
    s_formal = 0.0

    component_weights = {
        "R_trans": 0.30,
        "U_static": 0.30,
        "U_gen": 0.25,
        "U_missing": 0.15,
    }
    u_func_pre = _clip(
        component_weights["R_trans"] * float(trans["risk"])
        + component_weights["U_static"] * float(static["uncertainty"])
        + component_weights["U_gen"] * float(gen["uncertainty"])
        + component_weights["U_missing"] * float(missing["uncertainty"])
    )
    if source_rewrite and not diff_pass_known:
        u_func_pre = max(u_func_pre, 0.45)

    applied_total = sum(int(v) for v in (applied_counts or {}).values()) if applied_counts else (len(pragmas) if apply_ok else 0)
    apply_conf = _clip(applied_total / max(1, len(pragmas)))
    json_conf = 1.0 if ('"fills"' in (llm_raw or "") or (llm_raw or "").lstrip().startswith("[")) else 0.55
    if not apply_ok and fills:
        u_func_pre = max(u_func_pre, 0.75)

    evidence = []
    if differential_pass is True:
        evidence.append("differential_pass")
    if csim_pass is True:
        evidence.append("csim_pass")
    if cosim_pass is True:
        evidence.append("cosim_pass")
    if formal_state in {"timeout", "unsupported", "inconclusive"}:
        evidence.append(f"formal_{formal_state}")

    uncertainty = _clip(u_func_pre)
    missing_functional_evidence = not (diff_pass_effective or csim_pass is True or cosim_pass is True or formal_state == "proved_equivalent")
    return {
        "uncertainty": uncertainty,
        "confidence": 1.0 - uncertainty,
        "need_testbench": missing_functional_evidence and uncertainty >= 0.35,
        "need_csim": missing_functional_evidence and uncertainty >= 0.35,
        "need_cosim": risky > 0 or source_rewrite or missing_functional_evidence or uncertainty >= 0.25,
        "transform_class": transform_class,
        "transformation_risk_class": trans["risk_class"],
        "rewrite_type": rewrite_type,
        "pragma_count": len(pragmas),
        "risky_pragma_count": risky,
        "pragma_families": families,
        "source_rewrite": bool(source_rewrite),
        "apply_confidence": apply_conf,
        "json_parse_confidence": json_conf,
        "static_checks": static,
        "scores": {
            "R_trans": trans["risk"],
            "U_static": static["uncertainty"],
            "U_gen": gen["uncertainty"],
            "U_missing": missing["uncertainty"],
            "U_func_pre": u_func_pre,
            "S_static": static["score"],
            "S_diff": s_diff,
            "S_csim": s_csim,
            "S_cosim": s_cosim,
            "S_formal": s_formal,
        },
        "simulation_gate_components": {
            "R_trans": trans,
            "U_static": static["uncertainty"],
            "U_gen": gen,
            "U_missing": missing,
            "weights": component_weights,
        },
        "differential_evidence": {
            "pass_effective": diff_pass_effective,
            "pass_known": diff_pass_known,
            "max_abs_error": abs_err,
            "max_rel_error": rel_err,
            "eps_abs": differential_eps_abs,
            "eps_rel": differential_eps_rel,
            "tau": tau,
            "coverage": differential_coverage,
        },
        "formal_result": formal_state,
        "missing_functional_evidence": missing_functional_evidence,
        "verification_evidence": evidence,
        "calibration_status": "uncalibrated_engineering_prior",
        "formula": "U_func_pre=0.30*R_trans+0.30*U_static+0.25*U_gen+0.15*U_missing; run simulation if U_func_pre>=theta_sim and no functional verification evidence",
    }


def _ratio(new: Optional[float], base: Optional[float]) -> Optional[float]:
    if new is None or base in (None, 0):
        return None
    try:
        return float(new) / float(base)
    except Exception:
        return None


def board_runnability_uncertainty(
    *,
    baseline: Optional[Dict[str, Any]],
    new: Optional[Dict[str, Any]],
    hls_ok: bool,
    synth_ok: bool,
    implementation: Optional[Dict[str, Any]] = None,
    hls_synth_failed: bool = False,
    implementation_failed: bool = False,
    timing_failed: bool = False,
) -> Dict[str, Any]:
    """Deployability uncertainty from HLS, implementation, timing, and board evidence."""
    implementation = implementation or {}
    has_implementation_report = bool(implementation)
    hw_emu = implementation.get("hw_emu_pass")
    board_smoke = implementation.get("board_smoke_pass")
    if hls_synth_failed or not hls_ok or not synth_ok or not new:
        return {
            "uncertainty": 1.0,
            "confidence": 0.0,
            "need_implementation": False,
            "need_hw_emu": False,
            "need_board_smoke": False,
            "reason": "HLS synthesis failed or did not produce a candidate report",
        }
    if implementation_failed:
        return {
            "uncertainty": 1.0,
            "confidence": 0.0,
            "need_implementation": True,
            "need_hw_emu": False,
            "need_board_smoke": False,
            "reason": "implementation failed",
        }
    if timing_failed:
        return {
            "uncertainty": 1.0,
            "confidence": 0.0,
            "need_implementation": True,
            "need_hw_emu": False,
            "need_board_smoke": False,
            "reason": "post-route timing failed",
        }
    if board_smoke is False:
        return {
            "uncertainty": 1.0,
            "confidence": 0.0,
            "need_implementation": False,
            "need_hw_emu": True,
            "need_board_smoke": True,
            "reason": "board smoke test failed",
        }
    if board_smoke is True:
        return {
            "uncertainty": 0.05,
            "confidence": 0.95,
            "need_implementation": False,
            "need_hw_emu": False,
            "need_board_smoke": False,
            "reason": "board smoke test passed",
        }
    baseline = baseline or {}

    resources = ("bram_18k", "dsp", "ff", "lut", "uram")
    ratios = [
        r for r in (_ratio(new.get(k), baseline.get(k)) for k in resources)
        if r is not None and math.isfinite(float(r))
    ]
    max_ratio = max(ratios) if ratios else 1.0
    qor_growth_pressure = _clip((max_ratio - 1.0) / 1.0)

    util_by_resource: Dict[str, float] = {}
    for k in resources:
        for key in (f"{k}_util", f"util_{k}"):
            v = implementation.get(key)
            if isinstance(v, (int, float)):
                util_by_resource[k] = float(v) / (100.0 if float(v) > 1.0 else 1.0)
    theta = {"lut": 0.70, "ff": 0.70, "dsp": 0.80, "bram_18k": 0.80, "uram": 0.80}
    gamma_resource = 0.08
    if util_by_resource:
        resource_terms = {
            k: _sigmoid((u - theta.get(k, 0.80)) / gamma_resource)
            for k, u in util_by_resource.items()
        }
        u_resource = max(resource_terms.values())
    else:
        resource_terms = {}
        u_resource = 0.45

    slack = implementation.get("worst_negative_slack_ns", implementation.get("wns_ns", implementation.get("slack_ns")))
    if isinstance(slack, (int, float)):
        theta_slack = float(implementation.get("slack_safe_margin_ns", 0.50))
        gamma_slack = float(implementation.get("slack_gamma_ns", 0.20))
        u_timing = _sigmoid((theta_slack - float(slack)) / max(gamma_slack, 1e-6))
    else:
        theta_slack = 0.50
        gamma_slack = 0.20
        u_timing = 0.50

    if hw_emu is False:
        return {
            "uncertainty": 1.0,
            "confidence": 0.0,
            "need_implementation": True,
            "need_hw_emu": True,
            "need_board_smoke": False,
            "reason": "hardware emulation failed",
        }
    u_build = 0.0
    interface_terms: Dict[str, float] = {}
    if implementation.get("dataflow_without_deadlock_evidence"):
        interface_terms["dataflow_without_deadlock_evidence"] = 0.70
    if implementation.get("stream_without_depth_evidence") or implementation.get("fifo_without_depth_evidence"):
        interface_terms["stream_or_fifo_without_depth_evidence"] = 0.70
    if implementation.get("m_axi_unknown_depth") or implementation.get("external_memory_unknown_burst"):
        interface_terms["external_memory_unknown_depth_or_burst"] = 0.50
    if implementation.get("pointer_multi_access_without_volatile"):
        interface_terms["pointer_multi_access_without_volatile"] = 0.60
    if implementation.get("simple_control_interface"):
        interface_terms["simple_control_interface"] = 0.10
    if isinstance(implementation.get("interface_runtime_risk"), (int, float)):
        interface_terms["explicit_interface_runtime_risk"] = _clip(float(implementation["interface_runtime_risk"]))
    u_interface = max(interface_terms.values()) if interface_terms else (0.35 if not implementation else 0.10)

    no_impl = 0.0 if has_implementation_report else 1.0
    no_slack = 0.0 if isinstance(slack, (int, float)) else 1.0
    no_util = 0.0 if util_by_resource else 1.0
    no_hw_emu_when_interface_risk = 1.0 if (u_interface >= 0.50 and hw_emu is not True) else 0.0
    u_missing = _clip(
        0.35 * no_impl
        + 0.25 * no_slack
        + 0.25 * no_util
        + 0.15 * no_hw_emu_when_interface_risk
    )
    if hw_emu is True:
        u_interface *= 0.45

    uncertainty = _clip(0.25 * u_build + 0.30 * u_timing + 0.20 * u_resource + 0.15 * u_interface + 0.10 * u_missing)
    if not has_implementation_report:
        uncertainty = max(uncertainty, 0.45)
    return {
        "uncertainty": uncertainty,
        "confidence": 1.0 - uncertainty,
        "need_implementation": uncertainty >= 0.40 or not implementation,
        "need_hw_emu": uncertainty >= 0.40 and hw_emu is not True,
        "need_board_smoke": True,
        "timing_risk": u_timing,
        "resource_pressure": u_resource,
        "max_resource_ratio_vs_baseline": max_ratio,
        "qor_growth_pressure": qor_growth_pressure,
        "util_by_resource": util_by_resource,
        "resource_terms": resource_terms,
        "interface_runtime_risk": u_interface,
        "interface_terms": interface_terms,
        "missing_evidence_risk": u_missing,
        "missing_terms": {
            "no_implementation_report": no_impl,
            "no_slack": no_slack,
            "no_utilization": no_util,
            "no_hw_emu_when_interface_risk": no_hw_emu_when_interface_risk,
        },
        "implementation_evidence": {
            "has_slack": isinstance(slack, (int, float)),
            "slack_ns": slack,
            "slack_safe_margin_ns": theta_slack,
            "slack_gamma_ns": gamma_slack,
            "hw_emu_pass": hw_emu,
            "board_smoke_pass": board_smoke,
        },
        "calibration_status": "uncalibrated_engineering_prior",
        "formula": "U_deploy=0.25*U_build+0.30*U_timing+0.20*U_resource+0.15*U_interface+0.10*U_missing; U_timing=sigmoid((theta_slack-slack)/gamma); U_resource=max_m sigmoid((u_m-theta_m)/gamma_m); hard fail on HLS/impl/timing/hw_emu/board failure",
    }


def verification_decision(
    retrieval_u: Dict[str, Any],
    functional_u: Dict[str, Any],
    board_u: Dict[str, Any],
    *,
    functional_threshold: float = 0.35,
    board_threshold: float = 0.40,
    retrieval_threshold: float = 0.45,
) -> Dict[str, Any]:
    ru = float(retrieval_u.get("uncertainty", 1.0))
    fu = float(functional_u.get("uncertainty", 1.0))
    bu = float(board_u.get("uncertainty", 1.0))
    risky = int(functional_u.get("risky_pragma_count", 0) or 0) > 0
    return {
        "reretrieve_or_expand_context": ru >= retrieval_threshold,
        "run_differential": bool(functional_u.get("need_testbench")) or fu >= functional_threshold,
        "run_csim": bool(functional_u.get("need_csim")) or fu >= functional_threshold,
        "run_cosim": bool(functional_u.get("need_cosim")) or fu >= 0.25 or risky,
        "run_impl": bool(board_u.get("need_implementation")) or bu >= board_threshold,
        "run_hw_emu": bool(board_u.get("need_hw_emu")),
        "run_board_smoke": bool(board_u.get("need_board_smoke")),
        "kernel_uncertainty_vector": {
            "functional": fu,
            "deployability": bu,
        },
        "retrieval_auxiliary_uncertainty": ru,
        "thresholds": {
            "retrieval": retrieval_threshold,
            "functional": functional_threshold,
            "deployability": board_threshold,
        },
        "calibration_status": "uncalibrated_engineering_prior",
    }
