# uatu/run_grid.py
from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from tqdm import tqdm

from .llm_clients import make_llm_client
from .retrieval import (
    aggregate_direct_chunks_to_parents,
    build_runtime_retrieval_query,
    build_target_retrieval_profile,
    filter_corpus_indices,
    load_index,
    load_parent_documents,
    pack_direct_topk_chunk_evidence,
    normalize_vector,
    quality_score,
    rrf_fuse_scores,
    topk_dot_scores,
    topk_hybrid_scores,
    topk_sparse_scores)
from .csynth_parse import find_sibling_vitis_log, parse_csynth, CsynthMetrics, xml_loop_metrics
from .differential_outputs import compare_run_outputs
from .plan_llm import (
    _extract_json,
    _fills_list_to_dict,
    template_single_config_schema)
from .plan_llm_compact import (
    _static_loop_tripcount,
    propose_template_fills_goal_mid_throughput,
    sanitize_fills_dse_decided)
from .run_hls import run_vitis_hls
from .source_transform_dsl import (
    execute_source_transform_plan,
    source_transform_plan_audit,
)
from .designpoint_mine import (
    canonical_loop_uid,
    discover_source_symbols,
    mine_multifile_templates_from_opt_tcl)
from .template_apply import apply_fills
from .path_aliases import display_benchmark_path, resolve_benchmark_path
from .kg_retrieval import (
    load_nest_units,
    load_structure_index,
    retrieve_kg_parent_context)
from .kg_nest import attach_nest_evidence, render_nest_evidence, retrieve_nest_units
from .kg_structure import annotate_loop_slots, remap_report_loop_names, report_loop_line_map
from .uncertainty import (
    board_runnability_uncertainty,
    functional_equivalence_uncertainty,
    retrieval_confidence_from_meta,
    verification_decision,
)
from .build_kb_corpus import (
    _environment_match,
    extract_report_environment,
    validate_baseline_report)
from .evidence_comparability import (
    active_hls_pragma_configuration,
    normalized_source_fingerprint)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def stable_sampling_seed(*parts: Any) -> int:
    payload = "\0".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big") & 0x7FFFFFFF


def generation_sampling_seed(
    kernel_id: str,
    baseline_variant: str,
    sampling_namespace: str,
    apply_mode: str,
    output_policy: str,
    candidate_index: int,
) -> int:
    """Keep generation randomness paired across retrieval-only ablation arms."""

    return stable_sampling_seed(
        kernel_id,
        baseline_variant,
        sampling_namespace,
        apply_mode,
        output_policy,
        candidate_index,
    )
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
_EVIDENCE_BOUNDING_MODES = {
    _CUMULATIVE_QOR_R4_5_EVIDENCE_BINDING_MODE,
    _CUMULATIVE_QOR_R4_6_SOURCE_BOUNDED_SURFACE_MODE,
    _CUMULATIVE_QOR_R4_7_CAUSAL_BUNDLE_BINDING_MODE,
    _CUMULATIVE_QOR_R4_8_STRUCTURED_EVIDENCE_BINDING_MODE,
}


def action_surface_family_flags(
    prompt_ablation_mode: str,
    observed_family_binding: bool = False,
) -> Tuple[bool, bool]:
    """Return the exact slot-family exposure flags used by the runtime."""

    mode = str(prompt_ablation_mode or "off").strip().lower()
    separate = bool(
        True
    )
    extended = bool(
        observed_family_binding
    )
    return separate, extended


def _verify_task_runtime_expectation(
    *,
    kernel_id: str,
    expected: Dict[str, Any],
    query: str,
    target_profile: Dict[str, Any],
    context: str,
    chunks: List[Dict[str, Any]],
    ranked_chunk_indices: List[int],
    retrieval_meta: Dict[str, Any],
) -> None:
    """Check the evidence actually about to reach the planner."""

    parent_groups = aggregate_direct_chunks_to_parents(
        chunks,
        ranked_chunk_indices,
        max_parents=12,
        chunks_per_parent=2,
    )
    retrieved_parent_ids = [
        str(group.get("parent_dsepoint_id") or "")
        for group in parent_groups[:12]
    ]
    packed_parent_ids = [
        str(record.get("parent_dsepoint_id") or "")
        for record in retrieval_meta.get("context_records") or []
    ]
    actual = {
        "query_sha256": hashlib.sha256(query.encode("utf-8")).hexdigest(),
        "action_surface_sha256": hashlib.sha256(
            json.dumps(
                target_profile.get("legal_action_surface") or {},
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
        "context_sha256": hashlib.sha256(context.encode("utf-8")).hexdigest(),
        "retrieved_parent_ids_top12": retrieved_parent_ids,
        "packed_parent_ids": packed_parent_ids,
    }
    mismatches = {
        key: {"expected": expected.get(key), "observed": value}
        for key, value in actual.items()
        if expected.get(key) != value
    }
    if mismatches:
        raise SystemExit(
            f"Task runtime mismatch before generation for {kernel_id}: "
            + json.dumps(mismatches, sort_keys=True)
        )
_HARD_PROBE_ONLY_MODES = {
    mode
    for mode in _EVIDENCE_BOUNDING_MODES
    if mode != _CUMULATIVE_QOR_R4_8_STRUCTURED_EVIDENCE_BINDING_MODE
}

_TARGET_SLOT_ID_RE = re.compile(r"^DP_\d+(?:_[A-Za-z0-9]+)*$")


def goal_for_strategy_candidate(
    generation_strategy: str,
    gen_mode: str,
    candidate_index: int,
    prompt_ablation_mode: str = "",
) -> str:
    return "G1_throughput"


def single_candidate_temperature(
    prompt_ablation_mode: str, configured_temperature: float
) -> float:
    return float(configured_temperature)


def _extract_portfolio_variants(
    llm_raw: str,
    *,
    max_variants: int = 3,
    allow_top_level_fills_fallback: bool = True,
    allowed_slot_ids: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    data = _extract_json(llm_raw) or {}
    raw_variants: Any = []
    if isinstance(data, dict):
        raw_variants = data.get("variants") or data.get("candidates") or []
    elif isinstance(data, list):
        raw_variants = data
    if isinstance(raw_variants, dict):
        raw_variants = [raw_variants]
    out: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_variants or []):
        if not isinstance(item, dict):
            continue
        fills_obj = item.get("fills") or item.get("fill") or item.get("actions") or {}
        if isinstance(fills_obj, list):
            fills_obj = _fills_list_to_dict(fills_obj)
        if not isinstance(fills_obj, dict):
            continue
        clean_fills = {
            str(k).strip(): v
            for k, v in fills_obj.items()
            if _TARGET_SLOT_ID_RE.fullmatch(str(k).strip())
            and (
                allowed_slot_ids is None
                or str(k).strip() in allowed_slot_ids
            )
            and v is not None
        }
        source_transform_plan = item.get("source_transform_plan") or {"kind": "none", "targets": [], "parameters": [], "legality_checks": []}
        has_source_transform = (
            isinstance(source_transform_plan, dict)
            and str(source_transform_plan.get("kind") or "none").strip() != "none"
        )
        if not clean_fills and not has_source_transform:
            continue
        name = str(item.get("name") or item.get("variant") or f"variant{idx}").strip()
        name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)[:48] or f"variant{idx}"
        out.append({
            "name": name,
            "fills": clean_fills,
            "rationale": str(item.get("rationale") or "").strip(),
            "expected_effect": str(item.get("expected_effect") or "").strip(),
            "frontier_group_ids": [
                str(x) for x in (item.get("frontier_group_ids") or item.get("groups") or [])
                if str(x)
            ][:10],
            "source_transform_plan": source_transform_plan,
            "generator": str(item.get("generator") or "llm").strip() or "llm",
            "selection_surface": str(item.get("selection_surface") or "llm_only").strip() or "llm_only",
        })
        if len(out) >= max_variants:
            break
    return out


def _raw_single_config_fill_admission_audit(
    llm_raw: str,
    *,
    allowed_slot_ids: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Record why each raw single-config fill is or is not admitted."""
    data = _extract_json(llm_raw) or {}
    config = data.get("config") if isinstance(data, dict) else None
    fills_obj = config.get("fills") if isinstance(config, dict) else None
    raw_items: List[Any]
    if isinstance(fills_obj, list):
        raw_items = fills_obj
    elif isinstance(fills_obj, dict):
        raw_items = [
            {"slot_id": slot_id, "pragma": pragma}
            for slot_id, pragma in fills_obj.items()
        ]
    else:
        raw_items = []

    records: List[Dict[str, Any]] = []
    for raw_index, item in enumerate(raw_items):
        if not isinstance(item, dict):
            records.append({
                "raw_index": raw_index,
                "slot_id": "",
                "pragma": "",
                "admitted": False,
                "admission_reason": "raw_fill_not_an_object",
            })
            continue
        slot_id = str(item.get("slot_id") or item.get("slot") or "").strip()
        pragma_obj = (
            item.get("pragma")
            or item.get("pragmas")
            or item.get("fill")
            or item.get("line")
        )
        pragma_values = pragma_obj if isinstance(pragma_obj, list) else [pragma_obj]
        pragma_lines = [
            line.strip()
            for value in pragma_values
            for line in str(value or "").splitlines()
            if line.strip()
        ]
        if not pragma_lines:
            pragma_lines = [""]
        for line_index, pragma in enumerate(pragma_lines):
            reason = "accepted"
            if not slot_id:
                reason = "missing_slot_id"
            elif not _TARGET_SLOT_ID_RE.fullmatch(slot_id):
                reason = "malformed_slot_id"
            elif allowed_slot_ids is not None and slot_id not in allowed_slot_ids:
                reason = "slot_not_in_prompt_contract"
            elif not pragma:
                reason = "missing_pragma"
            records.append({
                "raw_index": raw_index,
                "raw_line_index": line_index,
                "slot_id": slot_id,
                "pragma": pragma,
                "normalized_action": _normalize_pragma_action(pragma),
                "admitted": reason == "accepted",
                "admission_reason": reason,
            })
    return {
        "schema_version": "raw_fill_admission_v1",
        "raw_fill_count": len(records),
        "admitted_fill_count": sum(bool(row["admitted"]) for row in records),
        "rejected_fill_count": sum(not bool(row["admitted"]) for row in records),
        "records": records,
    }


def _extract_single_config(
    llm_raw: str,
    *,
    allowed_slot_ids: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """Parse one LLM-authored complete config without portfolio fallback."""
    data = _extract_json(llm_raw) or {}
    if not isinstance(data, dict):
        return []
    decision = str(data.get("decision") or "").strip().lower()
    if decision == "abstain":
        # The top-level decision is authoritative.  A contradictory non-empty
        # config must never be normalized into an optimization candidate.
        return []
    config = data.get("config")
    if not isinstance(config, dict):
        return []
    variants = _extract_portfolio_variants(
        json.dumps({"variants": [config]}),
        max_variants=1,
        allow_top_level_fills_fallback=False,
        allowed_slot_ids=allowed_slot_ids,
    )
    if not variants:
        return []
    variants[0]["raw_fill_admission_audit"] = (
        _raw_single_config_fill_admission_audit(
            llm_raw,
            allowed_slot_ids=allowed_slot_ids,
        )
    )
    return variants


def _variant_selection_surface(variant: Dict[str, Any]) -> str:
    explicit = str(variant.get("selection_surface") or "").strip()
    if explicit:
        return explicit
    generator = str(variant.get("generator") or "").strip()
    if generator.startswith("deterministic"):
        return "system_expert"
    return "llm_only"


def _source_transform_plan_audit(plan: Any) -> Dict[str, Any]:
    return source_transform_plan_audit(plan)


def _selected_source_transform_failed(
    source_transform_audit: Dict[str, Any],
    *,
    changed: bool,
) -> bool:
    """Reject a selected transform when the executor could not apply it."""
    return bool(source_transform_audit.get("present")) and not changed


def _planner_context_from_prompt(planner_prompt: str) -> Optional[Dict[str, Any]]:
    marker = "CONTEXT_JSON\n"
    text = str(planner_prompt or "")
    if marker not in text:
        return None
    try:
        raw = text.split(marker, 1)[1].rsplit("\n\nFINAL REMINDER", 1)[0]
        context = json.loads(raw)
    except Exception:
        return None
    return context if isinstance(context, dict) else None


def _array_support_lines_for_factor(
    slot: Dict[str, Any],
    *,
    target_factor: Optional[int] = None,
    max_lines: int = 4,
) -> List[str]:
    var = _slot_allowed_var(slot)
    if not var:
        return []
    scope = str(((slot.get("array_features") or {}).get("scope") or "")).lower()
    safe_factor = 2 if scope in {"param", "param_ptr", "global"} else 4
    policy = slot.get("mechanism_relaxation_policy") or {}
    try:
        max_factor = int(policy.get("array_partition_max_factor") or 0)
    except (TypeError, ValueError):
        max_factor = 0
    if max_factor > 0:
        safe_factor = min(safe_factor, max_factor)
    preferred_dims = [
        int(dim)
        for dim in ((slot.get("array_features") or {}).get("preferred_partition_dims") or [])
        if str(dim).isdigit()
    ]
    if not preferred_dims:
        preferred_dims = [
            int(dim)
            for dim in ((slot.get("pragma_space") or {}).get("preferred_partition_dims") or [])
            if str(dim).isdigit()
        ]
    ranked: List[Tuple[Tuple[int, int, int, int, int], str]] = []
    for dim in preferred_dims[:2]:
        if safe_factor >= 2 and dim >= 1:
            line = f"#pragma HLS ARRAY_PARTITION variable={var} cyclic factor={safe_factor} dim={dim}"
            ranked.append(((-1, abs(safe_factor - (safe_factor)), 0 if dim >= 2 else 1, len(line), 0), line))
    for cand in slot.get("candidates") or slot.get("candidate_pragmas") or []:
        line = str(cand or "").strip()
        fam = _pragma_family_text(line)
        if fam not in _MEMORY_SUPPORT_FILL_FAMILIES:
            continue
        if _pragma_arg_text(line, "variable") != var:
            continue
        if fam in _ARRAY_FILL_FAMILIES:
            factor = _pragma_int_arg_text(line, "factor")
            if factor is None or factor < 2:
                continue
            if max_factor > 0 and factor > max_factor:
                continue
            dim = _pragma_int_arg_text(line, "dim") or 1
            fam_rank = 0 if fam == "array_partition" else 1
            target = safe_factor
            factor_rank = 0 if factor == target else abs(factor - target) + 1
            dim_rank = 0 if dim >= 2 else 1
            ranked.append(((fam_rank, factor_rank, dim_rank, len(line), 1), line))
        else:
            storage_type = str(_pragma_arg_text(line, "type") or "").lower()
            storage_rank = {"ram_2p": 0, "ram_s2p": 1, "ram_1p": 2}.get(storage_type, 9)
            ranked.append(((2, storage_rank, 0, len(line), 1), line))
    ranked.sort(key=lambda item: item[0])
    out: List[str] = []
    for _, line in ranked:
        if line not in out:
            out.append(line)
        if len(out) >= max_lines:
            break
    return out


def _append_unique_portfolio_variants(
    variants: List[Dict[str, Any]],
    extra: List[Dict[str, Any]],
    *,
    max_variants: int,
) -> List[Dict[str, Any]]:
    def dedup_key(item: Dict[str, Any]) -> str:
        plan = item.get("source_transform_plan") or {"kind": "none", "targets": [], "parameters": [], "legality_checks": []}
        return json.dumps(
            {
                "fills": item.get("fills") or {},
                "source_transform_plan": plan,
            },
            sort_keys=True,
            ensure_ascii=True,
        )

    def has_action(item: Dict[str, Any]) -> bool:
        plan = item.get("source_transform_plan") or {}
        return bool(
            item.get("fills")
            or (
                isinstance(plan, dict)
                and str(plan.get("kind") or "none").strip() != "none"
            )
        )

    out = list(variants or [])
    seen = {dedup_key(item) for item in out if isinstance(item, dict) and has_action(item)}
    for item in extra or []:
        if not isinstance(item, dict) or not has_action(item):
            continue
        key = dedup_key(item)
        if key in seen:
            continue
        out.append(item)
        seen.add(key)
        if len(out) >= max_variants:
            break
    return out


def _rank_system_expert_variant(variant: Dict[str, Any]) -> Tuple[int, str]:
    """Prefer representative expert diagnostics over low-factor sweeps."""
    name = str(variant.get("name") or "")
    if name == "expert_explicit_compute_memory":
        return (0, name)
    if name.startswith("expert_explicit_partial_"):
        return (1, name)
    if name.startswith("expert_source_"):
        return (2, name)
    if name == "expert_material_unroll_bandwidth_f8":
        return (3, name)
    if name == "expert_material_unroll_bandwidth_f4":
        return (4, name)
    if name == "expert_material_unroll_only_f4":
        return (5, name)
    if name == "expert_material_unroll_only_f8":
        return (6, name)
    if name == "expert_material_unroll_bandwidth_f2":
        return (7, name)
    if name == "expert_material_unroll_only_f2":
        return (8, name)
    return (20, name)


_SAFE_ID = re.compile(r"^[A-Za-z_]\w*$")


def iter_tasks(path: str) -> List[dict]:
    tasks = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                task = json.loads(line)
                for key in ("kernel_dir", "dataset_tcl", "baseline_rpt"):
                    if task.get(key):
                        task[key] = str(resolve_benchmark_path(task[key]))
                tasks.append(task)
    return tasks


def load_kernel_id_set(path: str) -> Set[str]:
    if not path:
        return set()
    return {
        str(row.get("kernel_id") or "").strip()
        for row in iter_tasks(path)
        if str(row.get("kernel_id") or "").strip()
    }


def _api_ledger_key(
    freeze_id: str,
    kernel_id: str,
    candidate_goal: str,
    sample_index: int = 0,
) -> Tuple[str, str, str, int]:
    return (
        str(freeze_id or "").strip(),
        str(kernel_id or "").strip(),
        str(candidate_goal or "").strip(),
        int(sample_index),
    )


def _reserve_api_call(
    ledger_path: str,
    *,
    freeze_id: str,
    kernel_id: str,
    candidate_goal: str,
    sample_index: int = 0,
) -> Dict[str, Any]:
    """Atomically reserve one frozen prompt/task/goal/sample API call."""
    path = Path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    key = _api_ledger_key(freeze_id, kernel_id, candidate_goal, sample_index)
    if not all(key[:3]):
        raise ValueError("API ledger reservations require freeze_id, kernel_id, and candidate_goal")

    record = {
        "event": "started",
        "freeze_id": key[0],
        "kernel_id": key[1],
        "candidate_goal": key[2],
        "sample_index": key[3],
        "started_at_unix_s": time.time(),
    }
    with path.open("a+", encoding="utf-8") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        stream.seek(0)
        for line in stream:
            if not line.strip():
                continue
            previous = json.loads(line)
            previous_key = _api_ledger_key(
                previous.get("freeze_id", ""),
                previous.get("kernel_id", ""),
                previous.get("candidate_goal", ""),
                previous.get("sample_index", 0),
            )
            if previous_key == key and previous.get("event") in {"started", "completed"}:
                raise RuntimeError(
                    "Duplicate OpenAI call blocked for frozen prompt/task/goal: "
                    f"freeze_id={key[0]} kernel_id={key[1]} candidate_goal={key[2]} "
                    f"sample_index={key[3]}"
                )
        stream.seek(0, os.SEEK_END)
        stream.write(json.dumps(record, ensure_ascii=True, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
        fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
    return record


def _complete_api_call(
    ledger_path: str,
    *,
    reservation: Dict[str, Any],
    call_record: Dict[str, Any],
) -> None:
    record = {
        "event": "completed",
        "freeze_id": reservation["freeze_id"],
        "kernel_id": reservation["kernel_id"],
        "candidate_goal": reservation["candidate_goal"],
        "sample_index": reservation.get("sample_index", 0),
        "completed_at_unix_s": time.time(),
        "finish_reason": call_record.get("last_finish_reason"),
        "truncated": bool(call_record.get("truncated_by_finish_reason")),
        "usage_total": call_record.get("usage_total") or {},
    }
    path = Path(ledger_path)
    with path.open("a", encoding="utf-8") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        stream.write(json.dumps(record, ensure_ascii=True, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
        fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


_MINIMAL_PRAGMA_BASELINE_VARIANTS = {
    "minimal_pragmas",
    "minimal_pragmas_plus_reporting_tripcounts",
}


def infer_baseline_variant(task: Dict[str, Any]) -> str:
    variant = str(task.get("baseline_variant") or "").strip()
    if variant:
        return variant
    if task.get("minimal_baseline_source_kernel_dir"):
        return "minimal_pragmas"
    return "provided_template"


def effective_baseline_variant(task: Dict[str, Any], requested: str) -> str:
    inferred = infer_baseline_variant(task)
    if requested == "task":
        return inferred
    if requested == "minimal_pragmas" and inferred not in _MINIMAL_PRAGMA_BASELINE_VARIANTS:
        raise ValueError(
            f"Task {task.get('kernel_id')} is not a minimal-pragma task "
            f"(baseline_variant={inferred!r}). Run create_minimal_baseline.py first "
            "or pass --baseline_mode task/provided_template."
        )
    if requested == "provided_template" and inferred in _MINIMAL_PRAGMA_BASELINE_VARIANTS:
        raise ValueError(
            f"Task {task.get('kernel_id')} points to a minimal-pragma copy. "
            "Use --baseline_mode minimal_pragmas/task or use the original task file."
        )
    # Reporting tripcounts do not instantiate HLS optimization directives. They
    # are a minimal baseline for QoR and must share the minimal metric bucket.
    return "minimal_pragmas" if requested == "minimal_pragmas" else requested


def speedup_variant_fields(speedup: Optional[float], baseline_variant: str) -> Dict[str, Optional[float] | str]:
    fields: Dict[str, Optional[float] | str] = {
        "speedup_baseline_variant": baseline_variant,
        "speedup_vs_minimal": None,
        "speedup_vs_provided_template": None,
    }
    if baseline_variant == "minimal_pragmas":
        fields["speedup_vs_minimal"] = speedup
    elif baseline_variant == "provided_template":
        fields["speedup_vs_provided_template"] = speedup
    return fields


def baseline_summary(m: CsynthMetrics) -> str:
    return (
        f"top={m.top}\n"
        f"clock_target_ns={m.clock_target_ns} clock_est_ns={m.clock_est_ns}\n"
        f"latency_min={m.latency_min} latency_max={m.latency_max} "
        f"transaction_interval_max={m.ii_max}\n"
        f"util: bram_18k={m.bram_18k} dsp={m.dsp} ff={m.ff} lut={m.lut} uram={m.uram}\n"
        f"loops: {', '.join(m.loops[:40])}"
    )


def _read_text_if_exists(path: str, max_chars: int = 240_000) -> str:
    if not path:
        return ""
    p = Path(path)
    if not p.exists() or not p.is_file():
        return ""
    text = p.read_text(encoding="utf-8", errors="ignore")
    if len(text) > max_chars:
        return text[-max_chars:]
    return text


def _hls_warning_summary(log_path: str) -> Dict[str, Any]:
    text = _read_text_if_exists(log_path, max_chars=160_000)
    if not text:
        return {}
    warning_lines = [ln.strip() for ln in text.splitlines() if "WARNING:" in ln]
    pragma_warning_lines = [
        ln for ln in warning_lines
        if re.search(r"\bpragma\b|\bdirective\b", ln, flags=re.I)
    ]
    rejected_lines = [
        ln for ln in pragma_warning_lines
        if re.search(r"can only be applied|ignored|not applied|cannot apply|is ignored", ln, flags=re.I)
    ]
    return {
        "warning_count": len(warning_lines),
        "pragma_warning_count": len(pragma_warning_lines),
        "pragma_rejected_or_ignored_count": len(rejected_lines),
        "pragma_warning_lines": pragma_warning_lines[:8],
        "pragma_rejected_or_ignored_lines": rejected_lines[:8],
    }


def _metric_snapshot(m: Optional[CsynthMetrics]) -> Dict[str, Any]:
    if m is None:
        return {}
    return {
        "top": m.top,
        "clock_target_ns": m.clock_target_ns,
        "clock_est_ns": m.clock_est_ns,
        "latency_min": m.latency_min,
        "latency_max": m.latency_max,
        "ii_min": m.ii_min,
        "ii_max": m.ii_max,
        "transaction_interval_max": m.ii_max,
        "bram_18k": m.bram_18k,
        "dsp": m.dsp,
        "ff": m.ff,
        "lut": m.lut,
        "uram": m.uram,
    }


def _weighted_area(m: Optional[CsynthMetrics]) -> Optional[float]:
    if m is None:
        return None
    weights = {"dsp": 100.0, "bram_18k": 500.0, "uram": 800.0, "lut": 1.0, "ff": 0.2}
    total = 0.0
    for name, weight in weights.items():
        value = getattr(m, name, None)
        if value is not None:
            total += float(value) * weight
    return total


def _candidate_metric_delta(
    baseline: Optional[CsynthMetrics],
    candidate: Optional[CsynthMetrics],
) -> Dict[str, Any]:
    if baseline is None or candidate is None:
        return {}
    fields = [
        "latency_max",
        "ii_max",
        "clock_est_ns",
        "bram_18k",
        "dsp",
        "ff",
        "lut",
        "uram",
    ]
    delta: Dict[str, Any] = {}
    ratio: Dict[str, Any] = {}
    for field in fields:
        b = getattr(baseline, field, None)
        c = getattr(candidate, field, None)
        if b is None or c is None:
            delta[field] = None
            ratio[field] = None
            continue
        delta[field] = c - b
        ratio[field] = (float(c) / float(b)) if float(b) != 0.0 else None
    area_base = _weighted_area(baseline)
    area_new = _weighted_area(candidate)
    if area_base is not None and area_new is not None:
        delta["weighted_area"] = area_new - area_base
        ratio["weighted_area"] = (area_new / area_base) if area_base else None
    return {
        "baseline": _metric_snapshot(baseline),
        "candidate": _metric_snapshot(candidate),
        "delta": delta,
        "ratio": ratio,
        "latency_speedup": (
            float(baseline.latency_max) / float(candidate.latency_max)
            if baseline.latency_max and candidate.latency_max
            else None
        ),
    }


def _classify_hls_effect(
    *,
    fills: Optional[Dict[str, str]],
    apply_ok: bool,
    hls_ok: bool,
    baseline: Optional[CsynthMetrics],
    candidate: Optional[CsynthMetrics],
    meta: Optional[Dict[str, Any]],
) -> str:
    failure_stage = str((meta or {}).get("failure_stage") or "")
    if failure_stage == "exact_candidate_duplicate":
        return "skipped_exact_duplicate"
    source_transform_changed = bool(((meta or {}).get("source_transform_manifest") or {}).get("changed"))
    if failure_stage == "no_fills" or (not fills and not source_transform_changed):
        return "no_valid_fills"
    if not apply_ok:
        return "not_applied"
    if not hls_ok:
        return "hls_failed"
    if baseline is None or candidate is None:
        return "metrics_missing"
    b_lat = baseline.latency_max
    c_lat = candidate.latency_max
    if not b_lat or not c_lat:
        return "latency_unknown"
    if c_lat < b_lat:
        return "latency_improved"
    if c_lat > b_lat:
        return "latency_regressed"
    resource_fields = ("bram_18k", "dsp", "ff", "lut", "uram")
    if any(getattr(baseline, f, None) != getattr(candidate, f, None) for f in resource_fields):
        return "latency_unchanged_resource_changed"
    return "latency_unchanged"


def _parse_int_cell(value: Any) -> Optional[int]:
    text = str(value or "").strip()
    return int(text) if re.fullmatch(r"\d+", text) else None


_LOW_TOP_LATENCY_IMPACT_RATIO = 0.001


def _report_top_instance_metrics(rpt_path: str) -> List[Dict[str, Any]]:
    """Parse direct child-instance latency from the top csynth report."""
    text = _read_text_if_exists(rpt_path)
    if not text:
        return []
    rows: List[Dict[str, Any]] = []
    in_latency = False
    in_instances = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped == "+ Latency:":
            in_latency = True
            continue
        if not in_latency:
            continue
        if stripped == "* Instance:":
            in_instances = True
            continue
        if stripped == "* Loop:":
            break
        if not in_instances or not stripped.startswith("|"):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if len(cells) < 9:
            continue
        latency_min = _parse_int_cell(cells[2])
        latency_max = _parse_int_cell(cells[3])
        instance = cells[0]
        module = cells[1]
        if not instance or not module or latency_max is None:
            continue
        rows.append({
            "instance": instance,
            "module": module,
            "latency_min": latency_min,
            "latency_max": latency_max,
        })
    return rows


def _report_top_loop_repeat_upper_bound(rpt_path: str) -> Optional[int]:
    """Conservatively multiply all bounded loop tripcounts in the top report.

    Multiplying sibling loops overestimates repetition, which is intentional:
    a target is called low impact only when it remains negligible under this
    conservative bound. Unknown tripcounts disable the hard gate.
    """
    if Path(rpt_path).suffix.lower() == ".xml":
        repeat = 1
        for row in xml_loop_metrics(rpt_path):
            if row["tripcount"] is None:
                return None
            repeat *= max(1, row["tripcount"])
        return repeat
    text = _read_text_if_exists(rpt_path)
    if not text:
        return None
    in_latency = False
    in_loops = False
    tripcounts: List[int] = []
    saw_loop_row = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped == "+ Latency:":
            in_latency = True
            continue
        if not in_latency:
            continue
        if stripped == "* Loop:":
            in_loops = True
            continue
        if in_loops and stripped.startswith("===="):
            break
        if not in_loops or not re.match(r"^\|\s*[+\-]", stripped):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if len(cells) < 8:
            continue
        saw_loop_row = True
        tripcount = _parse_int_cell(cells[6])
        if tripcount is None:
            return None
        tripcounts.append(max(1, tripcount))
    if not saw_loop_row:
        return 1
    repeat = 1
    for tripcount in tripcounts:
        repeat *= tripcount
    return repeat


def _report_loop_metrics(rpt_path: str) -> List[Dict[str, Any]]:
    """Parse loop-scoped metrics from Vitis child csynth reports."""
    p = Path(rpt_path)
    report_dir = p.parent
    if not report_dir.exists():
        return []

    rows: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, str, str]] = set()
    if p.suffix.lower() == ".xml":
        for report in sorted(report_dir.glob("*_csynth.xml")):
            module = parse_csynth(str(report)).top
            function = module.split("_Pipeline_", 1)[0]
            for loop in xml_loop_metrics(str(report)):
                loop_name = loop["loop"]
                line_match = re.search(r"VITIS_LOOP_(\d+)_", loop_name)
                source_line = int(line_match.group(1)) if line_match else None
                rows.append({
                    "scope": {"type": "loop", "function": function, "module": module,
                              "loop": loop_name, "source_line": source_line,
                              "loop_uid": canonical_loop_uid(function, loop_name, source_line)},
                    "metrics": {**{k: loop[k] for k in ("latency_min", "latency_max", "iteration_latency", "achieved_ii")},
                                "target_ii": None, "tripcount": str(loop["tripcount"]) if loop["tripcount"] is not None else "?",
                                "pipelined": loop["achieved_ii"] is not None},
                    "source": {"report": str(report), "parser_rule": "vitis_xml_loop_summary"},
                })
        return rows
    for report in sorted(report_dir.glob("*_csynth.rpt")):
        text = _read_text_if_exists(str(report))
        if not text:
            continue
        module_match = re.search(r"Vitis HLS Report for '([^']+)'", text)
        module = module_match.group(1) if module_match else report.stem.removesuffix("_csynth")
        function = module.split("_Pipeline_", 1)[0]
        for line in text.splitlines():
            if not re.match(r"^\s*\|-\s*[^|]+\|", line):
                continue
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if len(cells) < 8:
                continue
            loop_name = cells[0].lstrip("- ").strip()
            latency_min = _parse_int_cell(cells[1])
            latency_max = _parse_int_cell(cells[2])
            achieved_ii = _parse_int_cell(cells[4])
            target_ii = _parse_int_cell(cells[5])
            pipelined = cells[7].lower() == "yes"
            if not loop_name:
                continue
            if achieved_ii is None and latency_max is None:
                continue
            key = (module, loop_name, str(report))
            if key in seen:
                continue
            seen.add(key)
            line_match = re.search(r"VITIS_LOOP_(\d+)_", loop_name)
            source_line = int(line_match.group(1)) if line_match else None
            rows.append({
                "scope": {
                    "type": "loop",
                    "function": function,
                    "module": module,
                    "loop": loop_name,
                    "source_line": source_line,
                    "loop_uid": canonical_loop_uid(function, loop_name, source_line),
                },
                "metrics": {
                    "latency_min": latency_min,
                    "latency_max": latency_max,
                    "iteration_latency": _parse_int_cell(cells[3]),
                    "achieved_ii": achieved_ii,
                    "target_ii": target_ii,
                    "tripcount": cells[6],
                    "pipelined": pipelined,
                },
                "source": {
                    "report": str(report),
                    "parser_rule": "vitis_loop_detail_table",
                },
            })
    return rows


def _effective_baseline_actions(log_path: str) -> List[Dict[str, Any]]:
    text = _read_text_if_exists(log_path)
    if not text:
        return []
    actions: List[Dict[str, Any]] = []
    for line in text.splitlines():
        pipeline = re.search(
            r"automatically set the pipeline for Loop<\s*([^>]+)>\s+at\s+([^:()\s]+):(\d+):(\d+)",
            line,
            re.IGNORECASE,
        )
        if pipeline:
            actions.append({
                "family": "pipeline",
                "origin": "vitis_auto",
                "loop": pipeline.group(1).strip(),
                "file": pipeline.group(2).lstrip("./"),
                "line": int(pipeline.group(3)),
                "column": int(pipeline.group(4)),
            })
            continue
        partition = re.search(
            r"Inferring pragma 'array_partition\s+type=(\w+)\s+factor=(\d+)\s+dim=(\d+)' "
            r"for array '([^']+)'(?:.*?\(([^:()]+):(\d+):(\d+)\))?",
            line,
            re.IGNORECASE,
        )
        if partition:
            actions.append({
                "family": "array_partition",
                "origin": "vitis_auto",
                "partition_type": partition.group(1).lower(),
                "factor": int(partition.group(2)),
                "dim": int(partition.group(3)),
                "variable": partition.group(4),
                "file": str(partition.group(5) or "").lstrip("./"),
                "line": int(partition.group(6)) if partition.group(6) else None,
                "column": int(partition.group(7)) if partition.group(7) else None,
            })
    return actions


def baseline_diagnostics_from_artifacts(
    rpt_path: str,
    log_path: str = "",
    metrics: Optional[CsynthMetrics] = None,
    *,
    max_items: int = 8,
) -> Dict[str, Any]:
    """Extract generic baseline bottleneck signals for the LLM prompt.

    The prompt gets structured evidence only, never raw report/log text, so this
    remains portable across kernels and avoids benchmark-specific recipes.
    """

    texts = []
    for label, path in (("csynth_report", rpt_path), ("hls_log", log_path)):
        text = _read_text_if_exists(path)
        if text:
            texts.append((label, text))
    combined = "\n".join(text for _, text in texts)
    if not combined and metrics is None:
        return {}

    collected_bottlenecks: List[Dict[str, Any]] = []
    seen: Dict[Tuple[Any, ...], Dict[str, Any]] = {}

    def add_bottleneck(item: Dict[str, Any]) -> None:
        scope = item.get("scope") or {}
        source = item.get("source") or {}
        key = (
            item.get("type"),
            item.get("array"),
            item.get("port"),
            item.get("variable"),
            scope.get("loop_uid"),
            scope.get("function"),
            scope.get("module"),
            scope.get("loop") or item.get("loop"),
            scope.get("source_file") or source.get("file"),
            scope.get("source_line") or source.get("operation_line"),
        )
        if key in seen:
            previous = seen[key]
            for field in ("ii", "constraint_ii", "final_ii", "achieved_ii"):
                old_value = previous.get(field)
                new_value = item.get(field)
                if isinstance(new_value, int) and (not isinstance(old_value, int) or new_value > old_value):
                    previous[field] = new_value
            previous["evidence_count"] = int(previous.get("evidence_count") or 1) + 1
            return
        item = dict(item)
        item.setdefault("evidence_count", 1)
        seen[key] = item
        collected_bottlenecks.append(item)

    def log_scope(line: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        module_m = re.search(r"\bmodule\s+'([^']+)'", line, re.IGNORECASE)
        loop_m = re.search(r"\bloop\s+'([^']+)'", line, re.IGNORECASE)
        source_m = re.search(r"([A-Za-z0-9_./\\-]+\.(?:c|cc|cpp|cxx|h|hpp)):(\d+)", line)
        module = module_m.group(1) if module_m else ""
        loop = loop_m.group(1) if loop_m else ""
        if "_Pipeline_" in module:
            function = module.split("_Pipeline_", 1)[0]
        elif "_Outline_" in module:
            function = module.split("_Outline_", 1)[0]
        else:
            # Plain Vitis module names commonly preserve the source function
            # name (for example, a memory-port warning in module 'encode').
            # Downstream source discovery validates this candidate before it
            # can create a function-local action slot.
            function = module
        loop_line_m = re.search(r"VITIS_LOOP_(\d+)_", loop)
        loop_line = int(loop_line_m.group(1)) if loop_line_m else None
        source_file = source_m.group(1).replace("\\", "/") if source_m else ""
        operation_line = int(source_m.group(2)) if source_m else None
        scope: Dict[str, Any] = {"type": "loop"}
        if function:
            scope["function"] = function
        if module:
            scope["module"] = module
        if loop:
            scope["loop"] = loop
        if source_file:
            scope["source_file"] = source_file
        if loop_line is not None:
            scope["source_line"] = loop_line
        if function and loop:
            scope["loop_uid"] = canonical_loop_uid(function, loop, loop_line)
        source = {
            "artifact": "hls_log",
            "parser_rule": "vitis_schedule_warning",
        }
        if source_file:
            source["file"] = source_file
        if operation_line is not None:
            source["operation_line"] = operation_line
        return scope, source

    def bottleneck_impact(item: Dict[str, Any]) -> int:
        values = [
            item.get("achieved_ii"),
            item.get("final_ii"),
            item.get("constraint_ii"),
            item.get("ii"),
        ]
        ii_impact = max([int(x) for x in values if isinstance(x, int)] or [0])
        if ii_impact > 0:
            return ii_impact
        criticality = item.get("top_latency_criticality") or {}
        for key in ("impact_upper_bound_ratio", "impact_lower_bound_ratio"):
            try:
                ratio = float(criticality.get(key))
            except (TypeError, ValueError):
                continue
            return max(0, int(round(ratio * 1000.0)))
        try:
            return max(0, int(item.get("latency_max") or 0))
        except (TypeError, ValueError):
            return 0

    def balanced_bottlenecks(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if max_items <= 0 or len(items) <= max_items:
            return list(items)
        category_order = [
            "memory_port",
            "interface_port",
            "carried_dependence",
            "high_latency_unpipelined_loop",
            "baseline_loop_ii_over_1",
            "pipeline_ii_gap",
            "schedule_ii_constraint",
            "pipeline_implied_complete_unroll_risk",
            "variable_or_unknown_latency",
        ]
        selected: List[Dict[str, Any]] = []
        selected_ids: Set[int] = set()
        for category in category_order:
            matches = [x for x in items if x.get("type") == category]
            if not matches or len(selected) >= max_items:
                continue
            best = max(matches, key=lambda x: (bottleneck_impact(x), int(x.get("evidence_count") or 1)))
            selected.append(best)
            selected_ids.add(id(best))
        remaining = sorted(
            [x for x in items if id(x) not in selected_ids],
            key=lambda x: (-bottleneck_impact(x), str(x.get("type") or ""), str(x.get("loop") or "")),
        )
        selected.extend(remaining[: max(0, max_items - len(selected))])
        return selected[:max_items]

    if metrics is not None and metrics.latency_max is None:
        add_bottleneck({
            "type": "variable_or_unknown_latency",
            "evidence": "csynth_latency_unknown",
            "candidate_mechanisms": [
                "prefer_reported_loop_bottlenecks_over_top_latency",
                "avoid_speedup_claim_from_unknown_top_latency",
            ],
            "confidence": "high",
        })

    loop_metrics = _report_loop_metrics(rpt_path)
    top_instances = _report_top_instance_metrics(rpt_path)
    top_repeat_upper_bound = _report_top_loop_repeat_upper_bound(rpt_path)
    top_latency_max = metrics.latency_max if metrics is not None else None

    def scope_criticality(scope: Dict[str, Any]) -> Dict[str, Any]:
        function = str((scope or {}).get("function") or "").strip()
        base = {
            "status": "UNKNOWN",
            "function": function,
            "low_impact_ratio_threshold": _LOW_TOP_LATENCY_IMPACT_RATIO,
            "policy": "unknown_is_not_low_impact",
        }
        if not function or not isinstance(top_latency_max, int) or top_latency_max <= 0:
            return base
        matches = [row for row in top_instances if str(row.get("module") or "") == function]
        if not matches or not isinstance(top_repeat_upper_bound, int) or top_repeat_upper_bound <= 0:
            return base
        instance_latency_max = max(int(row.get("latency_max") or 0) for row in matches)
        if instance_latency_max <= 0:
            return base
        impact_upper_bound_cycles = min(
            top_latency_max,
            instance_latency_max * top_repeat_upper_bound,
        )
        impact_upper_bound_ratio = impact_upper_bound_cycles / float(top_latency_max)
        status = (
            "LOW"
            if impact_upper_bound_ratio < _LOW_TOP_LATENCY_IMPACT_RATIO
            else "MATERIAL"
        )
        return {
            **base,
            "status": status,
            "instance_latency_max": instance_latency_max,
            "top_loop_repeat_upper_bound": top_repeat_upper_bound,
            "impact_upper_bound_cycles": impact_upper_bound_cycles,
            "impact_upper_bound_ratio": round(impact_upper_bound_ratio, 8),
            "policy": "conservative_top_instance_repeat_upper_bound",
        }

    for loop_record in loop_metrics:
        criticality = scope_criticality(loop_record.get("scope") or {})
        loop_latency_max = (loop_record.get("metrics") or {}).get("latency_max")
        if (
            criticality.get("status") == "UNKNOWN"
            and isinstance(loop_latency_max, int)
            and loop_latency_max > 0
            and isinstance(top_latency_max, int)
            and top_latency_max > 0
        ):
            direct_ratio = min(1.0, loop_latency_max / float(top_latency_max))
            if direct_ratio >= _LOW_TOP_LATENCY_IMPACT_RATIO:
                criticality = {
                    **criticality,
                    "status": "MATERIAL",
                    "loop_latency_max": loop_latency_max,
                    "impact_lower_bound_cycles": loop_latency_max,
                    "impact_lower_bound_ratio": round(direct_ratio, 8),
                    "policy": "direct_loop_latency_lower_bound",
                }
        loop_record["top_latency_criticality"] = criticality
    effective_actions = _effective_baseline_actions(log_path)
    top_instance_hotspots: List[Dict[str, Any]] = []
    if isinstance(top_latency_max, int) and top_latency_max > 0:
        auto_source_files_by_line: Dict[int, Set[str]] = {}
        for action in effective_actions:
            if not isinstance(action, dict):
                continue
            try:
                action_line = int(action.get("line"))
            except (TypeError, ValueError):
                continue
            action_file = str(action.get("file") or "").replace("\\", "/")
            if action_file:
                auto_source_files_by_line.setdefault(action_line, set()).add(action_file)

        for instance in top_instances:
            module = str(instance.get("module") or "").strip()
            try:
                instance_latency_max = int(instance.get("latency_max") or 0)
            except (TypeError, ValueError):
                continue
            if not module or instance_latency_max <= 0:
                continue
            impact_ratio = min(1.0, instance_latency_max / float(top_latency_max))
            if impact_ratio < _LOW_TOP_LATENCY_IMPACT_RATIO:
                continue

            module_match = re.match(r"^(.+?)_(Pipeline|Outline)_(.+)$", module)
            criticality = {
                "status": "MATERIAL",
                "function": module_match.group(1) if module_match else module,
                "instance_latency_max": instance_latency_max,
                "impact_upper_bound_cycles": min(top_latency_max, instance_latency_max),
                "impact_upper_bound_ratio": round(impact_ratio, 8),
                "low_impact_ratio_threshold": _LOW_TOP_LATENCY_IMPACT_RATIO,
                "policy": "top_instance_latency_fraction_upper_bound",
            }
            if module_match:
                function, instance_kind, loop = module_match.groups()
                source_lines: List[int] = []
                for line_match in re.finditer(r"VITIS_LOOP_(\d+)_", loop):
                    source_line = int(line_match.group(1))
                    if source_line not in source_lines:
                        source_lines.append(source_line)
                source_files = sorted({
                    source_file
                    for source_line in source_lines
                    for source_file in auto_source_files_by_line.get(source_line, set())
                })
                scope: Dict[str, Any] = {
                    "type": "loop",
                    "function": function,
                    "module": module,
                    "loop": loop,
                    "loop_uid": canonical_loop_uid(
                        function,
                        loop,
                        source_lines[0] if source_lines else None,
                    ),
                }
                if source_lines:
                    scope["source_line"] = source_lines[0]
                    scope["member_source_lines"] = source_lines
                if len(source_files) == 1:
                    scope["source_file"] = source_files[0]
                hotspot = {
                    "type": "reported_material_loop",
                    "scope": scope,
                    "loop": loop,
                    "latency_max": instance_latency_max,
                    "pipelined": instance_kind == "Pipeline",
                    "source": {
                        "artifact": "csynth_report",
                        "parser_rule": "top_instance_pipeline_hotspot",
                    },
                    "evidence": "top_instance_latency_fraction",
                    "candidate_mechanisms": [
                        "bounded_unroll_or_parallelism",
                        "supporting_memory_bandwidth_for_arrays_used_by_this_loop",
                        "loop_restructure_if_allowed",
                    ],
                    "confidence": "medium",
                    "top_latency_criticality": criticality,
                }
            else:
                hotspot = {
                    "type": "high_latency_function_instance",
                    "scope": {
                        "type": "function",
                        "function": module,
                        "module": module,
                    },
                    "latency_max": instance_latency_max,
                    "source": {
                        "artifact": "csynth_report",
                        "parser_rule": "top_instance_function_hotspot",
                    },
                    "evidence": "top_instance_latency_fraction",
                    "candidate_mechanisms": [
                        "source_backed_inner_loop_schedule_or_parallelism",
                        "function_structure_or_dataflow_if_legal",
                    ],
                    "confidence": "medium",
                    "top_latency_criticality": criticality,
                }
            top_instance_hotspots.append(hotspot)
            add_bottleneck(hotspot)
    for loop_record in loop_metrics:
        scope = loop_record.get("scope") or {}
        loop_values = loop_record.get("metrics") or {}
        criticality = loop_record.get("top_latency_criticality") or {}
        if str(criticality.get("status") or "").upper() != "MATERIAL":
            continue
        if loop_values.get("pipelined") is True:
            continue
        latency_max = loop_values.get("latency_max")
        if not isinstance(latency_max, int) or latency_max <= 0:
            continue
        add_bottleneck({
            "type": "high_latency_unpipelined_loop",
            "scope": scope,
            "loop": scope.get("loop"),
            "latency_max": latency_max,
            "tripcount": loop_values.get("tripcount"),
            "pipelined": loop_values.get("pipelined"),
            "source": loop_record.get("source"),
            "evidence": "loop_scoped_csynth_metrics",
            "candidate_mechanisms": [
                "pipeline_or_ii_tuning",
                "loop_flatten_or_structure",
                "bounded_unroll_or_parallelism_after_schedule",
                "supporting_memory_bandwidth_for_arrays_used_by_this_loop",
            ],
            "confidence": "medium",
            "top_latency_criticality": criticality,
        })
    for loop_record in loop_metrics:
        scope = loop_record.get("scope") or {}
        loop_values = loop_record.get("metrics") or {}
        achieved_ii = loop_values.get("achieved_ii")
        target_ii = loop_values.get("target_ii")
        if not isinstance(achieved_ii, int) or achieved_ii <= 1:
            continue
        add_bottleneck({
            "type": "baseline_loop_ii_over_1",
            "scope": scope,
            "loop": scope.get("loop"),
            "achieved_ii": achieved_ii,
            "target_ii": target_ii,
            "source": loop_record.get("source"),
            "evidence": "loop_scoped_csynth_metrics",
            "candidate_mechanisms": [
                "memory_support",
                "dependency_or_recurrence_reduction",
                "loop_restructure_if_allowed",
            ],
            "confidence": "high",
            "top_latency_criticality": loop_record.get("top_latency_criticality"),
        })

    for source, text in texts:
        for line in text.splitlines():
            low = line.lower()
            if "limited memory ports" in low:
                arr_m = re.search(r"\barray\s+'([^']+)'", line, re.IGNORECASE)
                port_m = re.search(r"\bport\s+'([^']+)'", line, re.IGNORECASE)
                op_m = re.search(r"Unable to schedule\s+'([^']+)'\s+operation", line, re.IGNORECASE)
                ii_m = re.search(r"\bII\s*[:=]\s*(\d+)", line, re.IGNORECASE)
                scope, source_record = log_scope(line)
                array = arr_m.group(1) if arr_m else ""
                port = port_m.group(1) if port_m else ""
                add_bottleneck({
                    "type": "memory_port" if array else "interface_port",
                    "array": array,
                    "port": port,
                    "operation": op_m.group(1) if op_m else "",
                    "constraint_ii": int(ii_m.group(1)) if ii_m else None,
                    "loop": scope.get("loop") or "",
                    "scope": scope,
                    "source": {**source_record, "artifact": source},
                    "evidence": "limited_memory_ports",
                    "candidate_mechanisms": [
                        "array_partition_or_reshape" if array else "interface_or_burst_restructure",
                        "local_buffer_banking" if array else "source_transform_if_allowed",
                    ],
                    "confidence": "high",
                })
                continue

            if "carried dependence constraint" in low:
                variable_m = re.search(r"\bon\s+(?:local\s+variable|variable|port)\s+'([^']+)'", line, re.IGNORECASE)
                ii_m = re.search(r"\bII\s*[:=]\s*(\d+)", line, re.IGNORECASE)
                scope, source_record = log_scope(line)
                add_bottleneck({
                    "type": "carried_dependence",
                    "variable": variable_m.group(1) if variable_m else "",
                    "constraint_ii": int(ii_m.group(1)) if ii_m else None,
                    "loop": scope.get("loop") or "",
                    "scope": scope,
                    "source": {**source_record, "artifact": source},
                    "evidence": "carried_dependence_constraint",
                    "candidate_mechanisms": [
                        "dependency_or_recurrence_reduction",
                        "source_restructure_if_allowed",
                    ],
                    "confidence": "high",
                })
                continue

            if "pipelining result" in low:
                target_m = re.search(r"Target\s+II\s*[:=]\s*(\d+)", line, re.IGNORECASE)
                final_m = re.search(r"Final\s+II\s*[:=]\s*(\d+)", line, re.IGNORECASE)
                loop_m = re.search(r"\bloop\s+'([^']+)'", line, re.IGNORECASE)
                target_ii = int(target_m.group(1)) if target_m else None
                final_ii = int(final_m.group(1)) if final_m else None
                if target_ii is not None and final_ii is not None and final_ii > target_ii:
                    scope, source_record = log_scope(line)
                    add_bottleneck({
                        "type": "pipeline_ii_gap",
                        "loop": scope.get("loop") or (loop_m.group(1) if loop_m else ""),
                        "target_ii": target_ii,
                        "final_ii": final_ii,
                        "scope": scope,
                        "source": {**source_record, "artifact": source},
                        "evidence": "pipeline_final_ii_exceeds_target",
                        "candidate_mechanisms": [
                            "memory_support",
                            "dependency_reduction",
                        ],
                        "confidence": "high",
                    })
                continue

            if (
                "ii violation" in low
                or "unable to achieve" in low and " ii" in low
                or "cannot achieve" in low and " ii" in low
            ):
                scope, source_record = log_scope(line)
                add_bottleneck({
                    "type": "schedule_ii_constraint",
                    "loop": scope.get("loop") or "",
                    "scope": scope,
                    "source": {**source_record, "artifact": source},
                    "evidence": "ii_constraint_message",
                    "candidate_mechanisms": [
                        "memory_support",
                        "dependency_reduction",
                        "less_aggressive_pipeline",
                    ],
                    "confidence": "medium",
                })
                continue

            if "complete unroll implied by the pipeline pragma" in low:
                scope, source_record = log_scope(line)
                add_bottleneck({
                    "type": "pipeline_implied_complete_unroll_risk",
                    "loop": scope.get("loop") or "",
                    "scope": scope,
                    "source": {**source_record, "artifact": source},
                    "evidence": "pipeline_implied_complete_unroll",
                    "candidate_mechanisms": [
                        "avoid_outer_symbolic_pipeline",
                        "prefer_inner_bounded_loop",
                    ],
                    "confidence": "high",
                })

    for item in collected_bottlenecks:
        if not item.get("top_latency_criticality"):
            item["top_latency_criticality"] = scope_criticality(item.get("scope") or {})

    bottlenecks = balanced_bottlenecks(collected_bottlenecks)
    causal_types = {"memory_port", "interface_port", "carried_dependence"}
    causal_bottlenecks = [x for x in collected_bottlenecks if x.get("type") in causal_types]
    arrays = sorted({
        str(x.get("array"))
        for x in collected_bottlenecks
        if x.get("type") == "memory_port" and x.get("array")
    })
    loops = sorted({
        str(x.get("loop"))
        for x in collected_bottlenecks
        if x.get("type") in {"baseline_loop_ii_over_1", "pipeline_ii_gap", "schedule_ii_constraint"}
        and x.get("loop")
    })
    return {
        "available": bool(texts or metrics is not None),
        "sources": [label for label, _ in texts],
        "function_metrics": {
            "scope": {"type": "function", "function": metrics.top if metrics else ""},
            "metrics": _metric_snapshot(metrics),
            "semantic_note": "transaction interval is function-scoped and must not be projected onto a loop",
        },
        "effective_baseline": {
            "loop_metrics": loop_metrics,
            "inferred_actions": effective_actions,
            "top_instance_metrics": top_instances,
            "top_instance_hotspots": top_instance_hotspots,
        },
        "bottlenecks": bottlenecks,
        "causal_bottlenecks": causal_bottlenecks,
        "arrays_with_port_pressure": arrays,
        "loops_with_ii_gap": loops,
        "top_latency_criticality_policy": {
            "metric": "conservative_top_instance_repeat_upper_bound",
            "low_impact_ratio_threshold": _LOW_TOP_LATENCY_IMPACT_RATIO,
            "top_loop_repeat_upper_bound": top_repeat_upper_bound,
            "unknown_is_negative_evidence": False,
            "hard_gate_status": "LOW",
        },
        "prompt_policy": (
            "Use diagnostics only at their typed scope. Treat the design as a delta from the effective baseline; "
            "do not project function transaction interval onto loops or invent task-specific recipes. "
            "An achieved-II gap identifies a symptom, not support for another PIPELINE pragma; select an action only when it addresses a reported limiter. "
            "Reject targets whose conservative top-latency impact upper bound is LOW; UNKNOWN criticality is not negative evidence."
        ),
    }


def bind_diagnostic_loop_owners(
    diagnostics: Dict[str, Any],
    kernel_dir: str,
    dataset_tcl: str,
) -> Dict[str, Any]:
    """Restore source function ownership lost by Vitis loop inlining."""
    symbols = discover_source_symbols(kernel_dir, dataset_tcl)
    loops = [
        loop
        for function_loops in (symbols.get("loops_by_func") or {}).values()
        for loop in function_loops.values()
    ]
    callers = {
        callee: {str(site.get("caller") or "") for site in sites}
        for callee, sites in (symbols.get("callsites_by_callee") or {}).items()
    }

    def reachable_from(owner: str, report_function: str) -> bool:
        pending, visited = [owner], set()
        while pending:
            function = pending.pop()
            if function == report_function:
                return True
            if function not in visited:
                visited.add(function)
                pending.extend(callers.get(function, set()))
        return False

    records: List[Dict[str, Any]] = []
    effective = diagnostics.get("effective_baseline") or {}
    for key in ("loop_metrics", "top_instance_hotspots"):
        records.extend(x for x in effective.get(key) or [] if isinstance(x, dict))
    for key in ("bottlenecks", "causal_bottlenecks"):
        records.extend(x for x in diagnostics.get(key) or [] if isinstance(x, dict))

    seen: Set[int] = set()
    for record in records:
        if id(record) in seen:
            continue
        seen.add(id(record))
        scope = record.get("scope") or {}
        source_file = str(scope.get("source_file") or "").replace("\\", "/")
        source_name = source_file.rsplit("/", 1)[-1]
        source_lines = scope.get("member_source_lines") or [scope.get("source_line")]
        line_numbers = {
            int(line)
            for line in source_lines
            if isinstance(line, int) or str(line or "").isdigit()
        }
        matches = [
            loop
            for loop in loops
            if int(loop.header_line) in line_numbers
            and (
                not source_name
                or str(loop.file_rel).replace("\\", "/").rsplit("/", 1)[-1]
                == source_name
            )
        ]
        binding_status = "exact_file_line"
        if not line_numbers:
            # Inlined pipeline reports name the caller, while warning locations
            # point inside the callee loop body rather than at its header.
            source = record.get("source") or {}
            source_name = source_name or str(source.get("file") or "").replace(
                "\\", "/"
            ).rsplit("/", 1)[-1]
            operation_line = source.get("operation_line")
            operation_line = (
                int(operation_line) if str(operation_line or "").isdigit() else None
            )
            report_function = str(scope.get("function") or "")
            report_loop = str(scope.get("loop") or record.get("loop") or "")
            matches = []
            for owner, function_loops in (symbols.get("loops_by_func") or {}).items():
                if not reachable_from(owner, report_function):
                    continue
                members = sorted([
                    loop for loop in function_loops.values()
                    if loop.is_labeled
                    and re.search(r"(?:^|_)" + re.escape(loop.label) + r"(?:_|$)", report_loop)
                    and (not source_name or Path(loop.file_rel).name == source_name)
                ], key=lambda loop: loop.header_line)
                if not members or "_".join(loop.label for loop in members) != report_loop:
                    continue
                if any(
                    left.end_line is None or right.header_line > left.end_line
                    for left, right in zip(members, members[1:])  # noqa: RUF007 - Python 3.9
                ):
                    continue
                if operation_line is not None and not all(
                    loop.end_line is not None
                    and loop.header_line <= operation_line <= loop.end_line
                    for loop in members
                ):
                    continue
                matches.extend(members)
            binding_status = (
                "source_operation_and_call_graph" if operation_line is not None
                else "unique_nested_labels_and_call_graph"
            )
        owners = {loop.func for loop in matches}
        if len(owners) != 1:
            continue
        owner = next(iter(owners))
        primary = min(matches, key=lambda loop: int(loop.header_line))
        report_function = str(scope.get("function") or "")
        scope["function"] = owner
        scope["source_file"] = primary.file_rel
        scope["source_line"] = int(primary.header_line)
        scope["loop_uid"] = canonical_loop_uid(
            owner,
            str(scope.get("loop") or record.get("loop") or primary.label),
            int(primary.header_line),
        )
        scope["source_owner_binding"] = {
            "status": binding_status,
            "report_function": report_function,
        }
        if binding_status != "exact_file_line":
            scope["source_owner_function"] = owner
            scope["member_source_lines"] = sorted({int(loop.header_line) for loop in matches})
        record["scope"] = scope
    return diagnostics


def _llm_history_len(client: Any) -> int:
    history = getattr(client, "call_history", None)
    return len(history) if isinstance(history, list) else 0


def _llm_history_slice(client: Any, start: int) -> List[Dict[str, Any]]:
    history = getattr(client, "call_history", None)
    if not isinstance(history, list):
        return []
    return [dict(x) for x in history[max(0, start):]]


def _sum_llm_usage(calls_or_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    totals: Dict[str, Any] = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "prompt_tokens_details": {},
        "completion_tokens_details": {},
    }
    saw_usage = False
    for item in calls_or_records or []:
        usage = item.get("usage_total") if isinstance(item.get("usage_total"), dict) else item.get("usage")
        if not isinstance(usage, dict):
            continue
        saw_usage = True
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            val = usage.get(key)
            if isinstance(val, (int, float)):
                totals[key] += int(val)
        for detail_key in ("prompt_tokens_details", "completion_tokens_details"):
            detail = usage.get(detail_key)
            if not isinstance(detail, dict):
                continue
            out = totals[detail_key]
            for k, v in detail.items():
                if isinstance(v, (int, float)):
                    out[k] = int(out.get(k, 0)) + int(v)
    if not saw_usage:
        return {}
    if totals["total_tokens"] == 0:
        totals["total_tokens"] = totals["prompt_tokens"] + totals["completion_tokens"]
    if not totals["prompt_tokens_details"]:
        totals.pop("prompt_tokens_details", None)
    if not totals["completion_tokens_details"]:
        totals.pop("completion_tokens_details", None)
    return totals


def _finish_reason_is_truncated(reason: Any) -> bool:
    text = str(reason or "").strip().lower()
    return text in {"length", "max_tokens", "max_completion_tokens"} or "length" in text


def _candidate_llm_record(
    *,
    client: Any,
    history_start: int,
    ci: int,
    candidate_goal: str,
    llm_model: str,
    apply_mode: str,
    planner_prompt: str,
    llm_raw: str,
) -> Dict[str, Any]:
    calls = _llm_history_slice(client, history_start)
    finish_reasons = [c.get("finish_reason") for c in calls if c.get("finish_reason") is not None]
    usage_total = _sum_llm_usage(calls)
    return {
        "candidate_index": ci,
        "candidate_goal": candidate_goal or None,
        "llm_model": llm_model,
        "apply_mode": apply_mode,
        "num_llm_calls": len(calls),
        "usage_total": usage_total,
        "last_usage": getattr(client, "last_usage", None),
        "finish_reasons": finish_reasons,
        "last_finish_reason": getattr(client, "last_finish_reason", None),
        "truncated_by_finish_reason": any(_finish_reason_is_truncated(x) for x in finish_reasons),
        "response_meta": calls,
        "planner_prompt_chars": len(planner_prompt or ""),
        "llm_raw_chars": len(llm_raw or ""),
    }


def _fill_family_counts(fills: Optional[Dict[str, str]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for value in (fills or {}).values():
        for line in str(value or "").splitlines():
            m = re.search(r"#\s*pragma\s+HLS\s+([A-Za-z_][A-Za-z0-9_]*)", line)
            if not m:
                continue
            fam = m.group(1).lower()
            counts[fam] = counts.get(fam, 0) + 1
    return counts


_ARRAY_FILL_FAMILIES = {"array_partition", "array_reshape"}
_MEMORY_SUPPORT_FILL_FAMILIES = {"array_partition", "array_reshape", "bind_storage", "resource"}


def _pragma_family_text(line: str) -> str:
    m = re.match(r"^\s*#\s*pragma\s+HLS\s+([A-Za-z_][A-Za-z0-9_]*)\b", str(line or ""), flags=re.I)
    return m.group(1).lower() if m else ""


def _pragma_arg_text(line: str, name: str) -> str:
    m = re.search(rf"\b{re.escape(name)}\s*=\s*([A-Za-z_]\w*)", str(line or ""))
    return m.group(1) if m else ""


def _pragma_int_arg_text(line: str, name: str) -> Optional[int]:
    m = re.search(rf"\b{re.escape(name)}\s*=\s*([0-9]+)\b", str(line or ""))
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def _slot_allowed_var(slot: Dict[str, Any]) -> str:
    af = dict(slot.get("array_features") or {})
    for key in ("name",):
        val = str(af.get(key) or "").strip()
        if _SAFE_ID.match(val):
            return val
    card = dict(slot.get("current_target_causal_action_card") or {})
    ps = dict(slot.get("pragma_space") or {})
    for key in ("allowed_variable", "variable", "array_name", "var_name", "target_var"):
        val = str(card.get(key) or ps.get(key) or slot.get(key) or "").strip()
        if _SAFE_ID.match(val):
            return val
    for key in ("target", "canonical_target"):
        val = str(slot.get(key) or "").strip()
        if _SAFE_ID.match(val):
            return val
    return ""


def _normalize_pragma_action(line: str) -> str:
    body = re.sub(r"^\s*#\s*pragma\s+HLS\s+", "", str(line or "").strip(), flags=re.I)
    tokens = [tok for tok in re.split(r"\s+", body) if tok]
    if not tokens:
        return ""
    family = tokens[0].lower()
    positional: List[str] = []
    keyed: List[Tuple[str, str]] = []
    for token in tokens[1:]:
        if "=" in token:
            key, value = token.split("=", 1)
            keyed.append((key.lower(), value))
        else:
            positional.append(token.lower())
    keyed.sort()
    positional.sort()
    return " ".join(
        [family]
        + positional
        + [f"{key}={value}" for key, value in keyed]
    )


def _partition_type(line: str) -> str:
    explicit = _pragma_arg_text(line, "type").lower()
    if explicit:
        return explicit
    normalized = _normalize_pragma_action(line).split()
    for candidate in ("complete", "cyclic", "block"):
        if candidate in normalized:
            return candidate
    return ""


def _slot_action_scope(slot: Dict[str, Any]) -> Tuple[str, str, str, str]:
    file_rel = str(slot.get("file_rel") or "").replace("\\", "/")
    loop_uid = str(slot.get("loop_uid") or "").strip()
    if not loop_uid:
        loop_uid = str(slot.get("location") or slot.get("canonical_target") or "").strip()
    function = str(slot.get("function") or "").strip()
    return file_rel, function, loop_uid, _slot_allowed_var(slot)


def _drop_dominated_and_duplicate_actions(
    fills: Dict[str, str],
    slots: List[Dict[str, Any]],
) -> Tuple[Dict[str, str], Dict[str, Any]]:
    """Delete only actions proven redundant or dominated by the effective baseline."""
    slot_by_id = {str(slot.get("slot_id") or ""): slot for slot in slots or []}
    kept: Dict[str, str] = {}
    seen_actions: Set[Tuple[Tuple[str, str, str, str], str]] = set()
    seen_parameterized_loop_families: Dict[Tuple[Tuple[str, str, str, str], str], str] = {}
    dominated: List[Dict[str, Any]] = []
    low_impact: List[Dict[str, Any]] = []
    exact_action_duplicates: List[Dict[str, Any]] = []
    conflicting_actions: List[Dict[str, Any]] = []
    for slot_id, value in (fills or {}).items():
        slot = slot_by_id.get(str(slot_id), {})
        state = dict(slot.get("baseline_effective_state") or {})
        baseline_pipeline = dict(state.get("pipeline") or {})
        baseline_partition = dict(state.get("array_partition") or {})
        criticality_gate = dict(
            slot.get("criticality_gate")
            or ((slot.get("diagnostic_evidence") or {}).get("criticality_gate") or {})
        )
        output_lines: List[str] = []
        for line in str(value or "").splitlines():
            if not line.strip():
                continue
            family = _pragma_family_text(line)
            reason = ""
            if criticality_gate.get("hard_reject"):
                reason = str(criticality_gate.get("reason") or "low_top_latency_impact_upper_bound")
            elif family == "pipeline" and baseline_pipeline.get("present"):
                baseline_origin = str(baseline_pipeline.get("origin") or "").lower()
                target = baseline_pipeline.get("target_ii")
                achieved = baseline_pipeline.get("achieved_ii")
                proposed = _pragma_int_arg_text(line, "II")
                proposed_target = proposed if proposed is not None else 1
                # A report-observed or Vitis-auto pipeline is not equivalent
                # to an explicit source pragma.  Explicit placement can change
                # loop flattening and scheduling even at the same target II.
                # Only an already-explicit baseline directive can dominate an
                # identical generated directive.
                if baseline_origin in {"vitis_auto", "vitis_report"}:
                    pass
                elif baseline_pipeline.get("explicit_ii_retuning_allowed"):
                    baseline_ii = target if isinstance(target, int) else achieved
                    if isinstance(baseline_ii, int) and proposed_target == baseline_ii:
                        reason = f"identical_to_effective_baseline_pipeline_ii={baseline_ii}"
                elif isinstance(target, int) and proposed_target >= target:
                    reason = f"baseline_pipeline_target_ii={target}"
                elif not isinstance(target, int) and isinstance(achieved, int) and proposed_target >= achieved:
                    reason = f"baseline_pipeline_achieved_ii={achieved}"
            elif family == "unroll":
                tripcount = _static_loop_tripcount(slot)
                factor = _pragma_int_arg_text(line, "factor")
                relaxation = slot.get("mechanism_relaxation_policy") or {}
                try:
                    max_unroll = int(relaxation.get("max_unroll_factor") or 0)
                except (TypeError, ValueError):
                    max_unroll = 0
                bounded_full_unroll = bool(relaxation.get("full_unroll_allowed")) and (
                    max_unroll > 0
                )
                if isinstance(tripcount, int) and tripcount <= 1:
                    reason = f"static_tripcount={tripcount}_makes_unroll_redundant"
                elif (
                    isinstance(tripcount, int)
                    and isinstance(factor, int)
                    and factor > tripcount
                    and not (bounded_full_unroll and factor <= max_unroll)
                ):
                    reason = f"unroll_factor_exceeds_static_tripcount={tripcount}"
            elif family == "array_partition" and baseline_partition.get("present"):
                same_variable = _pragma_arg_text(line, "variable") == str(baseline_partition.get("variable") or "")
                proposed_type = _partition_type(line)
                same_type = proposed_type == str(baseline_partition.get("type") or "").lower()
                proposed_factor = _pragma_int_arg_text(line, "factor")
                baseline_factor = baseline_partition.get("factor")
                same_factor = proposed_factor == baseline_factor or (
                    proposed_type == "complete" and proposed_factor is None and baseline_factor is None
                )
                proposed_dim = _pragma_int_arg_text(line, "dim") or 1
                baseline_dim = baseline_partition.get("dim") or 1
                if same_variable and same_type and same_factor and proposed_dim == baseline_dim:
                    reason = "identical_to_effective_baseline_partition"
            if reason:
                rejected = {"slot_id": slot_id, "pragma": line.strip(), "reason": reason}
                dominated.append(rejected)
                if criticality_gate.get("hard_reject"):
                    low_impact.append(rejected)
                continue

            action_key = (_slot_action_scope(slot), _normalize_pragma_action(line))
            if action_key in seen_actions:
                exact_action_duplicates.append({"slot_id": slot_id, "pragma": line.strip()})
                continue
            scope_family = (action_key[0], family)
            if family in {"pipeline", "unroll"} and scope_family in seen_parameterized_loop_families:
                conflicting_actions.append({
                    "slot_id": slot_id,
                    "pragma": line.strip(),
                    "conflicts_with": seen_parameterized_loop_families[scope_family],
                    "reason": f"multiple_{family}_parameterizations_for_same_loop",
                })
                continue
            seen_actions.add(action_key)
            if family in {"pipeline", "unroll"}:
                seen_parameterized_loop_families[scope_family] = line.strip()
            output_lines.append(line.strip())
        if output_lines:
            kept[str(slot_id)] = "\n".join(output_lines) + "\n"
    return kept, {
        "mode": "delete_only",
        "dominated_action_count": len(dominated),
        "dominated_actions": dominated,
        "low_impact_action_count": len(low_impact),
        "low_impact_actions": low_impact,
        "within_candidate_exact_duplicate_count": len(exact_action_duplicates),
        "within_candidate_exact_duplicates": exact_action_duplicates,
        "conflicting_action_count": len(conflicting_actions),
        "conflicting_actions": conflicting_actions,
    }


def _candidate_exact_signature(
    fills: Dict[str, str],
    slots: List[Dict[str, Any]],
) -> Tuple[str, List[Dict[str, Any]]]:
    slot_by_id = {str(slot.get("slot_id") or ""): slot for slot in slots or []}
    rows: List[Dict[str, Any]] = []
    for slot_id, value in (fills or {}).items():
        slot = slot_by_id.get(str(slot_id), {})
        for line in str(value or "").splitlines():
            normalized = _normalize_pragma_action(line)
            if normalized:
                rows.append({
                    "scope": list(_slot_action_scope(slot)),
                    "action": normalized,
                })
    rows.sort(key=lambda row: json.dumps(row, sort_keys=True))
    return json.dumps(rows, sort_keys=True, separators=(",", ":")), rows


def _candidate_mechanism_signature(
    fills: Dict[str, str],
    slots: List[Dict[str, Any]],
) -> Tuple[str, Dict[str, Any]]:
    slot_by_id = {str(slot.get("slot_id") or ""): slot for slot in slots or []}
    families: Set[str] = set()
    loop_scopes: Set[str] = set()
    memory_variables: Set[str] = set()
    for slot_id, value in (fills or {}).items():
        slot = slot_by_id.get(str(slot_id), {})
        for line in str(value or "").splitlines():
            family = _pragma_family_text(line)
            if not family:
                continue
            families.add(family)
            if family in {"pipeline", "unroll", "loop_flatten"}:
                loop_scopes.add(str(slot.get("loop_uid") or slot.get("location") or ""))
            if family in _MEMORY_SUPPORT_FILL_FAMILIES:
                variable = _pragma_arg_text(line, "variable") or _slot_allowed_var(slot)
                if variable:
                    memory_variables.add(variable)
    summary = {
        "families": sorted(families),
        "loop_scopes": sorted(x for x in loop_scopes if x),
        "memory_variables": sorted(memory_variables),
    }
    return json.dumps(summary, sort_keys=True, separators=(",", ":")), summary


def _fill_line_count(fills: Dict[str, str]) -> int:
    return sum(1 for v in (fills or {}).values() for line in str(v or "").splitlines() if line.strip())


def _fill_action_rows(fills: Dict[str, str]) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for slot_id, value in (fills or {}).items():
        for line in str(value or "").splitlines():
            pragma = line.strip()
            if not pragma:
                continue
            rows.append({
                "slot_id": str(slot_id),
                "pragma": pragma,
                "normalized_action": _normalize_pragma_action(pragma),
            })
    return rows


def _removed_fill_actions(
    before: Dict[str, str],
    after: Dict[str, str],
    *,
    stage: str,
    reason: str,
) -> List[Dict[str, str]]:
    after_counts: Counter[Tuple[str, str]] = Counter(
        (row["slot_id"], row["normalized_action"]) for row in _fill_action_rows(after)
    )
    removed: List[Dict[str, str]] = []
    for row in _fill_action_rows(before):
        key = (row["slot_id"], row["normalized_action"])
        if after_counts.get(key, 0) > 0:
            after_counts[key] -= 1
            continue
        removed.append({
            "stage": stage,
            "slot_id": row["slot_id"],
            "pragma": row["pragma"],
            "reason": reason,
        })
    return removed


def _action_filter_removed_actions(meta: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for stage, key in (
        ("dominated_or_low_impact_filter", "dominated_actions"),
        ("exact_duplicate_filter", "within_candidate_exact_duplicates"),
        ("conflict_filter", "conflicting_actions"),
    ):
        for item in meta.get(key) or []:
            if not isinstance(item, dict):
                continue
            row = dict(item)
            row["stage"] = stage
            row.setdefault("reason", stage)
            rows.append(row)
    return rows


def _build_fill_lifecycle_trace(
    admission_audit: Dict[str, Any],
    *,
    admitted_fills: Dict[str, str],
    sanitized_fills: Dict[str, str],
    fill_guard_meta: Dict[str, Any],
    applied_counts: Dict[str, int],
) -> Dict[str, Any]:
    """Trace every raw fill through admission, sanitization, and application."""
    admitted_counts: Counter[Tuple[str, str]] = Counter(
        (row["slot_id"], row["normalized_action"])
        for row in _fill_action_rows(admitted_fills)
    )
    sanitized_counts: Counter[Tuple[str, str]] = Counter(
        (row["slot_id"], row["normalized_action"])
        for row in _fill_action_rows(sanitized_fills)
    )
    removed_by_action: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for removed in fill_guard_meta.get("removed_action_reasons") or []:
        if not isinstance(removed, dict):
            continue
        key = (
            str(removed.get("slot_id") or ""),
            _normalize_pragma_action(str(removed.get("pragma") or "")),
        )
        removed_by_action.setdefault(key, []).append(removed)

    records: List[Dict[str, Any]] = []
    for raw in admission_audit.get("records") or []:
        row = dict(raw)
        slot_id = str(row.get("slot_id") or "")
        normalized = str(row.get("normalized_action") or "")
        key = (slot_id, normalized)
        admitted = bool(row.get("admitted"))
        admitted_match = admitted and admitted_counts.get(key, 0) > 0
        if admitted_match:
            admitted_counts[key] -= 1
        row["admission"] = {
            "accepted": admitted_match,
            "reason": (
                "accepted"
                if admitted_match
                else "internal_admission_mismatch"
                if admitted
                else str(row.get("admission_reason") or "admission_rejected")
            ),
        }

        sanitized_match = admitted_match and sanitized_counts.get(key, 0) > 0
        if sanitized_match:
            sanitized_counts[key] -= 1
        removal = (removed_by_action.get(key) or [{}])[0]
        row["sanitization"] = {
            "accepted": sanitized_match,
            "stage": (
                "final_sanitized_fills"
                if sanitized_match
                else str(removal.get("stage") or "not_reached")
            ),
            "reason": (
                "accepted"
                if sanitized_match
                else str(
                    removal.get("reason")
                    or (
                        "not_reached_after_admission_rejection"
                        if not admitted_match
                        else "removed_without_recorded_reason"
                    )
                )
            ),
        }

        applied = sanitized_match and int(applied_counts.get(slot_id) or 0) > 0
        row["application"] = {
            "accepted": applied,
            "applied_count": int(applied_counts.get(slot_id) or 0),
            "reason": (
                "applied_to_template"
                if applied
                else (
                    "not_reached_after_sanitization_rejection"
                    if not sanitized_match
                    else "slot_anchor_not_applied"
                )
            ),
        }
        row["terminal_state"] = (
            "applied"
            if applied
            else "rejected_at_sanitization"
            if admitted_match
            else "rejected_at_admission"
        )
        records.append(row)

    return {
        "schema_version": "raw_admitted_sanitized_applied_v1",
        "raw_fill_count": len(records),
        "admitted_fill_count": sum(
            bool((row.get("admission") or {}).get("accepted")) for row in records
        ),
        "sanitized_fill_count": sum(
            bool((row.get("sanitization") or {}).get("accepted")) for row in records
        ),
        "applied_fill_count": sum(
            bool((row.get("application") or {}).get("accepted")) for row in records
        ),
        "records": records,
    }


def _memory_aliases(var_name: str) -> Set[str]:
    var = str(var_name or "").strip()
    if not var:
        return set()
    return {var, f"buff_{var}", f"buf_{var}", f"{var}_buf", f"{var}_buff"}


def _array_fill_vars(fills: Dict[str, str]) -> Set[str]:
    out: Set[str] = set()
    for value in (fills or {}).values():
        for line in str(value or "").splitlines():
            if _pragma_family_text(line) in _MEMORY_SUPPORT_FILL_FAMILIES:
                var = _pragma_arg_text(line, "variable")
                if var:
                    out.add(var)
    return out


def _pipeline_like_fill_lines(value: str) -> List[str]:
    return [
        line
        for line in str(value or "").splitlines()
        if _pragma_family_text(line) in {"pipeline", "unroll"}
    ]


def _slot_loop_accesses(slot: Dict[str, Any]) -> Set[str]:
    lf = dict(slot.get("loop_features") or {})
    out: Set[str] = set()
    for key in ("array_reads", "array_writes"):
        for name in lf.get(key) or []:
            s = str(name or "").strip()
            if s:
                out.add(s)
    return out


def _best_array_support_line(slot: Dict[str, Any]) -> str:
    lines = _array_support_lines_for_factor(slot, max_lines=1)
    return lines[0] if lines else ""


def _is_fixed_goal_template_strategy(llm_provider: str, generation_strategy: str) -> bool:
    provider = str(llm_provider or "").lower()
    strategy = str(generation_strategy or "")
    return (
        provider in {"openai", "ollama"}
        and True
    )


def _shared_mechanism_guard(
    fills: Dict[str, str],
    slots: List[Dict[str, Any]],
    *,
    kernel_id: str,
    candidate_goal: str,
    max_total_pragmas: int,
    llm_provider: str,
    generation_strategy: str,
) -> Tuple[Dict[str, str], Dict[str, Any]]:
    if not _is_fixed_goal_template_strategy(llm_provider, generation_strategy):
        return fills, {"enabled": False}

    slot_by_id = {str(s.get("slot_id") or ""): s for s in slots or []}
    out = dict(fills)
    meta: Dict[str, Any] = {
        "enabled": True,
        "mode": "no_add_no_rewrite",
        "provider": str(llm_provider or "").lower(),
        "generation_strategy": str(generation_strategy or ""),
        "kernel_id_seen": str(kernel_id or "").strip(),
        "candidate_goal": str(candidate_goal or ""),
        "pipeline_ii_downgrades": [],
        "added_memory_support": [],
        "would_downgrade_pipeline_ii": [],
        "would_add_memory_support": [],
        "note": "diagnostic only: final pragmas are exactly the sanitized LLM fills",
    }

    if not fills:
        return fills, meta

    for sid, value in list(out.items()):
        slot = slot_by_id.get(str(sid))
        if not slot:
            continue
        role = str((slot.get("loop_features") or {}).get("role") or "").lower()
        trip_raw = (slot.get("loop_features") or {}).get("tripcount_value")
        try:
            trip = int(trip_raw) if trip_raw is not None else None
        except (TypeError, ValueError):
            trip = None
        accesses = _slot_loop_accesses(slot)
        if not accesses or trip is None or trip < 32 or not any(tok in role for tok in ("accumulate", "reduction", "compute")):
            continue
        new_lines: List[str] = []
        changed = False
        for line in str(value or "").splitlines():
            if _pragma_family_text(line) == "pipeline":
                ii = _pragma_int_arg_text(line, "II")
                if ii is None or ii < 2:
                    new_lines.append("#pragma HLS PIPELINE II=2")
                    changed = True
                    continue
            new_lines.append(line)
        if changed:
            meta["would_downgrade_pipeline_ii"].append({
                "slot_id": sid,
                "reason": "compute/reduction memory loop uses tripcount >= 32",
                "diagnostic_fill": "\n".join(x for x in new_lines if str(x).strip()) + "\n",
            })

    selected_accesses: Set[str] = set()
    for sid, value in out.items():
        if not _pipeline_like_fill_lines(value):
            continue
        selected_accesses |= _slot_loop_accesses(slot_by_id.get(str(sid), {}))
    if not selected_accesses:
        return out, meta

    existing_vars = _array_fill_vars(out)
    existing_aliases = set().union(*[_memory_aliases(v) for v in existing_vars]) if existing_vars else set()
    support_candidates: List[Tuple[float, str, str, str]] = []
    for slot in slots or []:
        sid = str(slot.get("slot_id") or "")
        if not sid or sid in out:
            continue
        var = _slot_allowed_var(slot)
        if not var:
            continue
        aliases = _memory_aliases(var)
        support_overlap = aliases & selected_accesses
        if not support_overlap or aliases <= existing_aliases:
            continue
        line = _best_array_support_line(slot)
        if not line:
            continue
        score = float(slot.get("score") or slot.get("slot_score") or 0.0)
        score += 30.0 * len(support_overlap)
        if str(slot.get("slot_source") or "") == "historical_dse":
            score += 20.0
        if any((_pragma_int_arg_text(str(c), "dim") or 1) >= 2 for c in slot.get("candidates") or []):
            score += 10.0
        if str(((slot.get("array_features") or {}).get("scope") or "")).lower() == "local":
            score += 5.0
        support_candidates.append((score, sid, var, line))

    if support_candidates and (max_total_pragmas <= 0 or _fill_line_count(out) < max_total_pragmas):
        support_candidates.sort(key=lambda x: (-x[0], x[1]))
        _score, sid, var, line = support_candidates[0]
        meta["would_add_memory_support"].append({"slot_id": sid, "variable": var, "pragma": line})

    return out, meta


def _finalize_template_fills(
    fills: Dict[str, str],
    slots: List[Dict[str, Any]],
    *,
    kernel_id: str,
    candidate_goal: str = "",
    max_total_pragmas: int,
    llm_provider: str,
    generation_strategy: str,
    prompt_allowed_slot_ids: Optional[List[str]] = None,
    factor16_probe_action_graph: Optional[List[Dict[str, Any]]] = None,
    factor16_anchor_group_id: str = "",
    probe_only_action_graph: Optional[List[Dict[str, Any]]] = None,
    reject_probe_only_configuration: bool = False,
) -> Tuple[Dict[str, str], Dict[str, Any]]:
    if prompt_allowed_slot_ids is None:
        allowed_ids = [str(s.get("slot_id") or "").strip() for s in slots or [] if str(s.get("slot_id") or "").strip()]
    else:
        allowed_ids = [str(sid or "").strip() for sid in prompt_allowed_slot_ids if str(sid or "").strip()]
    filtered, action_filter_meta = _drop_dominated_and_duplicate_actions(fills or {}, slots)
    removed_action_reasons: List[Dict[str, Any]] = _action_filter_removed_actions(
        action_filter_meta
    )
    sanitized = sanitize_fills_dse_decided(
        filtered,
        allowed_slot_ids=allowed_ids,
        slot_rows=slots,
        max_total_pragmas=max_total_pragmas,
        bounded=False,
        mechanism_relaxation=True,
    )
    removed_action_reasons.extend(
        _removed_fill_actions(
            filtered,
            sanitized,
            stage="initial_sanitizer",
            reason="outside_prompt_slot_or_mechanism_relaxation_contract",
        )
    )
    guarded, guard_meta = _shared_mechanism_guard(
        sanitized,
        slots,
        kernel_id=kernel_id,
        candidate_goal=candidate_goal,
        max_total_pragmas=max_total_pragmas,
        llm_provider=llm_provider,
        generation_strategy=generation_strategy,
    )
    sanitized_after_guard = sanitize_fills_dse_decided(
        guarded,
        allowed_slot_ids=allowed_ids,
        slot_rows=slots,
        max_total_pragmas=max_total_pragmas,
        bounded=False,
        mechanism_relaxation=True,
    )
    removed_action_reasons.extend(
        _removed_fill_actions(
            guarded,
            sanitized_after_guard,
            stage="post_guard_sanitizer",
            reason="outside_prompt_slot_or_mechanism_relaxation_contract_after_guard",
        )
    )
    factor16_meta: Dict[str, Any] = {}
    probe_only_rejections: List[Dict[str, str]] = []
    if reject_probe_only_configuration and probe_only_action_graph:
        actions_by_slot: Dict[str, List[Dict[str, Any]]] = {}
        for group in probe_only_action_graph:
            for actions in ((group or {}).get("legal_action_closure") or {}).values():
                for action in actions or []:
                    slot_id = str((action or {}).get("slot_id") or "")
                    if slot_id:
                        actions_by_slot.setdefault(slot_id, []).append(action)
        final_slot_by_id = {
            str(slot.get("slot_id") or ""): slot for slot in slots or []
        }
        for slot_id, value in sanitized_after_guard.items():
            for line in str(value or "").splitlines():
                family = _pragma_family_text(line)
                matching_actions = [
                    action
                    for action in actions_by_slot.get(str(slot_id), [])
                    if family in {
                        str(action.get("kind") or ""),
                        *{
                            str(item)
                            for item in (action.get("direct_action_families") or [])
                        },
                    }
                ]
                if family == "pipeline" and any(
                    bool(
                        (action.get("compile_risk") or {}).get(
                            "pipeline_family_probe_only"
                        )
                        or (
                            (action.get("compile_risk") or {}).get("families")
                            or {}
                        ).get("pipeline", {}).get("pipeline_family_probe_only")
                    )
                    for action in matching_actions
                ):
                    probe_only_rejections.append({
                        "slot_id": str(slot_id),
                        "pragma": line,
                        "stage": "probe_only_configuration_guard",
                        "reason": "pipeline_family_probe_only",
                    })
                elif family == "unroll":
                    factor = _pragma_int_arg_text(line, "factor")
                    for action in matching_actions:
                        risk = action.get("compile_risk") or {}
                        unroll_risk = (
                            (risk.get("families") or {}).get("unroll") or risk
                        )
                        probe_factors = {
                            int(item)
                            for item in (
                                (
                                    action.get("parameter_envelope") or {}
                                ).get("compile_risk_probe_only_factors")
                                or []
                            )
                        }
                        if (
                            factor in probe_factors
                            or (
                                factor is None
                                and str(unroll_risk.get("risk") or "") == "high"
                            )
                        ):
                            probe_only_rejections.append({
                                "slot_id": str(slot_id),
                                "pragma": line,
                                "stage": "probe_only_configuration_guard",
                                "reason": (
                                    "implicit_full_unroll_probe_only"
                                    if factor is None
                                    else "bounded_unroll_factor_probe_only"
                                ),
                            })
                            break
                elif family == "loop_flatten":
                    structural_probe_only = any(
                        bool(
                            (action.get("compile_risk") or {}).get(
                                "structural_probe_only"
                            )
                        )
                        for action in matching_actions
                    )
                    nested_count = int(
                        (
                            final_slot_by_id.get(str(slot_id), {}).get(
                                "loop_features"
                            )
                            or {}
                        ).get("nested_loop_count")
                        or 0
                    )
                    if structural_probe_only:
                        probe_only_rejections.append({
                            "slot_id": str(slot_id),
                            "pragma": line,
                            "stage": "probe_only_configuration_guard",
                            "reason": "loop_flatten_compile_risk_probe_only",
                        })
                    elif nested_count <= 0:
                        probe_only_rejections.append({
                            "slot_id": str(slot_id),
                            "pragma": line,
                            "stage": "probe_only_configuration_guard",
                            "reason": "loop_flatten_without_nested_loop",
                        })
        if probe_only_rejections:
            sanitized_after_guard = {}
            removed_action_reasons.extend(probe_only_rejections)
    return sanitized_after_guard, {
        "input_fill_count": len(fills or {}),
        "sanitized_fill_count": len(sanitized),
        "final_fill_count": len(sanitized_after_guard),
        "line_count_before": _fill_line_count(fills or {}),
        "line_count_after": _fill_line_count(sanitized_after_guard),
        "removed_action_count": len(removed_action_reasons),
        "removed_action_reasons": removed_action_reasons,
        "action_filter": action_filter_meta,
        "guard": guard_meta,
        "factor16_compile_risk_probe": factor16_meta,
        "probe_only_configuration": {
            "hard_rejection_enabled": bool(
                reject_probe_only_configuration and probe_only_action_graph
            ),
            "rejected": bool(probe_only_rejections),
            "reasons": probe_only_rejections,
        },
    }


def _prompt_allowed_slot_ids(planner_prompt: str) -> Optional[List[str]]:
    context = _planner_context_from_prompt(planner_prompt)
    if context is None:
        return None
    if "slot_candidates" not in context:
        return []
    slots = context.get("slot_candidates")
    if not isinstance(slots, list):
        return []
    return [
        str(slot.get("slot_id") or "").strip()
        for slot in slots
        if isinstance(slot, dict) and str(slot.get("slot_id") or "").strip()
    ]


def _slots_with_prompt_contracts(
    slots: List[Dict[str, Any]],
    prompt_context: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Overlay planner-visible legality bounds onto raw insertion slots."""
    contracts = {
        str(slot.get("slot_id") or "").strip(): slot
        for slot in (prompt_context.get("slot_candidates") or [])
        if isinstance(slot, dict) and str(slot.get("slot_id") or "").strip()
    }
    out: List[Dict[str, Any]] = []
    for slot in slots or []:
        merged = dict(slot)
        contract = contracts.get(str(slot.get("slot_id") or "").strip()) or {}
        policy = contract.get("mechanism_relaxation_policy")
        if isinstance(policy, dict) and policy:
            merged["mechanism_relaxation_policy"] = dict(policy)
        evidence = contract.get("evidence") or {}
        diagnostic = evidence.get("diagnostic_evidence")
        if isinstance(diagnostic, dict) and diagnostic:
            merged["diagnostic_evidence"] = dict(diagnostic)
        if evidence.get("protected_reason"):
            merged["protected_reason"] = evidence.get("protected_reason")
        out.append(merged)
    return out


def _build_action_trace_ledger(
    *,
    raw_slots: List[Dict[str, Any]],
    planner_prompt: str,
    candidate_outcomes: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Trace mined slots through graph exposure, LLM selection, and HLS."""
    context = _planner_context_from_prompt(planner_prompt) or {}
    graph = [
        group
        for group in (context.get("bottleneck_action_graph") or [])
        if isinstance(group, dict)
    ]
    mined_ids = {
        str(slot.get("slot_id") or "")
        for slot in raw_slots or []
        if isinstance(slot, dict) and str(slot.get("slot_id") or "")
    }
    prompt_ids = {
        str(slot.get("slot_id") or "")
        for slot in (context.get("slot_candidates") or [])
        if isinstance(slot, dict) and str(slot.get("slot_id") or "")
    }
    graph_slot_groups: Dict[str, Set[str]] = {}
    graph_action_meta: Dict[str, Dict[str, Any]] = {}
    for group in graph:
        group_id = str(group.get("bottleneck_id") or "")
        closure = group.get("legal_action_closure") or {}
        for bucket, actions in (closure.items() if isinstance(closure, dict) else []):
            for action in actions or []:
                if not isinstance(action, dict):
                    continue
                slot_id = str(action.get("slot_id") or "")
                if not slot_id:
                    continue
                graph_slot_groups.setdefault(slot_id, set()).add(group_id)
                graph_action_meta.setdefault(slot_id, {
                    "kind": action.get("kind"),
                    "bucket": str(bucket),
                    "evidence_tier": action.get("evidence_tier"),
                    "access_arrays": action.get("access_arrays") or [],
                    "anchor_ranking": action.get("anchor_ranking") or {},
                })

    llm_outcomes = [
        outcome
        for outcome in candidate_outcomes or []
        if outcome.get("selection_surface") == "llm_only"
        and str(outcome.get("generator") or "").startswith("llm")
    ]
    exposed_transforms_by_group = {
        str(group.get("bottleneck_id") or ""): {
            str(option.get("kind") or "")
            for option in (group.get("source_transform_options") or [])
            if isinstance(option, dict) and str(option.get("kind") or "")
        }
        for group in graph
        if str(group.get("bottleneck_id") or "")
    }
    selected_transform_rows: List[Dict[str, Any]] = []
    for outcome in llm_outcomes:
        control = outcome.get("candidate_control") or {}
        variant = control.get("portfolio_variant") or {}
        plan = variant.get("source_transform_plan") or {}
        kind = str(plan.get("kind") or "none") if isinstance(plan, dict) else "none"
        if kind == "none":
            continue
        targets = {
            str(value) for value in (plan.get("targets") or []) if str(value)
        }
        exposed_groups = sorted(
            group_id
            for group_id, kinds in exposed_transforms_by_group.items()
            if group_id in targets and kind in kinds
        )
        speedup = outcome.get("speedup")
        transform_manifest = outcome.get("source_transform_manifest") or {}
        transform_applied = bool(transform_manifest.get("changed"))
        selected_transform_rows.append({
            "kind": kind,
            "target_bottleneck_ids": sorted(
                targets & set(exposed_transforms_by_group)
            ),
            "prompt_exposed_for_targets": bool(exposed_groups),
            "apply_ok": transform_applied,
            "hls_ok": transform_applied and outcome.get("hls_ok") is True,
            "speedup": (
                float(speedup)
                if transform_applied and isinstance(speedup, (int, float))
                else None
            ),
            "failure_stage": (
                outcome.get("failure_stage")
                or ("no_source_transform_match" if not transform_applied else "")
            ),
        })
    selected_ids = {
        str(slot_id)
        for outcome in llm_outcomes
        for slot_id in (outcome.get("slot_ids") or [])
        if str(slot_id)
    }
    lifecycle_records = [
        record
        for outcome in llm_outcomes
        for record in (
            (outcome.get("fill_lifecycle_trace") or {}).get("records") or []
        )
        if isinstance(record, dict)
    ]
    raw_selected_ids = {
        str(record.get("slot_id") or "")
        for record in lifecycle_records
        if str(record.get("slot_id") or "")
        and str(record.get("pragma") or "")
    }
    admitted_ids = {
        str(record.get("slot_id") or "")
        for record in lifecycle_records
        if bool((record.get("admission") or {}).get("accepted"))
    }
    sanitized_ids = {
        str(record.get("slot_id") or "")
        for record in lifecycle_records
        if bool((record.get("sanitization") or {}).get("accepted"))
    }
    applied_ids = {
        str(record.get("slot_id") or "")
        for record in lifecycle_records
        if bool((record.get("application") or {}).get("accepted"))
    }
    if not lifecycle_records:
        raw_selected_ids = set(selected_ids)
        admitted_ids = set(selected_ids)
        sanitized_ids = set(selected_ids)
        applied_ids = set(selected_ids)
    outcomes_by_slot: Dict[str, List[Dict[str, Any]]] = {}
    for outcome in llm_outcomes:
        for slot_id in outcome.get("slot_ids") or []:
            outcomes_by_slot.setdefault(str(slot_id), []).append(outcome)

    rows: List[Dict[str, Any]] = []
    for slot_id in sorted(
        mined_ids | set(graph_slot_groups) | prompt_ids | raw_selected_ids | selected_ids
    ):
        slot_outcomes = outcomes_by_slot.get(slot_id, [])
        apply_ok = any(outcome.get("apply_ok") is True for outcome in slot_outcomes)
        hls_ok = any(outcome.get("hls_ok") is True for outcome in slot_outcomes)
        speedups = [
            float(outcome.get("speedup"))
            for outcome in slot_outcomes
            if isinstance(outcome.get("speedup"), (int, float))
        ]
        graph_retained = slot_id in graph_slot_groups
        prompt_exposed = slot_id in prompt_ids
        llm_selected = slot_id in raw_selected_ids
        fill_admitted = slot_id in admitted_ids
        fill_sanitized = slot_id in sanitized_ids
        fill_applied = slot_id in applied_ids
        if not graph_retained:
            terminal_state = "not_referenced_by_action_graph"
        elif not prompt_exposed:
            terminal_state = "graph_action_not_exposed_to_prompt"
        elif not llm_selected:
            terminal_state = "not_selected_by_llm"
        elif not fill_admitted:
            terminal_state = "rejected_at_fill_admission"
        elif not fill_sanitized:
            terminal_state = "rejected_at_fill_sanitization"
        elif not fill_applied:
            terminal_state = "rejected_at_fill_application"
        elif not apply_ok:
            terminal_state = "rejected_or_failed_before_apply"
        elif not hls_ok:
            terminal_state = "hls_failed"
        elif speedups and max(speedups) > 1.0:
            terminal_state = "positive_hls_gain"
        else:
            terminal_state = "synthesized_without_positive_gain"
        rows.append({
            "slot_id": slot_id,
            "slot_mined": slot_id in mined_ids,
            "graph_retained": graph_retained,
            "prompt_exposed": prompt_exposed,
            "llm_selected": llm_selected,
            "fill_admitted": fill_admitted,
            "fill_sanitized": fill_sanitized,
            "fill_applied": fill_applied,
            "apply_ok_any": apply_ok,
            "hls_ok_any": hls_ok,
            "best_speedup": max(speedups) if speedups else None,
            "bottleneck_ids": sorted(graph_slot_groups.get(slot_id, set())),
            "action": graph_action_meta.get(slot_id) or {},
            "terminal_state": terminal_state,
        })

    bottleneck_rows: List[Dict[str, Any]] = []
    for group in graph:
        group_id = str(group.get("bottleneck_id") or "")
        group_slots = sorted(
            slot_id for slot_id, groups in graph_slot_groups.items() if group_id in groups
        )
        raw_selected_group_slots = sorted(set(group_slots) & raw_selected_ids)
        admitted_group_slots = sorted(set(group_slots) & admitted_ids)
        selected_group_slots = sorted(set(group_slots) & sanitized_ids)
        selected_transform_kinds = sorted({
            row["kind"]
            for row in selected_transform_rows
            if group_id in row["target_bottleneck_ids"]
        })
        exposed_roles = {
            {
                "schedule_actions": "schedule",
                "parallelism_actions": "parallelism",
                "bandwidth_actions": "banking",
                "structure_actions": "structure",
                "dependence_actions": "dependence",
            }.get(str((graph_action_meta.get(slot_id) or {}).get("bucket") or ""), "other")
            for slot_id in group_slots
        }
        if group.get("source_transform_options"):
            exposed_roles.add("structure")
        selected_roles = {
            {
                "schedule_actions": "schedule",
                "parallelism_actions": "parallelism",
                "bandwidth_actions": "banking",
                "structure_actions": "structure",
                "dependence_actions": "dependence",
            }.get(str((graph_action_meta.get(slot_id) or {}).get("bucket") or ""), "other")
            for slot_id in selected_group_slots
        }
        if selected_transform_kinds:
            selected_roles.add("structure")

        bottleneck_type = str((group.get("bottleneck") or {}).get("type") or "")
        missing_roles: Set[str] = set()
        selected_parallelism_needs_banking = any(
            (graph_action_meta.get(slot_id) or {}).get("bucket") == "parallelism_actions"
            and bool((graph_action_meta.get(slot_id) or {}).get("access_arrays"))
            for slot_id in selected_group_slots
        )
        if (
            "banking" in exposed_roles
            and "banking" not in selected_roles
            and (
                selected_parallelism_needs_banking
                or (
                    bottleneck_type == "memory_port"
                    and bool(selected_roles & {"schedule", "parallelism"})
                )
            )
        ):
            missing_roles.add("banking")
        if (
            selected_roles
            and selected_roles <= {"banking", "other"}
            and bottleneck_type != "memory_port"
            and bool(exposed_roles & {"schedule", "parallelism"})
        ):
            missing_roles.add("schedule_or_parallelism")
        closure_complete = bool(selected_roles) and not missing_roles
        actionability = group.get("actionability") or {}
        bottleneck_rows.append({
            "bottleneck_id": group_id,
            "type": bottleneck_type,
            "diagnosed": True,
            "graph_action_count": len(group_slots),
            "prompt_exposed_action_count": len(set(group_slots) & prompt_ids),
            "llm_raw_selected_slot_ids": raw_selected_group_slots,
            "llm_admitted_slot_ids": admitted_group_slots,
            "llm_selected_slot_ids": selected_group_slots,
            "llm_selected_transform_kinds": selected_transform_kinds,
            "exposed_closure_roles": sorted(exposed_roles),
            "selected_closure_roles": sorted(selected_roles),
            "missing_required_closure_roles": sorted(missing_roles),
            "closure_complete": closure_complete,
            "actionability": actionability,
            "unresolved_limiters": group.get("unresolved_limiters") or [],
        })

    graph_ids = set(graph_slot_groups)
    selected_bottlenecks = [row for row in bottleneck_rows if row["selected_closure_roles"]]
    complete_bottlenecks = [row for row in selected_bottlenecks if row["closure_complete"]]
    actionable_bottlenecks = [
        row for row in bottleneck_rows if bool((row.get("actionability") or {}).get("actionable"))
    ]
    selected_actionable_bottlenecks = [
        row for row in actionable_bottlenecks if row["selected_closure_roles"]
    ]
    return {
        "version": "action_trace_ledger_v3",
        "summary": {
            "mined_slot_count": len(mined_ids),
            "graph_slot_count": len(graph_ids),
            "prompt_slot_count": len(prompt_ids),
            "llm_raw_selected_slot_count": len(raw_selected_ids),
            "llm_admitted_slot_count": len(admitted_ids),
            "llm_sanitized_slot_count": len(sanitized_ids),
            "llm_applied_slot_count": len(applied_ids),
            "llm_selected_slot_count": len(raw_selected_ids),
            "llm_selected_transform_count": len(selected_transform_rows),
            "positive_hls_slot_count": sum(
                row["terminal_state"] == "positive_hls_gain" for row in rows
            ),
            "graph_slots_all_prompt_exposed": graph_ids <= prompt_ids,
            "llm_selected_slots_all_prompt_exposed": raw_selected_ids <= prompt_ids,
            "llm_selected_transforms_all_prompt_exposed": all(
                row["prompt_exposed_for_targets"] for row in selected_transform_rows
            ),
            "prompt_slots_all_mined": prompt_ids <= mined_ids,
            "actionable_bottleneck_count": len(actionable_bottlenecks),
            "selected_actionable_bottleneck_count": len(selected_actionable_bottlenecks),
            "selected_bottleneck_count": len(selected_bottlenecks),
            "closure_complete_bottleneck_count": len(complete_bottlenecks),
            "closure_complete_selected_fraction": (
                len(complete_bottlenecks) / len(selected_bottlenecks)
                if selected_bottlenecks
                else 0.0
            ),
            "full_closure_config": bool(selected_bottlenecks)
            and len(complete_bottlenecks) == len(selected_bottlenecks),
            "actionable_bottleneck_coverage": (
                len(selected_actionable_bottlenecks) / len(actionable_bottlenecks)
                if actionable_bottlenecks
                else 0.0
            ),
            "multi_actionable_bottleneck_selected": len(selected_actionable_bottlenecks) >= 2,
        },
        "bottlenecks": bottleneck_rows,
        "slots": rows,
        "source_transforms": selected_transform_rows,
    }


def _candidate_outcome_record(
    *,
    ci: int,
    candidate_goal: str,
    generator: str,
    candidate_family: Optional[str],
    fills: Optional[Dict[str, str]],
    slots: Optional[List[Dict[str, Any]]],
    baseline: Optional[CsynthMetrics] = None,
    run_dir: str,
    log_path: str,
    rpt_path: Optional[str],
    apply_ok: bool,
    apply_msg: str,
    hls_ok: bool,
    speedup: Optional[float],
    m_new: Optional[CsynthMetrics],
    meta: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    slot_ids = set()
    for sid in (fills or {}).keys():
        slot_ids.add(str(sid))
    slot_file_rels = set()
    for row in slots or []:
        if str(row.get("slot_id") or "") in slot_ids:
            slot_file_rels.add(str(row.get("file_rel") or ""))
    metric_delta = _candidate_metric_delta(baseline, m_new)
    hls_effect = _classify_hls_effect(
        fills=fills,
        apply_ok=apply_ok,
        hls_ok=hls_ok,
        baseline=baseline,
        candidate=m_new,
        meta=meta,
    )
    if generator == "deterministic_baseline":
        hls_effect = "baseline_noop"
    warning_summary = _hls_warning_summary(log_path)
    if (
        warning_summary.get("pragma_rejected_or_ignored_count")
        and hls_effect in {"latency_unchanged", "latency_unchanged_resource_changed"}
    ):
        hls_effect = "pragma_warning_latency_unchanged"
    candidate_control = (meta or {}).get("candidate_control") or {}
    portfolio_variant = candidate_control.get("portfolio_variant") or {}
    selection_surface = str(portfolio_variant.get("selection_surface") or "").strip()
    if not selection_surface:
        selection_surface = "baseline" if generator == "deterministic_baseline" else "llm_only"
    source_transform_manifest = (meta or {}).get("source_transform_manifest") or {}
    return {
        "candidate_index": ci,
        "candidate_goal": candidate_goal or None,
        "generator": generator,
        "candidate_family": candidate_family,
        "selection_surface": selection_surface,
        "fill_count": len(fills or {}),
        "fill_line_count": _fill_line_count(fills or {}),
        "dp_fills": dict(fills or {}),
        "pragma_family_counts": _fill_family_counts(fills),
        "slot_file_count": len([x for x in slot_file_rels if x]),
        "slot_ids": sorted(slot_ids),
        "applied_counts": (meta or {}).get("applied_counts") or {},
        "run_dir": run_dir,
        "log_path": log_path,
        "rpt_path": rpt_path,
        "apply_ok": bool(apply_ok),
        "apply_msg": apply_msg,
        "hls_ok": bool(hls_ok),
        "hls_effect": hls_effect,
        "vitis_warning_summary": warning_summary,
        "speedup": speedup,
        "selection_score": score_candidate(m_new) if m_new is not None else None,
        "baseline": baseline.__dict__ if baseline is not None else None,
        "new": m_new.__dict__ if m_new is not None else None,
        "metric_delta": metric_delta,
        "failure_stage": (meta or {}).get("failure_stage"),
        "failure_reason_short": (meta or {}).get("failure_reason_short"),
        "candidate_control": (meta or {}).get("candidate_control"),
        "fill_guard_meta": (meta or {}).get("fill_guard_meta") or {},
        "fill_lifecycle_trace": (
            ((meta or {}).get("fill_guard_meta") or {}).get("fill_lifecycle_trace")
            or {}
        ),
        "source_transform_manifest": source_transform_manifest,
        "source_transform_validation_mode": (meta or {}).get("source_transform_validation_mode"),
    }


def _retrieval_context_budget(rmeta: Dict[str, Any]) -> Dict[str, Any]:
    records = list((rmeta or {}).get("context_records") or [])
    if records and isinstance(records[0].get("context_budget"), dict):
        return dict(records[0].get("context_budget") or {})
    included = sum(int(r.get("included_chars", r.get("chars", 0)) or 0) for r in records if isinstance(r, dict))
    return {
        "max_chars": None,
        "included_text_chars": included,
        "retrieved_candidates": len(records),
        "included_records": len(records),
        "budget_exhausted": False,
        "first_skipped": {},
    }


def _prompt_audit(
    *,
    rmeta: Dict[str, Any],
    max_context_chars: int,
    planner_prompt: str,
    candidate_records: List[Dict[str, Any]],
    llm_truncated: bool,
) -> Dict[str, Any]:
    prompt_chars = len(planner_prompt or "")
    context_budget = _retrieval_context_budget(rmeta)
    usage_total = _sum_llm_usage(candidate_records)
    prompt_tokens = usage_total.get("prompt_tokens") if isinstance(usage_total, dict) else None
    return {
        "max_context_chars": int(max_context_chars),
        "retrieval_context_budget": context_budget,
        "retrieval_context_budget_exhausted": bool(context_budget.get("budget_exhausted")),
        "planner_prompt_chars": prompt_chars,
        "planner_prompt_saved": bool(planner_prompt),
        "input_prompt_truncated_by_api": False,
        "input_prompt_truncation_note": "OpenAI-compatible chat APIs reject over-length inputs rather than silently truncating; budget exhaustion here refers to local retrieval-context construction.",
        "llm_output_truncated_by_finish_reason": bool(llm_truncated),
        "llm_prompt_tokens": prompt_tokens,
    }


def _empty_metrics(top: str) -> CsynthMetrics:
    return CsynthMetrics(
        top=top or "top",
        clock_target_ns=None,
        clock_est_ns=None,
        latency_min=None,
        latency_max=None,
        ii_min=None,
        ii_max=None,
        bram_18k=None,
        dsp=None,
        ff=None,
        lut=None,
        uram=None,
        loops=[],
    )


def detect_existing_directives(dataset_tcl: str) -> Dict[str, bool]:
    p = Path(dataset_tcl)
    txt = p.read_text(encoding="utf-8", errors="ignore") if p.exists() else ""
    return {
        "pipeline": bool(re.search(r"set_directive_pipeline", txt)),
        "dataflow": bool(re.search(r"set_directive_dataflow", txt)),
        "inline": bool(re.search(r"set_directive_inline", txt)),
        "array_partition": bool(re.search(r"set_directive_array_partition", txt)),
        "unroll": bool(re.search(r"set_directive_unroll", txt)),
    }


def function_exists_in_sources(kernel_dir: str, func: str) -> bool:
    pat = re.compile(rf"\b{re.escape(func)}\s*\(", re.M)
    root = Path(kernel_dir)
    for ext in (".c", ".cc", ".cpp", ".cxx", ".h", ".hpp"):
        for p in root.rglob(f"*{ext}"):
            try:
                t = p.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            if pat.search(t):
                return True
    return False


def extract_array_candidates(kernel_dir: str, top_func: str, max_arrays: int = 6) -> List[str]:
    root = Path(kernel_dir)
    srcs = []
    for ext in (".h", ".hpp", ".c", ".cc", ".cpp", ".cxx"):
        srcs += list(root.rglob(f"*{ext}"))
    srcs = sorted(srcs)[:40]

    sig_pat = re.compile(rf"\b{re.escape(top_func)}\s*\((.*?)\)", re.S)
    arr_in_param = re.compile(r"\b([A-Za-z_]\w*)\s*\[[^\]]+\]")
    decl_pat = re.compile(
        r"^\s*(?:static\s+)?(?:const\s+)?[A-Za-z_]\w*(?:\s*<[^>]+>\s*)?\s+([A-Za-z_]\w*)\s*\[[^\]]+\]\s*;",
        re.M,
    )

    found: List[str] = []
    for p in srcs:
        try:
            t = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        m = sig_pat.search(t)
        if m:
            params = m.group(1)
            for am in arr_in_param.finditer(params):
                found.append(am.group(1))
        for dm in decl_pat.finditer(t):
            found.append(dm.group(1))

    uniq, seen = [], set()
    for a in found:
        if a not in seen:
            uniq.append(a)
            seen.add(a)
    return uniq[:max_arrays]


def extract_loop_labels_in_top(kernel_dir: str, top_func: str, max_loops: int = 8) -> List[str]:
    root = Path(kernel_dir)
    srcs = []
    for ext in (".c", ".cc", ".cpp", ".cxx", ".h", ".hpp"):
        srcs += list(root.rglob(f"*{ext}"))
    srcs = sorted(srcs)[:40]

    def extract_body(text: str) -> str:
        m = re.search(rf"\b{re.escape(top_func)}\s*\([^)]*\)\s*\{{", text)
        if not m:
            return ""
        i = m.end() - 1
        depth = 0
        start = i
        for j in range(i, len(text)):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    return text[start : j + 1]
        return ""

    label_pat = re.compile(r"\b([A-Za-z_]\w*)\s*:\s*(?:for|while)\b", re.M)
    labels: List[str] = []
    for p in srcs:
        try:
            t = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        body = extract_body(t)
        if not body:
            continue
        for m in label_pat.finditer(body):
            labels.append(m.group(1))

    uniq, seen = [], set()
    for x in labels:
        if x not in seen:
            uniq.append(x)
            seen.add(x)
    return uniq[:max_loops]


def retrieve_context_variant(
    llm_client: Any,
    embed_client: Any,
    embed_model: str,
    chunks: List[dict],
    E: Optional[np.ndarray],
    tfidf_bundle,
    query: str,
    query_mode: str,
    retrieval_mode: str,
    topk: int,
    alpha: float,
    max_context_chars: int,
    llm_model: str,
    kg_dir: str = "",
    kg_topk: int = 0,
    kernel_id: str = "",
    retrieval_corpus_split: str = "leave_one_kernel_out",
    excluded_kernel_ids: Optional[Set[str]] = None,
    rag_card_mode: str = "mechanism",
    rag_evidence_policy: str = "default",
    target_retrieval_profile: Optional[Dict[str, Any]] = None,
    parent_documents: Optional[Dict[str, Dict[str, Any]]] = None,
    parent_hydration_view: str = "full_v1",
) -> Tuple[str, List[int], Dict[str, Any]]:
    rag_evidence_policy = str(rag_evidence_policy or "default").strip()
    direct_chunk_context = False
    direct_topk_context = True
    dominant_complementary_context = False
    compact_multi_parent_context = False
    retrieved_chunk_context = compact_multi_parent_context
    meta: Dict[str, Any] = {
        "query_mode": query_mode,
        "retrieval_mode": retrieval_mode,
        "rag_card_mode": rag_card_mode,
        "rag_evidence_policy": rag_evidence_policy,
        "target_retrieval_profile": target_retrieval_profile or {},
    }
    if rag_evidence_policy == "none":
        meta["corpus_split"] = {
            "name": retrieval_corpus_split,
            "version": "rag_evidence_policy_none_v1",
            "target_kernel_id": kernel_id,
            "excluded_kernel_ids": sorted(excluded_kernel_ids or []),
            "excluded_same_kernel_count": 0,
            "excluded_chunk_ids": [],
            "candidate_pool_after_split": 0,
            "post_rank_same_kernel_rejections": 0,
        }
        meta["retrieval_alpha"] = alpha
        meta["similarity"] = "not_used_for_no_rag"
        meta["context_records"] = []
        meta["qor_card_audit"] = {
            "retrieved_count": 0,
            "comparable_count": 0,
            "packed_count": 0,
            "packed_mechanism_count": 0,
        }
        meta["rank_debug"] = []
        meta["retrieval_confidence"] = retrieval_confidence_from_meta(meta, expected_topk=topk)
        return "", [], meta
    retrieval_mode_norm = retrieval_mode
    meta["retrieval_mode_normalized"] = retrieval_mode_norm
    chunk_roles = {str(chunk.get("retrieval_role") or "primary_retrieval") for chunk in chunks}
    hierarchical_point_view = chunk_roles == {"parent_anchor", "local_detail"}
    needs_dense = retrieval_mode_norm != "sparse"
    needs_sparse = retrieval_mode_norm != "dense"
    if needs_dense and E is None:
        raise ValueError(
            f"retrieval mode {retrieval_mode_norm} requires a dense artifact, but the frozen index is sparse-only"
        )
    if needs_sparse and tfidf_bundle is None:
        raise ValueError(
            f"retrieval mode {retrieval_mode_norm} requires a sparse artifact, but the frozen index is dense-only"
        )
    # Parent retrieval must aggregate a wider child pool.  Truncating to top-k
    # chunks first lets sibling chunks collapse into one parent and defeats
    # parent diversity before hydration.
    parent_candidate_limit = (
        topk
    )

    q_list = [query]

    # Sparse-only retrieval must not call the embedding service.  This keeps
    # its representation and its runtime dependency surface isolated in S2.
    q_embs = (
        [normalize_vector(np.asarray(embed_client.embed(embed_model, [qt], timeout=None)[0], dtype=np.float32)) for qt in q_list]
        if needs_dense
        else [None] * len(q_list)
    )
    split_filters_kernels = retrieval_corpus_split in {
        "leave_one_kernel_out",
        "pre_registered_eval_exclusion",
        "all_minus_variants",
    }
    pool_k = max(
        topk * (8 if split_filters_kernels else 4),
        parent_candidate_limit,
    )
    role_aware_qor_pool = bool(
        target_retrieval_profile
        and False
    )
    rank_k = (
        len(chunks)
        if split_filters_kernels or role_aware_qor_pool or hierarchical_point_view
        else pool_k
    )
    _, excluded_corpus_indices = filter_corpus_indices(
        chunks,
        list(range(len(chunks))),
        target_kernel_id=kernel_id,
        corpus_split=retrieval_corpus_split,
        excluded_kernel_ids=excluded_kernel_ids,
    )
    fused_ranks: List[List[int]] = []
    role_rank_lists: List[List[int]] = []
    rank_debug: Dict[int, Dict[str, Any]] = {}
    for qt, qv in zip(q_list, q_embs):
        idx_vec: List[int] = []
        idx_sparse: List[int] = []
        idx_hyb: List[int] = []
        dense_scores = None
        sparse_scores = None
        score_arrays = None
        if needs_dense:
            idx_vec, dense_scores = topk_dot_scores(E, qv, rank_k)
            idx_vec, _ = filter_corpus_indices(
                chunks, idx_vec, target_kernel_id=kernel_id, corpus_split=retrieval_corpus_split,
                excluded_kernel_ids=excluded_kernel_ids,
            )
        if needs_sparse:
            idx_sparse, sparse_scores = topk_sparse_scores(tfidf_bundle, qt, rank_k)
            idx_sparse, _ = filter_corpus_indices(
                chunks, idx_sparse, target_kernel_id=kernel_id, corpus_split=retrieval_corpus_split,
                excluded_kernel_ids=excluded_kernel_ids,
            )
        if needs_dense and needs_sparse:
            idx_hyb, score_arrays = topk_hybrid_scores(E, qv, tfidf_bundle, qt, rank_k, alpha)
            idx_hyb, _ = filter_corpus_indices(
                chunks, idx_hyb, target_kernel_id=kernel_id, corpus_split=retrieval_corpus_split,
                excluded_kernel_ids=excluded_kernel_ids,
            )
        if retrieval_mode_norm == "sparse":
            role_rank_lists.append(list(idx_sparse))
        elif retrieval_mode_norm == "dense":
            role_rank_lists.append(list(idx_vec))
        else:
            role_rank_lists.append(list(idx_hyb))
        idx_vec = idx_vec[:pool_k]
        idx_sparse = idx_sparse[:pool_k]
        idx_hyb = idx_hyb[:pool_k]

        if retrieval_mode_norm == "sparse":
            scored = [(i, float(sparse_scores[i])) for i in idx_sparse]
            score_key = "sparse_rank_score"
        elif retrieval_mode_norm == "dense":
            scored = [(i, float(dense_scores[i])) for i in idx_vec]
            score_key = "dense_rank_score"
        else:
            scored = rrf_fuse_scores([idx_vec, idx_sparse], k=pool_k)
            score_key = "rrf_score"

        fused_ranks.append([i for i, _ in scored])
        for i, rank_score in scored:
            d = rank_debug.setdefault(i, {})
            if dense_scores is not None:
                d["dense_score"] = max(float(d.get("dense_score", -1e9)), float(dense_scores[i]))
            if sparse_scores is not None:
                d["sparse_score"] = max(float(d.get("sparse_score", -1e9)), float(sparse_scores[i]))
            if score_arrays is not None:
                d["hybrid_score"] = max(float(d.get("hybrid_score", -1e9)), float(score_arrays["hybrid"][i]))
            if score_key == "rrf_score":
                d["rrf_score"] = float(d.get("rrf_score", 0.0)) + float(rank_score)
            else:
                d[score_key] = max(float(d.get(score_key, -1e9)), float(rank_score))

    if len(fused_ranks) == 1:
        cand = fused_ranks[0]
        qv0 = q_embs[0]
    else:
        fused_scored = rrf_fuse_scores(fused_ranks, k=topk * 6)
        cand = [i for i, _ in fused_scored]
        for i, rrf_score in fused_scored:
            rank_debug.setdefault(i, {})["fused_rrf_score"] = float(rrf_score)
        qv0 = q_embs[0]

    cand, excluded_same_kernel = filter_corpus_indices(
        chunks,
        cand,
        target_kernel_id=kernel_id,
        corpus_split=retrieval_corpus_split,
        excluded_kernel_ids=excluded_kernel_ids,
    )
    ranked_local_indices: List[int] = []
    meta["corpus_split"] = {
        "name": retrieval_corpus_split,
        "version": "pre_registered_kernel_id_exact_v2",
        "target_kernel_id": kernel_id,
        "excluded_kernel_ids": sorted(excluded_kernel_ids or []),
        "excluded_same_kernel_count": len(excluded_corpus_indices),
        "excluded_chunk_ids": [chunks[i].get("chunk_id") for i in excluded_corpus_indices[:50]],
        "candidate_pool_after_split": len(cand),
        "post_rank_same_kernel_rejections": len(excluded_same_kernel),
    }

    cand = cand[:parent_candidate_limit]

    qor_reference = None

    ctx, context_records = pack_direct_topk_chunk_evidence(
        chunks,
        cand,
        max_chars=max_context_chars,
        max_chunks=topk,
        target_kernel_id=kernel_id,
    )
    meta["parent_retrieval"] = {
        "pipeline": "direct_chunk_rank_then_topk_render",
        "candidate_chunk_count": len(cand),
        "selected_chunk_count": len(context_records),
        "parent_identity_role": "provenance_and_metrics_only",
        "parent_deduplication": False,
        "parent_aggregation": False,
        "parent_hydration": False,
        "local_chunk_supplementation": False,
        "context_composition": parent_hydration_view,
    }
    meta["retrieval_alpha"] = alpha
    meta["similarity"] = "cosine_via_normalized_dot"
    meta["context_records"] = context_records
    meta["qor_card_audit"] = (
        dict(context_records[0].get("context_budget") or {})
        if context_records and context_records[0].get("context_budget")
        else {
            "retrieved_count": len(cand),
            "comparable_count": len(context_records),
            "packed_count": len(context_records),
            "packed_mechanism_count": 0,
        }
    )
    meta["rank_debug"] = [
        {
            "rank": n + 1,
            "chunk_id": chunks[i].get("chunk_id"),
            "doc_id": chunks[i].get("doc_id"),
            "quality_score": quality_score(chunks[i]),
            **rank_debug.get(i, {}),
        }
        for n, i in enumerate(cand[:50])
    ]
    meta["retrieval_confidence"] = retrieval_confidence_from_meta(meta, expected_topk=topk)
    return ctx, cand, meta


def _load_done_keys(outp: Path) -> Set[Tuple[Any, ...]]:
    done: Set[Tuple[Any, ...]] = set()
    if not outp.exists():
        return done
    with outp.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("status") == "baseline_failed":
                continue
            k = (
                r.get("kernel_id"),
                r.get("speedup_baseline_variant") or r.get("baseline_variant") or "provided_template",
                r.get("kb_label"),
                r.get("query_mode"),
                r.get("retrieval_mode"),
                r.get("rag_card_mode", "mechanism"),
                r.get("rag_evidence_policy", "default"),
                r.get("retrieval_corpus_split"),
                r.get("gen_mode"),
                r.get("generation_strategy", "rag"),
                r.get("validate_mode", "loose"),
                r.get("llm_output_policy", "strict"),
                r.get("strategy_version", "v1"),
                r.get("sampling_seed_namespace") or r.get("strategy_version", "v1"),
                r.get("prompt_retrieval_label") or "",
                r.get("apply_mode", "directives"),
                r.get("llm_num_predict", 0),
                r.get("slot_ablation_mode", "off"),
                r.get("prompt_ablation_mode", "off"),
                r.get("action_surface_mode", ""),
                r.get("max_total_pragmas", 0),
                r.get("unroll_max_factor", 0),
                r.get("partition_max_factor", 0),
                r.get("graph_retrieval_mode", "off"),
                r.get("graph_binding_kg_dir") or "",
                r.get("graph_binding_corpus") or "",
                r.get("graph_binding_top_parents", 3),
                r.get("graph_retrieval_kg_dir") or "",
                r.get("graph_parent_topk", 3),
            )
            if all(k[:12]):
                done.add(k)
    return done


def score_candidate(m: Optional[CsynthMetrics]) -> Tuple:
    if m is None:
        return (10**18, 10**18, 10**18, 10**18)
    lat = m.latency_max if m.latency_max is not None else 10**12
    ii = m.ii_max if m.ii_max is not None else 10**12
    clk = m.clock_est_ns if m.clock_est_ns is not None else 10**12
    w = {"dsp": 100.0, "bram_18k": 500.0, "uram": 800.0, "lut": 1.0, "ff": 0.2}

    def g(name):
        v = getattr(m, name)
        return float(v) if v is not None else 0.0

    area = w["dsp"] * g("dsp") + w["bram_18k"] * g("bram_18k") + w["uram"] * g("uram") + w["lut"] * g("lut") + w["ff"] * g("ff")
    return (lat, ii, clk, area)


def _retain_no_regression_candidate(
    proposal: Dict[str, Any],
    *,
    baseline: CsynthMetrics,
    baseline_run_dir: str,
    baseline_log: str,
    baseline_rpt: str,
    baseline_run_meta: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Retain a proposal only when the requested action applied and improved latency."""
    proposal_speedup = proposal.get("speedup")
    accepted = bool(
        proposal.get("apply_ok") is True
        and proposal.get("hls_ok")
        and proposal.get("m_new") is not None
        and isinstance(proposal_speedup, (int, float))
        and float(proposal_speedup) > 1.0
    )
    decision = {
        "proposal_best_speedup": proposal_speedup,
        "proposal_best_goal": proposal.get("candidate_goal"),
        "proposal_best_run_dir": proposal.get("run_dir") or "",
        "proposal_apply_ok": proposal.get("apply_ok"),
        "retained_system_speedup": float(proposal_speedup) if accepted else 1.0,
        "selected_baseline": not accepted,
        "acceptance_margin": 0.0,
        "acceptance_rule": "strict action application plus measured latency improvement; margin remains zero until calibrated",
    }
    if accepted:
        return proposal, decision

    retained = dict(proposal)
    retained.update({
        "rationale": (
            "Baseline retained: no synthesized proposal strictly improved measured latency. "
            f"Best proposal speedup={proposal_speedup!r}."
        ),
        "m_new": baseline,
        "run_dir": baseline_run_dir,
        "log_path": baseline_log,
        "rpt_path": baseline_rpt,
        "apply_ok": True,
        "apply_msg": "baseline/no-op selected by deterministic no-regression policy",
        "hls_ok": True,
        "speedup": 1.0,
        "run_meta": dict(baseline_run_meta or {}),
        "fills": {},
        "target_rel": None,
        "candidate_goal": "C0_baseline",
        "candidate_family": "baseline_noop",
        "source_transform_manifest": None,
    })
    return retained, decision


def _surface_best_summary(
    outcomes: List[Dict[str, Any]],
    *,
    surface: Optional[str],
    include_surfaces: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    considered: List[Dict[str, Any]] = []
    for outcome in outcomes or []:
        if str(outcome.get("generator") or "") == "deterministic_baseline":
            continue
        outcome_surface = str(outcome.get("selection_surface") or "").strip()
        if surface is not None and outcome_surface != surface:
            continue
        if include_surfaces is not None and outcome_surface not in include_surfaces:
            continue
        considered.append(outcome)

    valid = [
        outcome for outcome in considered
        if outcome.get("hls_ok") and isinstance(outcome.get("speedup"), (int, float))
    ]
    positive = [outcome for outcome in valid if float(outcome.get("speedup") or 0.0) > 1.0]
    best = min(
        valid,
        key=lambda outcome: (
            -float(outcome.get("speedup") or 0.0),
            int(outcome.get("fill_line_count") or outcome.get("fill_count") or 0),
            str(outcome.get("candidate_goal") or ""),
        ),
        default=None,
    )
    retained_speedup = max(1.0, float(best.get("speedup"))) if best is not None else 1.0
    return {
        "surface": surface or "all",
        "candidate_count": len(considered),
        "hls_ok_count": len(valid),
        "positive_count": len(positive),
        "raw_best_speedup": float(best.get("speedup")) if best is not None else None,
        "retained_speedup": retained_speedup,
        "selected_baseline": retained_speedup <= 1.0,
        "best_candidate_goal": best.get("candidate_goal") if best is not None else "C0_baseline",
        "best_candidate_family": best.get("candidate_family") if best is not None else "baseline_noop",
        "best_generator": best.get("generator") if best is not None else "deterministic_baseline",
        "best_fill_count": int(best.get("fill_count") or 0) if best is not None else 0,
    }


def parse_dataset_sources(dataset_tcl: str) -> List[str]:
    """
    Extract add_files (non -tb) file paths from dataset_hls.tcl (best-effort).
    Returns paths as written in tcl (may be relative).
    """
    p = Path(dataset_tcl)
    if not p.exists():
        return []
    txt = p.read_text(encoding="utf-8", errors="ignore")
    out: List[str] = []
    # Capture all source-like paths from add_files lines. Handles braces/quotes and multiple files per line.
    file_re = re.compile(r"([A-Za-z0-9_./\\-]+\.(?:c|cc|cpp|cxx|h|hpp))", re.I)
    for ln in txt.splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        if not s.startswith("add_files"):
            continue
        if " -tb " in (" " + s + " ") or s.startswith("add_files -tb"):
            continue
        for m in file_re.finditer(s):
            out.append(m.group(1).replace("\\", "/"))
    # keep only source-like
    exts = {".c", ".cc", ".cpp", ".cxx", ".h", ".hpp"}
    out2 = [x for x in out if Path(x).suffix.lower() in exts]
    return out2


def detect_primary_source_file(kernel_dir: str, dataset_tcl: str, top_func: str) -> str:
    """
    Deterministic selection of the file we will override:
      1) if any add_files includes 'top.cpp' -> choose it
      2) else choose file that contains 'top_func('
      3) else choose first add_files C/C++ source file
      4) else fallback to kernel_dir/top.cpp if exists
    Returns a relative path (from kernel_dir) when possible, else basename.
    """
    root = Path(kernel_dir)
    listed = parse_dataset_sources(dataset_tcl)

    # normalize listed paths to actual files under kernel_dir when possible
    resolved: List[Tuple[str, Path]] = []
    for s in listed:
        # try as relative to kernel_dir
        p = (root / s).resolve() if not Path(s).is_absolute() else Path(s)
        if p.exists():
            try:
                rel = str(p.relative_to(root)).replace("\\", "/")
            except Exception:
                rel = p.name
            resolved.append((rel, p))

    # 1) top.cpp preference
    for rel, p in resolved:
        if Path(rel).name == "top.cpp":
            return rel
    if (root / "top.cpp").exists():
        return "top.cpp"

    # 2) contains top_func
    pat = re.compile(rf"\b{re.escape(top_func)}\s*\(", re.M)
    for rel, p in resolved:
        if p.suffix.lower() not in (".c", ".cc", ".cpp", ".cxx"):
            continue
        try:
            t = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if pat.search(t):
            return rel

    # 3) first listed source
    for rel, p in resolved:
        if p.suffix.lower() in (".c", ".cc", ".cpp", ".cxx"):
            return rel

    # 4) fallback: first C/C++ source in tree
    for ext in ("*.cpp", "*.cxx", "*.cc", "*.c"):
        for p in sorted(root.rglob(ext))[:1]:
            try:
                rel = str(p.relative_to(root)).replace("\\", "/")
            except Exception:
                rel = p.name
            return rel

    # last resort
    if (root / "top.cpp").exists():
        return "top.cpp"
    if resolved:
        return resolved[0][0]
    return "top.cpp"


def _slot_marker_lines(template_text: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for i, ln in enumerate(template_text.splitlines(), start=1):
        m = re.search(r"RAG_SLOT:([A-Za-z_]\w*)", ln)
        if m:
            out[m.group(1)] = i
    return out


def _merge_ranges(ranges: List[Tuple[int, int]], *, gap: int = 8) -> List[Tuple[int, int]]:
    if not ranges:
        return []
    ranges = sorted((max(1, a), max(1, b)) for a, b in ranges)
    merged: List[Tuple[int, int]] = []
    cur_a, cur_b = ranges[0]
    for a, b in ranges[1:]:
        if a <= cur_b + gap:
            cur_b = max(cur_b, b)
        else:
            merged.append((cur_a, cur_b))
            cur_a, cur_b = a, b
    merged.append((cur_a, cur_b))
    return merged


def build_marked_source_snippets(
    templates_by_file: Dict[str, str],
    slots: List[Dict[str, Any]],
    *,
    context_before: int = 24,
    context_after: int = 40,
    max_chars_total: int = 18000,
    max_snippets: int = 16,
) -> List[Dict[str, str]]:
    """
    Build compact source snippets around inserted RAG_SLOT markers instead of sending full files.
    This keeps the prompt grounded in code while avoiding long irrelevant file tails.
    """
    slots_sorted = sorted(slots, key=lambda s: (-int(s.get("freq", 1)), str(s.get("file_rel", "")), str(s.get("slot_id", ""))))
    slots_by_file: Dict[str, List[Dict[str, Any]]] = {}
    for s in slots_sorted:
        fr = str(s.get("file_rel", "")).strip()
        if fr and fr in templates_by_file:
            slots_by_file.setdefault(fr, []).append(s)

    views: List[Dict[str, str]] = []
    remaining = max_chars_total

    for file_rel, file_slots in slots_by_file.items():
        text = templates_by_file[file_rel]
        lines = text.splitlines()
        marker_lines = _slot_marker_lines(text)
        ranges: List[Tuple[int, int]] = []
        for s in file_slots:
            sid = str(s.get("slot_id", "")).strip()
            ln = marker_lines.get(sid)
            if not ln:
                continue
            a = max(1, ln - context_before)
            b = min(len(lines), ln + context_after)
            ranges.append((a, b))
        for a, b in _merge_ranges(ranges):
            if remaining <= 0 or len(views) >= max_snippets:
                return views
            snippet_lines = lines[a - 1:b]
            slot_ids = []
            for sid, ln in marker_lines.items():
                if a <= ln <= b:
                    slot_ids.append(sid)
            header = [f"// SNIPPET_LINES:{a}-{b}"]
            if slot_ids:
                header.append(f"// SLOT_IDS:{', '.join(slot_ids)}")
            snippet_text = "\n".join(header + snippet_lines)
            if len(snippet_text) > remaining:
                snippet_text = snippet_text[:remaining]
            views.append({"file_rel": file_rel, "text": snippet_text})
            remaining -= len(snippet_text)
            if remaining <= 0 or len(views) >= max_snippets:
                return views

    # Fallback for tiny kernels: send a short prefix from the first file if no marker-based snippet was built.
    if not views:
        for file_rel, text in sorted(templates_by_file.items()):
            if remaining <= 0:
                break
            snippet_text = text[:remaining]
            views.append({"file_rel": file_rel, "text": snippet_text})
            break
    return views


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--kb_index", required=True)
    ap.add_argument("--kb_label", required=True)
    ap.add_argument("--out", required=True)

    ap.add_argument("--llm_provider", choices=["ollama", "openai"], default="ollama")
    ap.add_argument("--embed_provider", choices=["ollama", "openai"], default="ollama")
    ap.add_argument("--ollama_host", default="http://localhost:11434")
    ap.add_argument("--ollama_llm", default="")
    ap.add_argument("--ollama_embed", default="")
    ap.add_argument("--openai_base_url", default="https://api.openai.com/v1")
    ap.add_argument("--openai_llm", default="gpt-4.1")
    ap.add_argument("--openai_embed", default="text-embedding-3-large")

    ap.add_argument("--vitis_root", required=True)
    ap.add_argument("--work_root", default="runs/hls_runs")

    ap.add_argument("--topk", type=int, default=12)
    ap.add_argument("--alpha", type=float, default=0.7)
    ap.add_argument("--max_context_chars", type=int, default=12000)
    ap.add_argument("--max_directives", type=int, default=2)
    ap.add_argument("--timeout_s", type=int, default=1200, help="Per-design Vitis HLS timeout in seconds; use 0 to disable")
    ap.add_argument("--verification_mode", choices=["synth_only", "csim_only", "csim_synth", "csim_synth_cosim"], default="synth_only", help="HLS verification depth used after generation")
    ap.add_argument("--differential_manifest", default="", help="Optional baseline-golden manifest used after CSim")
    ap.add_argument(
        "--retrieval_modes",
        default="sparse,dense,hybrid_rrf",
        help="sparse, dense, hybrid_rrf, or graph_parent_retrieval (with --graph_retrieval_mode).",
    )
    ap.add_argument(
        "--graph_retrieval_mode",
        choices=["off", "graph_parent_binding", "graph_parent_retrieval"],
        default="off",
        help=(
            "Distinct graph arm. graph_parent_retrieval is a pure parallel KG representation "
            "that graph-ranks historical parents before standard hydration; graph_parent_binding "
            "is the older target-slot-binding arm."
        ),
    )
    ap.add_argument(
        "--graph_retrieval_kg_dir",
        default="",
        help="Frozen evidence KG for --graph_retrieval_mode graph_parent_retrieval.",
    )
    ap.add_argument(
        "--graph_parent_topk",
        type=int,
        default=3,
        help="Maximum graph-ranked canonical parents sent to the unchanged S4 hydration view.",
    )
    ap.add_argument("--graph_candidate_cards", type=int, default=12, help="Best graph cards whose parents are candidates for structural_utility.")
    ap.add_argument(
        "--kg_surface_dir",
        default="",
        help="Evidence graph whose program layer annotates the target's loop slots (static work share, "
             "resolved trip counts) before the action surface is built.  Target-side only.",
    )
    ap.add_argument(
        "--kg_surface_parts",
        default="remap,tripcount,heavy",
        help="Parts of the --kg_surface_dir action-surface change to apply (ablations): "
             "remap (report loop lines -> source lines), tripcount (L1 trip counts), heavy (heavy-loop slots).",
    )
    ap.add_argument(
        "--kg_nest_retrieval",
        choices=["off", "similarity", "coverage"],
        default="off",
        help="With --kg_surface_dir: second retrieval channel over the graph's loop-nest units (kg_nest.py), "
             "queried by the target's heavy nests. similarity = top-k most similar units per nest; "
             "coverage = greedy decision coverage of the nest's loops and arrays.",
    )
    ap.add_argument("--kg_nest_per_nest", type=int, default=3, help="Units retrieved per target nest.")
    ap.add_argument("--kg_array_per_array", type=int, default=2, help="Units retrieved per target array.")
    ap.add_argument("--kg_transition_limit", type=int, default=6, help="Transitions retrieved per task.")
    ap.add_argument("--kg_gretriever_topk", type=int, default=12, help="G-Retriever: nodes receiving prizes.")
    ap.add_argument("--kg_gretriever_max_nodes", type=int, default=40, help="G-Retriever: subgraph node cap.")
    ap.add_argument(
        "--kg_relax_heavy_loops",
        action="store_true",
        help="With --kg_surface_dir: widen the unroll range of loops carrying >=25%% of the static loop work "
             "(factor x nested iterations <= 256, at most 16).",
    )
    ap.add_argument(
        "--graph_binding_top_parents",
        type=int,
        default=3,
        help="Maximum distinct graph-bound parent documents to hydrate.",
    )
    ap.add_argument(
        "--retrieval_corpus_split",
        choices=["pre_registered_eval_exclusion", "leave_one_kernel_out", "all"],
        default="leave_one_kernel_out",
        help="Frozen retrieval corpus policy; leave-one-kernel-out prevents same-task DSE leakage.",
    )
    ap.add_argument(
        "--rag_evidence_policy",
        choices=["default", "none", "cross_task", "same_task"],
        default="default",
        help="Evidence source policy; use none/cross_task/same_task for frozen clean-dataset RAG comparisons.",
    )
    ap.add_argument(
        "--retrieval_exclude_kernels_file",
        default="",
        help="JSONL task file whose kernel IDs are excluded from text and KG retrieval.",
    )
    ap.add_argument(
        "--prompt_freeze_id",
        default="",
        help="Frozen prompt identifier recorded by guarded OpenAI runs.",
    )
    ap.add_argument(
        "--api_call_ledger",
        default="",
        help="Append-only OpenAI call ledger used to block duplicate frozen task/goal calls.",
    )
    ap.add_argument("--bestof_temp", type=float, default=0.2)
    ap.add_argument("--max_tasks", type=int, default=0)

    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--baseline_always_run", action="store_true")
    ap.add_argument(
        "--baseline_mode",
        choices=["task", "minimal_pragmas", "provided_template"],
        default="task",
        help=(
            "Speedup baseline policy. task uses each task's baseline_variant; "
            "minimal_pragmas requires stripped minimal-pragma task files; "
            "provided_template uses the benchmark-provided scripts/reports."
        ),
    )
    ap.add_argument("--strategy_version", default="v4")
    ap.add_argument(
        "--sampling_seed_namespace",
        default="",
        help="Stable namespace shared by controlled ablation arms; defaults to strategy_version.",
    )
    ap.add_argument(
        "--prompt_retrieval_label",
        default="",
        help=(
            "Optional shared retrieval label shown to the generator while the actual "
            "retrieval_mode remains available for controlled backend ablations."
        ),
    )

    ap.add_argument("--validate_mode", choices=["none", "strict", "loose", "uncertainty_gated"], default="loose", help="post-generation HLS validation policy, not a core RAG stage")
    ap.add_argument("--unroll_max_factor", type=int, default=16, help="0 means no cap")
    ap.add_argument("--partition_max_factor", type=int, default=16, help="0 means no cap")
    ap.add_argument("--dp_max_files", type=int, default=24)
    ap.add_argument("--dp_max_slots", type=int, default=32)
    ap.add_argument("--max_total_pragmas", type=int, default=0, help="0 means no hard cap")
    ap.add_argument(
        "--llm_num_predict",
        type=int,
        default=0,
        help="Optional completion-token cap for deliberate provider/runtime ablations; 0 leaves provider defaults unchanged.",
    )

    args = ap.parse_args()
    if args.graph_retrieval_mode == "graph_parent_retrieval":
        if not args.graph_retrieval_kg_dir or not Path(args.graph_retrieval_kg_dir).is_dir():
            raise SystemExit("graph_parent_retrieval requires an existing --graph_retrieval_kg_dir.")
        if args.retrieval_corpus_split != "all":
            raise SystemExit(
                "graph_parent_retrieval requires --same_task_dse_mode off and --retrieval_corpus_split all."
            )
        if int(args.graph_parent_topk) <= 0:
            raise SystemExit("--graph_parent_topk must be positive.")
        requested_modes = [item.strip() for item in args.retrieval_modes.split(",") if item.strip()]
        if requested_modes != ["graph_parent_retrieval"]:
            raise SystemExit(
                "graph_parent_retrieval is an independent arm; use --retrieval_modes graph_parent_retrieval."
            )
    frozen_contract_info: Dict[str, str] = {}
    retrieval_excluded_kernel_ids = load_kernel_id_set(args.retrieval_exclude_kernels_file)
    if args.retrieval_corpus_split == "pre_registered_eval_exclusion" and not retrieval_excluded_kernel_ids:
        raise SystemExit(
            "--retrieval_corpus_split pre_registered_eval_exclusion requires "
            "--retrieval_exclude_kernels_file with at least one kernel."
        )

    if args.llm_provider == "ollama":
        if not args.ollama_llm or not args.ollama_embed:
            raise SystemExit("--ollama_llm and --ollama_embed are required when --llm_provider=ollama")
        llm_model = args.ollama_llm
    else:
        llm_model = args.openai_llm
    if args.embed_provider == "ollama":
        if not args.ollama_embed:
            raise SystemExit("--ollama_embed is required when --embed_provider=ollama")
        embed_model = args.ollama_embed
    else:
        embed_model = args.openai_embed
    llm_client = make_llm_client(
        args.llm_provider,
        ollama_host=args.ollama_host,
        openai_base_url=args.openai_base_url,
    )
    embed_client = make_llm_client(
        args.embed_provider,
        ollama_host=args.ollama_host,
        openai_base_url=args.openai_base_url,
    )
    chunks, E, tfidf_bundle, idx_meta = load_index(args.kb_index)
    # The flat direct-chunk arms never touch parent documents.  Graph retrieval
    # does, in every view: provenance check, complete configurations, parent QoR.
    parent_documents = (
        {}
        if args.graph_retrieval_mode != "graph_parent_retrieval"
        else load_parent_documents(args.kb_index)
    )

    tasks = iter_tasks(args.tasks)
    if args.max_tasks:
        tasks = tasks[: args.max_tasks]
    for t in tasks:
        effective_baseline_variant(t, args.baseline_mode)

    query_modes = [s.strip() for s in "base".split(",") if s.strip()]
    retrieval_modes = [s.strip() for s in args.retrieval_modes.split(",") if s.strip()]
    graph_target_surface: Dict[str, List[Dict[str, Any]]] = (
        {}
    )
    graph_pinned_parents: Dict[str, List[str]] = (
        {}
    )
    graph_heldout_groups: Dict[str, List[str]] = (
        {}
    )

    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)

    done = _load_done_keys(outp) if args.resume else set()
    fo_mode = "a" if (args.resume and outp.exists()) else "w"

    with outp.open(fo_mode, encoding="utf-8") as fo:
        for t in tqdm(tasks, desc="Kernels"):
            kernel_id = t["kernel_id"]
            kernel_dir = t["kernel_dir"]
            dataset_tcl = t["dataset_tcl"]
            target_environment = dict(
                t.get("target_environment")
                or t.get("requested_target_environment")
                or t.get("actual_target_environment")
                or {}
            )
            baseline_variant = effective_baseline_variant(t, args.baseline_mode)
            baseline_source_kernel_dir = t.get("minimal_baseline_source_kernel_dir") or t.get("source_kernel_dir") or ""
            base_rpt = t.get("baseline_rpt") or ""
            if (frozen_contract_info.get("contract") or {}).get("paper_requirements"):
                validate_baseline_report(Path(base_rpt), t.get("top_func") or "", target_environment)

            # baseline
            base = None
            baseline_rpt_path = ""
            baseline_run_dir = ""
            baseline_log = ""
            baseline_run_meta: Dict[str, Any] = {}
            baseline_source = "baseline_rpt"

            use_existing_baseline = bool(
                base_rpt and Path(base_rpt).exists() and not args.baseline_always_run
            )
            if use_existing_baseline and target_environment:
                use_existing_baseline, _ = _environment_match(
                    extract_report_environment(Path(base_rpt)),
                    target_environment,
                )
            if use_existing_baseline:
                base = parse_csynth(base_rpt)
                baseline_rpt_path = base_rpt
                baseline_log = str(t.get("baseline_log") or "")
                if not Path(baseline_log).is_file():
                    baseline_log = find_sibling_vitis_log(baseline_rpt_path) or ""
                baseline_run_dir = str(t.get("baseline_run_dir") or "")
            else:
                baseline_source = "vitis_hls_run"
                baseline_run_key = f"BASELINE|{baseline_variant}|{args.strategy_version}|{'dp_template'}"
                ok_b, run_dir_b, m_b, log_b, rpt_b, meta_b = run_vitis_hls(
                    kernel_id=kernel_id,
                    kernel_dir=kernel_dir,
                    dataset_tcl=dataset_tcl,
                    directives=[{"type": "_tag", "target": baseline_run_key}],
                    code_overrides=None,
                    run_key=baseline_run_key,
                    work_root=args.work_root,
                    vitis_root=args.vitis_root,
                    reuse_cache=True,
                    timeout_s=None if args.timeout_s == 0 else args.timeout_s,
                    verification_mode=args.verification_mode,
                    target_environment=target_environment,
                )
                baseline_run_dir = run_dir_b
                baseline_log = log_b
                baseline_rpt_path = rpt_b or ""
                baseline_run_meta = dict(meta_b or {})
                if ok_b and m_b:
                    base = m_b
                elif ok_b and args.verification_mode == "csim_only":
                    base = _empty_metrics(t.get("top_func") or "top")

            if base is None:
                fo.write(json.dumps({
                    "kernel_id": kernel_id,
                    "kernel_dir": display_benchmark_path(kernel_dir),
                    "dataset_tcl": display_benchmark_path(dataset_tcl),
                    "suite": t.get("suite") or kernel_id.split("/", 1)[0],
                    "scale_tier": t.get("scale_tier"),
                    "scale_score": t.get("scale_score"),
                    "testbench_oracle_strength": t.get("testbench_oracle_strength"),
                    "baseline_mode": args.baseline_mode,
                    "baseline_variant": baseline_variant,
                    "baseline_source_kernel_dir": display_benchmark_path(baseline_source_kernel_dir) if baseline_source_kernel_dir else "",
                    "kb_label": args.kb_label,
                    "kb_index": args.kb_index,
                    "status": "baseline_failed",
                    "baseline_run_dir": baseline_run_dir,
                    "baseline_log": baseline_log,
                    "baseline_rpt": baseline_rpt_path,
                    "baseline_source": baseline_source,
                    "baseline_run_meta": baseline_run_meta,
                    "strategy_version": args.strategy_version,
                    "apply_mode": "dp_template",
                }, ensure_ascii=False) + "\n")
                fo.flush()
                continue

            top_func = t.get("top_func") or base.top or "top"
            if not function_exists_in_sources(kernel_dir, top_func):
                top_func = base.top or top_func
            target_source_fingerprint = normalized_source_fingerprint(Path(kernel_dir))
            target_hls_pragma_configuration = active_hls_pragma_configuration(
                Path(kernel_dir)
            )
            actual_target_environment = (
                extract_report_environment(Path(baseline_rpt_path))
                if baseline_rpt_path and Path(baseline_rpt_path).is_file()
                else {}
            )

            baseline_diagnostics = baseline_diagnostics_from_artifacts(
                baseline_rpt_path,
                baseline_log,
                base,
            )
            kg_surface_parts = {part.strip() for part in args.kg_surface_parts.split(",") if part.strip()}
            if args.kg_surface_dir and "remap" in kg_surface_parts:
                # Report loop names count lines of the pragma-stripped baseline;
                # the graph's program layer maps them back to source lines.
                baseline_diagnostics = remap_report_loop_names(
                    baseline_diagnostics,
                    report_loop_line_map(load_structure_index(args.kg_surface_dir), kernel_id),
                )
            baseline_diagnostics = bind_diagnostic_loop_owners(
                baseline_diagnostics,
                kernel_dir,
                dataset_tcl,
            )
            existing = detect_existing_directives(dataset_tcl)
            array_cands = extract_array_candidates(kernel_dir, top_func, max_arrays=6)
            loop_cands = extract_loop_labels_in_top(kernel_dir, top_func, max_loops=8)

            target_rel = ""
            src_path = Path(kernel_dir)
            task_dp_dbg = ""
            task_slots: List[Dict[str, Any]] = []
            task_templates_by_file: Dict[str, str] = {}
            task_template_views: List[Dict[str, str]] = []
            target_rel = detect_primary_source_file(kernel_dir, dataset_tcl, top_func)
            src_path = Path(kernel_dir) / target_rel
            if not src_path.exists():
                raise FileNotFoundError(
                    f"dp_template target file not found: {target_rel} (kernel_dir={kernel_dir})"
                )

            source_report_only_slots = True
            enable_diagnostic_material_slots = bool(
                True
            )
            diagnostic_material_loops = (
                [
                    item
                    for item in (
                        list((baseline_diagnostics.get("effective_baseline") or {}).get("loop_metrics") or [])
                        + list((baseline_diagnostics.get("effective_baseline") or {}).get("top_instance_hotspots") or [])
                        + [
                            bottleneck
                            for bottleneck in (baseline_diagnostics.get("bottlenecks") or [])
                            if isinstance(bottleneck, dict)
                            and bottleneck.get("type") == "reported_material_loop"
                        ]
                    )
                    if isinstance(item, dict)
                    and str((item.get("top_latency_criticality") or {}).get("status") or "").upper() == "MATERIAL"
                ]
            )
            separate_action_families, expose_extended_families = (
                action_surface_family_flags(
                    "cumulative_qor_r4_8_structured_evidence_binding",
                    False,
                )
            )
            task_templates_by_file, task_slots, task_dp_dbg = mine_multifile_templates_from_opt_tcl(
                dsepoint_root="",
                kernel_id=kernel_id,
                kernel_dir=kernel_dir,
                dataset_tcl=dataset_tcl,
                top_func=top_func,
                max_dp_dirs=args.dp_max_files,
                max_slots=args.dp_max_slots,
                unroll_max_factor=args.unroll_max_factor,
                partition_max_factor=args.partition_max_factor,
                diagnostic_memory_bottlenecks=[
                    item
                    for item in (baseline_diagnostics.get("causal_bottlenecks") or [])
                    if isinstance(item, dict) and item.get("type") == "memory_port"
                ],
                diagnostic_material_loops=diagnostic_material_loops,
                separate_action_families=separate_action_families,
                expose_extended_families=expose_extended_families,
                include_historical_dse=False,
            )
            if args.kg_surface_dir:
                kg_surface_stats = annotate_loop_slots(
                    load_structure_index(args.kg_surface_dir), kernel_id, task_slots,
                    relax_heavy_loops=args.kg_relax_heavy_loops,
                    fill_tripcounts="tripcount" in kg_surface_parts,
                    mark_heavy_loops="heavy" in kg_surface_parts,
                )
                dp_debug = json.loads(task_dp_dbg) if task_dp_dbg else {}
                dp_debug["kg_surface"] = {"graph": args.kg_surface_dir, **kg_surface_stats}
                task_dp_dbg = json.dumps(dp_debug, indent=2, ensure_ascii=False)

            if not task_slots:
                base_code = src_path.read_text(encoding="utf-8", errors="ignore")
                lines = base_code.splitlines()
                signature = re.compile(rf"\b{re.escape(top_func)}\s*\([^)]*\)\s*\{{")
                insert_at = next(
                    (index + 1 for index, line in enumerate(lines) if signature.search(line)),
                    0,
                )
                lines.insert(insert_at, "// RAG_SLOT:DP_0000")
                task_templates_by_file = {
                    target_rel: "\n".join(lines) + ("\n" if base_code.endswith("\n") else "")
                }
                task_slots = [{
                    "slot_id": "DP_0000",
                    "file_rel": target_rel,
                    "location": top_func,
                    "kind": "function",
                    "site": "function_entry",
                    "anchor": "(top of function)",
                    "candidates": ["#pragma HLS PIPELINE II=1", "#pragma HLS DATAFLOW"],
                    "candidate_targets": [top_func],
                    "freq": 1,
                }]

            task_template_views = build_marked_source_snippets(
                task_templates_by_file,
                task_slots,
                context_before=24,
                context_after=40,
                max_chars_total=max(6000, int(args.max_context_chars * 0.8)),
                max_snippets=max(8, min(args.dp_max_slots, 16)),
            )

            # Same-origin variants of the target (kg_variant.py), for --kg_variant_policy.
            variant_ids = (
                []
            )
            target_retrieval_profile = build_target_retrieval_profile(
                baseline_diagnostics,
                loop_candidate_count=len(loop_cands),
                array_candidate_count=len(array_cands),
                legal_slots=task_slots,
                target_kernel_id=kernel_id,
                target_environment=actual_target_environment,
                target_source_fingerprint=target_source_fingerprint,
                target_hls_pragma_fingerprint=str(
                    target_hls_pragma_configuration.get("fingerprint") or ""
                ),
                target_hls_pragma_count=int(
                    target_hls_pragma_configuration.get("active_pragma_count") or 0
                ),
            )

            query = build_runtime_retrieval_query(
                baseline_variant=baseline_variant,
                baseline=base,
                target_profile=target_retrieval_profile,
            )

            graph_bound_ctx = ""
            graph_bound_meta: Dict[str, Any] = {}
            graph_parent_ctx = ""
            graph_parent_meta: Dict[str, Any] = {}
            if args.graph_retrieval_mode == "graph_parent_retrieval":
                graph_parent_ctx, _, graph_parent_meta = retrieve_kg_parent_context(
                    args.graph_retrieval_kg_dir,
                    query=query,
                    kernel_id=kernel_id,
                    embed_client=embed_client,
                    embed_model=embed_model,
                    parent_documents=parent_documents,
                    max_chars=args.max_context_chars,
                    max_parents=args.graph_parent_topk,
                    parent_tiebreak="card_rank_profile",
                    use_structural_rank=True,
                    evidence_view=(
                        "direct_topk_chunks_v1"
                    ),
                    index_chunks=chunks,
                    complete_configurations=False,
                    graph_directive_alignment=False,
                    parent_selection="card_rank",
                    candidate_cards=args.graph_candidate_cards,
                    excluded_kernel_ids=graph_heldout_groups.get(kernel_id, ()),
                    target_slots=None,
                    pinned_parent_ids=None,
                    max_chunks=None,
                )

            sampling_seed_namespace = args.sampling_seed_namespace or args.strategy_version
            for qmode in query_modes:
                for rmode in retrieval_modes:
                    prompt_retrieval_mode = args.prompt_retrieval_label or rmode
                    key = (
                        kernel_id,
                        baseline_variant,
                        args.kb_label,
                        qmode,
                        rmode,
                        "dsepoint_document",
                        args.rag_evidence_policy,
                        args.retrieval_corpus_split,
                        "single",
                        "rag_schema_mid_goal_single",
                        args.validate_mode,
                        "strict",
                        args.strategy_version,
                        sampling_seed_namespace,
                        args.prompt_retrieval_label,
                        "dp_template",
                        args.llm_num_predict,
                        "current_target_cards",
                        "cumulative_qor_r4_8_structured_evidence_binding",
                        "cumulative_qor_r4_8_structured_evidence_binding",
                        args.max_total_pragmas,
                        args.unroll_max_factor,
                        args.partition_max_factor,
                        args.graph_retrieval_mode,
                        "",
                        "",
                        args.graph_binding_top_parents,
                        args.graph_retrieval_kg_dir,
                        args.graph_parent_topk,
                    )
                    if args.resume and key in done:
                        continue

                    t0 = time.time()
                    if args.graph_retrieval_mode == "graph_parent_retrieval":
                        ctx, idxs = graph_parent_ctx, []
                        rmeta = {
                            "query_mode": qmode,
                            "retrieval_mode": "graph_parent_retrieval",
                            "rag_card_mode": "dsepoint_document",
                            "rag_evidence_policy": args.rag_evidence_policy,
                            "target_retrieval_profile": target_retrieval_profile,
                            "corpus_split": {
                                "name": "all",
                                "version": "kg_parent_retrieval_all_valid_dsepoints_v1",
                                "target_kernel_id": kernel_id,
                                "candidate_pool_after_split": int(
                                    graph_parent_meta.get("candidate_card_count") or 0
                                ),
                            },
                            "parent_retrieval": dict(graph_parent_meta),
                            "context_records": list(graph_parent_meta.get("context_records") or []),
                            "graph_parent_retrieval": graph_parent_meta,
                        }
                    else:
                        ctx, idxs, rmeta = retrieve_context_variant(
                            llm_client=llm_client,
                            embed_client=embed_client,
                            embed_model=embed_model,
                            chunks=chunks,
                            E=E,
                            tfidf_bundle=tfidf_bundle,
                            query=query,
                            query_mode=qmode,
                            retrieval_mode=rmode,
                            topk=args.topk,
                            alpha=args.alpha,
                            max_context_chars=args.max_context_chars,
                            llm_model=llm_model,
                            kg_dir="",
                            kg_topk=0,
                            kernel_id=kernel_id,
                            retrieval_corpus_split=(
                                args.retrieval_corpus_split
                            ),
                            excluded_kernel_ids=(
                                retrieval_excluded_kernel_ids
                            ),
                            rag_card_mode="dsepoint_document",
                            rag_evidence_policy=args.rag_evidence_policy,
                            target_retrieval_profile=target_retrieval_profile,
                            parent_documents=parent_documents,
                            parent_hydration_view="direct_topk_chunks_v1",
                        )
                    if args.kg_nest_retrieval != "off":
                        nest_units = load_nest_units(args.kg_surface_dir)
                        nest_index = load_structure_index(args.kg_surface_dir)
                        edges = None
                        retrieved_nests = retrieve_nest_units(
                            nest_units, nest_index, kernel_id,
                            mode=args.kg_nest_retrieval,
                            per_nest=args.kg_nest_per_nest,
                            excluded_kernels=(),
                        )
                        ctx = attach_nest_evidence(ctx, render_nest_evidence(
                            retrieved_nests, nest_units, nest_index, kernel_id,
                            relation_of=(
                                None
                            ),
                        ))
                        rmeta["kg_nest_retrieval"] = {
                            "mode": args.kg_nest_retrieval,
                            "nests": [
                                {"target_root": item["target_root"], "units": [[round(sc, 4), uid] for sc, uid, _ in item["units"]]}
                                for item in retrieved_nests
                            ],
                        }
                    rmeta["same_task_dse_mode"] = "off"
                    rmeta["target_environment"] = actual_target_environment
                    rmeta["target_source_fingerprint"] = target_source_fingerprint
                    rmeta["target_hls_pragma_configuration"] = (
                        target_hls_pragma_configuration
                    )
                    task_runtime_expectation = dict(
                        (
                            frozen_contract_info.get(
                                "task_runtime_expectations"
                            )
                            or {}
                        ).get(kernel_id)
                        or {}
                    )
                    if task_runtime_expectation:
                        if args.graph_retrieval_mode != "off":
                            raise SystemExit(
                                "Frozen S1 task expectations require graph retrieval off."
                            )
                        _verify_task_runtime_expectation(
                            kernel_id=kernel_id,
                            expected=task_runtime_expectation,
                            query=query,
                            target_profile=target_retrieval_profile,
                            context=ctx,
                            chunks=chunks,
                            ranked_chunk_indices=idxs,
                            retrieval_meta=rmeta,
                        )
                    retrieval_u_pre = rmeta.get("retrieval_confidence") or retrieval_confidence_from_meta(rmeta, expected_topk=args.topk)
                    if args.validate_mode == "uncertainty_gated":
                        effective_validate_mode = "strict" if float(retrieval_u_pre.get("uncertainty", 1.0)) >= 0.45 else "loose"
                    elif args.validate_mode == "none":
                        effective_validate_mode = "none"
                    else:
                        effective_validate_mode = args.validate_mode

                    # candidate generation
                    cand_params: List[Tuple[int, float, int]] = []
                    seed0 = generation_sampling_seed(
                        kernel_id,
                        baseline_variant,
                        sampling_seed_namespace,
                        "dp_template",
                        "strict",
                        0,
                    )
                    single_temp = single_candidate_temperature(
                        "cumulative_qor_r4_8_structured_evidence_binding",
                        args.bestof_temp,
                    )
                    cand_params = [(0, single_temp, seed0)]

                    best = {
                        "rationale": "",
                        "m_new": None,
                        "run_dir": "",
                        "log_path": "",
                        "rpt_path": None,
                        "apply_ok": False,
                        "apply_msg": "",
                        "hls_ok": False,
                        "speedup": None,
                        "plan_raw": None,
                        "run_meta": {},
                        "plan_clean": None,
                        "fills": None,
                        "slots": None,
                        "target_rel": None,
                        "llm_raw": None,
                        "planner_prompt": None,
                        "llm_usage": None,
                        "llm_usage_last_call": None,
                        "llm_finish_reason": None,
                        "llm_call_record": None,
                        "plan_parsed_raw": None,
                        "candidate_goal": None,
                        "candidate_family": None,
                        "source_transform_manifest": None,
                    }
                    last = {"run_dir": "", "log_path": "", "rpt_path": None}
                    candidate_records: List[Dict[str, Any]] = []
                    candidate_outcomes: List[Dict[str, Any]] = []
                    latest_planner_prompt = ""
                    latest_llm_raw = ""
                    latest_slots: List[Dict[str, Any]] = []
                    seen_exact_candidates: Dict[str, int] = {}
                    seen_mechanisms: Dict[str, int] = {}
                    candidate_selection_audit: Dict[str, Any] = {
                        "policy": "delete_dominated_low_impact_reject_conflict_exact_duplicate_soft_mechanism_duplicate_v3",
                        "dominated_action_count": 0,
                        "low_impact_action_count": 0,
                        "within_candidate_exact_duplicate_count": 0,
                        "conflicting_action_count": 0,
                        "exact_candidate_duplicate_count": 0,
                        "mechanism_duplicate_count": 0,
                        "exact_candidate_duplicates": [],
                        "mechanism_duplicates": [],
                    }

                    for ci, temp, seed in cand_params:
                        candidate_goal = ""
                        candidate_goal = goal_for_strategy_candidate(
                            "rag_schema_mid_goal_single",
                            "single",
                            ci,
                            "cumulative_qor_r4_8_structured_evidence_binding",
                        )
                        candidate_tag = f"cand{ci}-{candidate_goal}" if candidate_goal else f"cand{ci}"
                        strat_id = f"{args.strategy_version}|baseline={baseline_variant}|{args.kb_label}|{qmode}|{rmode}|{'single'}|{'rag_schema_mid_goal_single'}|{candidate_tag}|{args.validate_mode}->{effective_validate_mode}|{'strict'}|{'dp_template'}"
                        llm_history_start = _llm_history_len(llm_client)

                        response_format = (
                            template_single_config_schema(
                                "cumulative_qor"
                            )
                        )
                        source_transform = None

                        dp_dbg = task_dp_dbg
                        slots = copy.deepcopy(task_slots)
                        templates_by_file = dict(task_templates_by_file)
                        planner_views = copy.deepcopy(task_template_views)
                        propose_fills_fn = propose_template_fills_goal_mid_throughput
                        fills_kwargs = {
                            "client": llm_client,
                            "llm_model": llm_model,
                            "kernel_id": kernel_id,
                            "top_func": top_func,
                            "baseline_summary": baseline_summary(base),
                            "baseline_diagnostics": baseline_diagnostics,
                            "evidence": ctx,
                            "kb_label": args.kb_label,
                            "query_mode": qmode,
                            "retrieval_mode": prompt_retrieval_mode,
                            "validate_mode": effective_validate_mode,
                            "slots": slots,
                            "template_views": planner_views,
                            "max_total_pragmas": args.max_total_pragmas,
                            "temperature": temp,
                            "seed": seed,
                            "response_format": response_format,
                            "llm_output_policy": "strict",
                            "llm_num_predict": args.llm_num_predict,
                            "slot_ablation_mode": "current_target_cards",
                            "prompt_ablation_mode": "cumulative_qor_r4_8_structured_evidence_binding",
                            "action_surface_mode": "cumulative_qor_r4_8_structured_evidence_binding",
                        }
                        api_reservation = None
                        if args.llm_provider == "openai" and args.api_call_ledger:
                            api_reservation = _reserve_api_call(
                                args.api_call_ledger,
                                freeze_id=args.prompt_freeze_id,
                                kernel_id=kernel_id,
                                candidate_goal=candidate_goal,
                                sample_index=ci,
                            )
                        fills, rationale, llm_raw, planner_prompt = propose_fills_fn(**fills_kwargs)
                        candidate_llm = _candidate_llm_record(
                            client=llm_client,
                            history_start=llm_history_start,
                            ci=ci,
                            candidate_goal=candidate_goal,
                            llm_model=llm_model,
                            apply_mode="dp_template",
                            planner_prompt=planner_prompt,
                            llm_raw=llm_raw,
                        )
                        if api_reservation is not None:
                            _complete_api_call(
                                args.api_call_ledger,
                                reservation=api_reservation,
                                call_record=candidate_llm,
                            )
                        candidate_records.append(candidate_llm)
                        latest_planner_prompt = planner_prompt
                        latest_llm_raw = llm_raw
                        latest_slots = slots

                        capability_mode = False
                        llm_only_challenge_mode = False
                        llm_only_multi_mode = True
                        llm_only_multi_v2_mode = False
                        llm_only_multi_bottleneck_v3_mode = False
                        llm_only_cumulative_qor_mode = True
                        llm_only_sparse_qor_mode = False
                        llm_only_single_config_qor_mode = True
                        llm_config_vector_mode = False
                        monotonic_config_vector_mode = False
                        verified_multi_mode = False
                        high_perf_multi_mode = True
                        pure_llm_only_mode = llm_only_multi_mode
                        llm_variant_schema_mode = True
                        prompt_allowed_ids = _prompt_allowed_slot_ids(planner_prompt)
                        portfolio_variants = _extract_single_config(
                            llm_raw,
                            allowed_slot_ids=(
                                set(prompt_allowed_ids)
                                if prompt_allowed_ids is not None
                                else None
                            ),
                        )
                        portfolio_prompt_context = _planner_context_from_prompt(planner_prompt) or {}
                        finalization_slots = _slots_with_prompt_contracts(
                            slots,
                            portfolio_prompt_context,
                        )
                        portfolio_action_graph = (
                            portfolio_prompt_context.get("bottleneck_action_graph") or []
                        )
                        monotonic_pair_audit = (
                            {}
                        )
                        portfolio_pragma_cap = (
                            16
                        )
                        portfolio_max_pragmas = (
                            min(int(args.max_total_pragmas), portfolio_pragma_cap)
                            if int(args.max_total_pragmas or 0) > 0
                            else portfolio_pragma_cap
                        )
                        expert_variants: List[Dict[str, Any]] = []
                        for variant in portfolio_variants:
                            variant["selection_surface"] = "llm_only"
                            variant["generator"] = "llm"
                        for variant in expert_variants:
                            variant["selection_surface"] = (
                                "system_expert"
                            )
                        expert_variants = sorted(
                            expert_variants,
                            key=_rank_system_expert_variant,
                        )
                        expert_budget = 0
                        portfolio_variants = _append_unique_portfolio_variants(
                            portfolio_variants,
                            expert_variants[:expert_budget],
                            max_variants=len(portfolio_variants) + expert_budget,
                        )
                        if not portfolio_variants:
                            llm_decision = str(
                                (_extract_json(llm_raw) or {}).get("decision") or ""
                            ).strip().lower()
                            failure_stage = (
                                "llm_abstained"
                                if llm_decision == "abstain"
                                else "no_portfolio_variants"
                            )
                            candidate_outcomes.append(_candidate_outcome_record(
                                ci=ci,
                                candidate_goal=candidate_goal,
                                generator="llm_template_fills_portfolio",
                                candidate_family="frontier_portfolio10",
                                fills={},
                                slots=slots,
                                baseline=base,
                                run_dir="",
                                log_path="",
                                rpt_path=None,
                                apply_ok=False,
                                apply_msg=(
                                    "LLM abstained; skipped HLS candidate."
                                    if llm_decision == "abstain"
                                    else "LLM returned no valid portfolio variants; skipped HLS candidate."
                                ),
                                hls_ok=False,
                                speedup=None,
                                m_new=None,
                                meta={"failure_stage": failure_stage},
                            ))
                            if best["m_new"] is None:
                                best.update({
                                    "rationale": rationale or "LLM returned no valid portfolio variants.",
                                    "run_dir": "",
                                    "log_path": "",
                                    "rpt_path": None,
                                    "apply_ok": False,
                                    "apply_msg": "LLM returned no valid portfolio variants; skipped HLS candidate.",
                                    "hls_ok": False,
                                    "fills": {},
                                    "slots": slots,
                                    "target_rel": ",".join(sorted(templates_by_file.keys())),
                                    "llm_raw": llm_raw,
                                    "llm_usage": candidate_llm.get("usage_total") or getattr(llm_client, "last_usage", None),
                                    "llm_usage_last_call": getattr(llm_client, "last_usage", None),
                                    "llm_finish_reason": candidate_llm.get("last_finish_reason"),
                                    "llm_call_record": candidate_llm,
                                    "planner_prompt": planner_prompt,
                                    "candidate_goal": candidate_goal or None,
                                    "candidate_family": "frontier_portfolio10",
                                })
                            continue

                        vi = 0
                        while vi < len(portfolio_variants):
                            variant = portfolio_variants[vi]
                            variant_name = str(variant.get("name") or f"variant{vi}")
                            variant_surface = _variant_selection_surface(variant)
                            variant_generator = str(variant.get("generator") or "").strip()
                            if not variant_generator or variant_generator == "llm":
                                outcome_generator = "llm_template_fills_portfolio"
                            else:
                                outcome_generator = variant_generator
                            source_transform_plan = (
                                variant.get("source_transform_plan")
                                or {"kind": "none", "targets": [], "parameters": [], "legality_checks": []}
                            )
                            source_transform_audit = _source_transform_plan_audit(source_transform_plan)
                            variant_goal = f"{candidate_goal}:{variant_name}" if candidate_goal else variant_name
                            variant_ci = ci * 100 + vi
                            variant_tag = f"{candidate_tag}-v{vi}-{variant_name}"
                            variant_strat_id = f"{strat_id}|variant={vi}:{variant_name}"
                            fills_before_final_guard = dict(variant.get("fills") or {})
                            variant_fills, fill_guard_meta = _finalize_template_fills(
                                fills_before_final_guard,
                                finalization_slots,
                                kernel_id=kernel_id,
                                candidate_goal=candidate_goal,
                                max_total_pragmas=portfolio_max_pragmas,
                                llm_provider=args.llm_provider,
                                generation_strategy="rag_schema_mid_goal_single",
                                prompt_allowed_slot_ids=prompt_allowed_ids,
                                factor16_probe_action_graph=(
                                    None
                                ),
                                factor16_anchor_group_id=str(
                                    (
                                        (
                                            portfolio_prompt_context.get(
                                                "cumulative_coverage_contract"
                                            )
                                            or {}
                                        ).get("required_group_ids")
                                        or [""]
                                    )[0]
                                ),
                                probe_only_action_graph=(
                                    portfolio_action_graph
                                    if "cumulative_qor_r4_8_structured_evidence_binding"
                                    in _HARD_PROBE_ONLY_MODES
                                    else None
                                ),
                                reject_probe_only_configuration=(
                                    "cumulative_qor_r4_8_structured_evidence_binding"
                                    in _HARD_PROBE_ONLY_MODES
                                ),
                            )
                            action_filter_meta = dict(fill_guard_meta.get("action_filter") or {})
                            candidate_selection_audit["dominated_action_count"] += int(
                                action_filter_meta.get("dominated_action_count") or 0
                            )
                            candidate_selection_audit["low_impact_action_count"] += int(
                                action_filter_meta.get("low_impact_action_count") or 0
                            )
                            candidate_selection_audit["within_candidate_exact_duplicate_count"] += int(
                                action_filter_meta.get("within_candidate_exact_duplicate_count") or 0
                            )
                            candidate_selection_audit["conflicting_action_count"] += int(
                                action_filter_meta.get("conflicting_action_count") or 0
                            )
                            candidate_control = {
                                "exact_actions": [],
                                "mechanism": {},
                                "exact_duplicate_of": None,
                                "mechanism_duplicate_of": None,
                                "mechanism_duplicate_policy": "record_only_soft_constraint",
                                "action_filter": action_filter_meta,
                                "portfolio_variant": {
                                    "name": variant_name,
                                    "frontier_group_ids": variant.get("frontier_group_ids") or [],
                                    "expected_effect": variant.get("expected_effect") or "",
                                    "risk_summary": variant.get("risk_summary") or "",
                                    "selection_surface": variant_surface,
                                    "generator": variant_generator or "llm",
                                    "source_transform_plan": source_transform_plan,
                                    "source_transform_dsl_audit": source_transform_audit,
                                    "config_vector": variant.get("config_vector") or {},
                                },
                            }

                            config_kind = str(
                                (variant.get("config_vector") or {}).get("config_kind") or ""
                            )
                            config_vector_audit = (
                                {}
                            )

                            v3_static_risk_audit = (
                                {}
                            )
                            if v3_static_risk_audit.get("skip"):
                                candidate_outcomes.append(_candidate_outcome_record(
                                    ci=variant_ci,
                                    candidate_goal=variant_goal,
                                    generator=outcome_generator,
                                    candidate_family=variant_name,
                                    fills=variant_fills,
                                    slots=slots,
                                    baseline=base,
                                    run_dir="",
                                    log_path="",
                                    rpt_path=None,
                                    apply_ok=False,
                                    apply_msg=(
                                        "Skipped LLM candidate before HLS due to static compile-risk gate: "
                                        + ", ".join(
                                            str(item.get("reason") or "")
                                            for item in v3_static_risk_audit.get("rejected_actions") or []
                                            if item.get("reason")
                                        )
                                    ),
                                    hls_ok=False,
                                    speedup=None,
                                    m_new=None,
                                    meta={
                                        "failure_stage": "static_compile_risk_rejected",
                                        "failure_reason_short": "v3_static_compile_risk_gate",
                                        "candidate_control": candidate_control,
                                    },
                                ))
                                vi += 1
                                continue

                            code_overrides: Dict[str, str] = {}
                            applied_counts_all: Dict[str, int] = {}
                            for fr, template_code in templates_by_file.items():
                                final_code, applied_counts = apply_fills(template_code, variant_fills)
                                code_overrides[fr] = final_code
                                for k, v in applied_counts.items():
                                    applied_counts_all[k] = v
                            raw_fill_admission = dict(
                                variant.get("raw_fill_admission_audit") or {}
                            )
                            if raw_fill_admission:
                                fill_guard_meta["fill_lifecycle_trace"] = (
                                    _build_fill_lifecycle_trace(
                                        raw_fill_admission,
                                        admitted_fills=fills_before_final_guard,
                                        sanitized_fills=variant_fills,
                                        fill_guard_meta=fill_guard_meta,
                                        applied_counts=applied_counts_all,
                                    )
                                )
                            source_transform_result = execute_source_transform_plan(
                                code_overrides,
                                source_transform_plan,
                                action_graph=portfolio_action_graph,
                            )
                            code_overrides = dict(source_transform_result.get("code_overrides") or code_overrides)
                            source_transform_audit = dict(source_transform_result.get("audit") or source_transform_audit)
                            source_transform_manifest = dict(source_transform_result.get("manifest") or {})
                            source_transform_changed = bool(source_transform_result.get("changed"))
                            source_transform_signature = str(source_transform_result.get("signature") or "")
                            candidate_control["portfolio_variant"]["source_transform_dsl_audit"] = source_transform_audit
                            if source_transform_manifest:
                                candidate_control["portfolio_variant"]["source_transform_manifest"] = source_transform_manifest

                            exact_signature, exact_actions = _candidate_exact_signature(variant_fills, slots)
                            mechanism_signature, mechanism_summary = _candidate_mechanism_signature(variant_fills, slots)
                            if source_transform_signature:
                                source_action = {
                                    "scope": ["source_transform"],
                                    "action": source_transform_signature,
                                    "kind": source_transform_manifest.get("kind"),
                                }
                                exact_actions.append(source_action)
                                exact_signature = json.dumps(
                                    {
                                        "pragma_actions": exact_signature,
                                        "source_transform": source_transform_signature,
                                    },
                                    sort_keys=True,
                                    separators=(",", ":"),
                                )
                                mechanism_summary = dict(mechanism_summary)
                                mechanism_summary["source_transform"] = {
                                    "kind": source_transform_manifest.get("kind"),
                                    "targets": source_transform_manifest.get("targets") or [],
                                    "regions": [
                                        {
                                            "file_rel": region.get("file_rel"),
                                            "function": region.get("function"),
                                            "kind": region.get("kind"),
                                        }
                                        for region in (source_transform_manifest.get("transformed_regions") or [])
                                        if isinstance(region, dict)
                                    ],
                                }
                                mechanism_signature = json.dumps(
                                    {
                                        "pragma_mechanism": mechanism_signature,
                                        "source_transform": mechanism_summary["source_transform"],
                                    },
                                    sort_keys=True,
                                    separators=(",", ":"),
                                )
                            candidate_control["exact_actions"] = exact_actions
                            candidate_control["mechanism"] = mechanism_summary

                            selected_transform_failed = _selected_source_transform_failed(
                                source_transform_audit,
                                changed=source_transform_changed,
                            )
                            if selected_transform_failed or (
                                not variant_fills and not source_transform_changed
                            ):
                                failure_stage = (
                                    "no_source_transform_match"
                                    if selected_transform_failed
                                    else "no_fills"
                                )
                                apply_msg = (
                                    "Portfolio variant returned a source_transform_plan, but no source region matched the static legality checks."
                                    if selected_transform_failed
                                    else "Portfolio variant returned no valid pragma fills; skipped HLS candidate."
                                )
                                candidate_outcomes.append(_candidate_outcome_record(
                                    ci=variant_ci,
                                    candidate_goal=variant_goal,
                                    generator=outcome_generator,
                                    candidate_family=variant_name,
                                    fills=variant_fills,
                                    slots=slots,
                                    baseline=base,
                                    run_dir="",
                                    log_path="",
                                    rpt_path=None,
                                    apply_ok=False,
                                    apply_msg=apply_msg,
                                    hls_ok=False,
                                    speedup=None,
                                    m_new=None,
                                    meta={
                                        "failure_stage": failure_stage,
                                        "candidate_control": candidate_control,
                                        "source_transform_manifest": source_transform_manifest,
                                    },
                                ))
                                vi += 1
                                continue

                            if exact_signature in seen_exact_candidates:
                                duplicate_of = seen_exact_candidates[exact_signature]
                                candidate_control["exact_duplicate_of"] = duplicate_of
                                candidate_selection_audit["exact_candidate_duplicate_count"] += 1
                                candidate_selection_audit["exact_candidate_duplicates"].append({
                                    "candidate_index": variant_ci,
                                    "duplicate_of": duplicate_of,
                                    "candidate_goal": variant_goal,
                                })
                                candidate_outcomes.append(_candidate_outcome_record(
                                    ci=variant_ci,
                                    candidate_goal=variant_goal,
                                    generator=outcome_generator,
                                    candidate_family=variant_name,
                                    fills=variant_fills,
                                    slots=slots,
                                    baseline=base,
                                    run_dir="",
                                    log_path="",
                                    rpt_path=None,
                                    apply_ok=False,
                                    apply_msg=f"Exact duplicate of candidate {duplicate_of}; skipped HLS candidate.",
                                    hls_ok=False,
                                    speedup=None,
                                    m_new=None,
                                    meta={
                                        "failure_stage": "exact_candidate_duplicate",
                                        "failure_reason_short": f"duplicate_of_candidate_{duplicate_of}",
                                        "candidate_control": candidate_control,
                                        "source_transform_manifest": source_transform_manifest,
                                    },
                                ))
                                vi += 1
                                continue
                            seen_exact_candidates[exact_signature] = variant_ci
                            if mechanism_signature in seen_mechanisms:
                                duplicate_of = seen_mechanisms[mechanism_signature]
                                candidate_control["mechanism_duplicate_of"] = duplicate_of
                                candidate_selection_audit["mechanism_duplicate_count"] += 1
                                candidate_selection_audit["mechanism_duplicates"].append({
                                    "candidate_index": variant_ci,
                                    "similar_to": duplicate_of,
                                    "candidate_goal": variant_goal,
                                    "mechanism": mechanism_summary,
                                })
                            else:
                                seen_mechanisms[mechanism_signature] = variant_ci

                            extra_artifacts = {
                                "candidate_goal.txt": variant_goal or "",
                                "portfolio_variant.json": json.dumps(variant, indent=2, ensure_ascii=False),
                                "source_transform_plan.json": json.dumps(source_transform_plan, indent=2, ensure_ascii=False),
                                "source_transform_manifest.json": json.dumps(source_transform_manifest, indent=2, ensure_ascii=False),
                                "dp_debug.json": dp_dbg or "",
                                "slots.json": json.dumps(slots, indent=2, ensure_ascii=False),
                                "planner_prompt.txt": planner_prompt,
                                "llm_raw.txt": llm_raw,
                                "llm_meta.json": json.dumps(candidate_llm, indent=2, ensure_ascii=False),
                                "fills_before_final_guard.json": json.dumps({"fills": fills_before_final_guard}, indent=2, ensure_ascii=False),
                                "fill_guard_meta.json": json.dumps(fill_guard_meta, indent=2, ensure_ascii=False),
                                "fill_lifecycle_trace.json": json.dumps(
                                    fill_guard_meta.get("fill_lifecycle_trace") or {},
                                    indent=2,
                                    ensure_ascii=False,
                                ),
                                "candidate_control.json": json.dumps(candidate_control, indent=2, ensure_ascii=False),
                                "fills_sanitized.json": json.dumps({"fills": variant_fills, "applied_counts": applied_counts_all}, indent=2, ensure_ascii=False),
                                "planner_source_view.txt": "\n\n".join([f"FILE: {x['file_rel']}\n{x['text']}" for x in planner_views]),
                                "planner_source_mode.txt": "snippet_windows",
                            }
                            for fr, template_code in templates_by_file.items():
                                extra_artifacts[f"template__{Path(fr).name}"] = template_code
                                extra_artifacts[f"code_with_pragmas__{Path(fr).name}"] = code_overrides[fr]
                            source_transform_validation_mode = (
                                "csim_synth"
                                if source_transform_changed and args.verification_mode == "synth_only"
                                else args.verification_mode
                            )

                            ok, run_dir, m_new, log_path, rpt_path, meta = run_vitis_hls(
                                kernel_id=kernel_id,
                                kernel_dir=kernel_dir,
                                dataset_tcl=dataset_tcl,
                                directives=[{"type": "_tag", "target": variant_strat_id}],
                                code_overrides=code_overrides,
                                run_key=variant_strat_id,
                                work_root=args.work_root,
                                vitis_root=args.vitis_root,
                                reuse_cache=True,
                                timeout_s=None if args.timeout_s == 0 else args.timeout_s,
                                extra_artifacts=extra_artifacts,
                                verification_mode=source_transform_validation_mode,
                                target_environment=target_environment,
                            )
                            meta = dict(meta or {})
                            meta["candidate_control"] = candidate_control
                            meta["applied_counts"] = applied_counts_all
                            meta["dp_fills"] = variant_fills
                            meta["fills_before_final_guard"] = fills_before_final_guard
                            meta["fill_guard_meta"] = fill_guard_meta
                            meta["source_transform_manifest"] = source_transform_manifest
                            meta["source_transform_validation_mode"] = source_transform_validation_mode
                            last = {"run_dir": run_dir, "log_path": log_path, "rpt_path": rpt_path}
                            if ok and m_new is None and source_transform_validation_mode == "csim_only":
                                m_new = _empty_metrics(top_func)
                            hls_ok = bool(ok and (m_new is not None or source_transform_validation_mode == "csim_only"))

                            apply_ok = False
                            msgs = []
                            try:
                                co_all = (meta or {}).get("code_overrides", {})
                                changed = 0
                                for fr in templates_by_file.keys():
                                    co = co_all.get(fr, {})
                                    if co.get("ok") and co.get("sha_before") and co.get("sha_after"):
                                        if co.get("sha_before") != co.get("sha_after"):
                                            changed += 1
                                            msgs.append(f"{fr}: {co.get('sha_before')[:8]} -> {co.get('sha_after')[:8]}")
                                apply_ok = changed > 0
                                apply_msg = "; ".join(msgs[:8]) if msgs else "code_overrides missing or unchanged"
                            except Exception:
                                apply_msg = "meta parse error"

                            speed = None
                            if base.latency_max and m_new and m_new.latency_max and m_new.latency_max > 0:
                                speed = float(base.latency_max) / float(m_new.latency_max)
                            candidate_outcomes.append(_candidate_outcome_record(
                                ci=variant_ci,
                                candidate_goal=variant_goal,
                                generator=outcome_generator,
                                candidate_family=variant_name,
                                fills=variant_fills,
                                slots=slots,
                                baseline=base,
                                run_dir=run_dir,
                                log_path=log_path,
                                rpt_path=rpt_path,
                                apply_ok=apply_ok,
                                apply_msg=apply_msg,
                                hls_ok=hls_ok,
                                speedup=speed,
                                m_new=m_new,
                                meta=meta,
                            ))
                            can_update_system_best = (
                                variant_surface == "llm_only"
                                or (
                                    verified_multi_mode
                                    and variant_surface == "verified_expander"
                                )
                            )

                            if not hls_ok:
                                if (
                                    can_update_system_best
                                    and best["m_new"] is None
                                ):
                                    best.update({
                                        "rationale": variant.get("rationale") or rationale,
                                        "run_dir": run_dir,
                                        "log_path": log_path,
                                        "rpt_path": rpt_path,
                                        "apply_ok": apply_ok,
                                        "apply_msg": apply_msg,
                                        "hls_ok": hls_ok,
                                        "fills": variant_fills,
                                        "slots": slots,
                                        "target_rel": ",".join(sorted(templates_by_file.keys())),
                                        "llm_raw": llm_raw,
                                        "llm_usage": candidate_llm.get("usage_total") or getattr(llm_client, "last_usage", None),
                                        "llm_usage_last_call": getattr(llm_client, "last_usage", None),
                                        "llm_finish_reason": candidate_llm.get("last_finish_reason"),
                                        "llm_call_record": candidate_llm,
                                        "planner_prompt": planner_prompt,
                                        "run_meta": meta or {},
                                        "candidate_goal": variant_goal or None,
                                        "candidate_family": variant_name,
                                        "source_transform_manifest": source_transform_manifest,
                                    })
                                vi += 1
                                continue

                            if (
                                can_update_system_best
                                and (best["m_new"] is None or score_candidate(m_new) < score_candidate(best["m_new"]))
                            ):
                                best.update({
                                    "rationale": variant.get("rationale") or rationale,
                                    "m_new": m_new,
                                    "run_dir": run_dir,
                                    "log_path": log_path,
                                    "rpt_path": rpt_path,
                                    "apply_ok": apply_ok,
                                    "apply_msg": apply_msg,
                                    "hls_ok": hls_ok,
                                    "speedup": speed,
                                    "fills": variant_fills,
                                    "slots": slots,
                                    "target_rel": ",".join(sorted(templates_by_file.keys())),
                                    "llm_raw": llm_raw,
                                    "llm_usage": candidate_llm.get("usage_total") or getattr(llm_client, "last_usage", None),
                                    "llm_usage_last_call": getattr(llm_client, "last_usage", None),
                                    "llm_finish_reason": candidate_llm.get("last_finish_reason"),
                                    "llm_call_record": candidate_llm,
                                    "planner_prompt": planner_prompt,
                                    "run_meta": meta or {},
                                    "candidate_goal": variant_goal or None,
                                    "candidate_family": variant_name,
                                    "source_transform_manifest": source_transform_manifest if source_transform_changed else None,
                                })
                            vi += 1
                        continue

                    candidate_selection_audit["unique_exact_candidate_count"] = len(seen_exact_candidates)
                    candidate_selection_audit["unique_mechanism_count"] = len(seen_mechanisms)
                    proposal_best = dict(best)
                    candidate_outcomes.insert(0, _candidate_outcome_record(
                        ci=-1,
                        candidate_goal="C0_baseline",
                        generator="deterministic_baseline",
                        candidate_family="baseline_noop",
                        fills={},
                        slots=[],
                        baseline=base,
                        run_dir=baseline_run_dir,
                        log_path=baseline_log,
                        rpt_path=baseline_rpt_path,
                        apply_ok=True,
                        apply_msg="baseline/no-op candidate",
                        hls_ok=True,
                        speedup=1.0,
                        m_new=base,
                        meta=baseline_run_meta,
                    ))
                    best, no_regression = _retain_no_regression_candidate(
                        proposal_best,
                        baseline=base,
                        baseline_run_dir=baseline_run_dir,
                        baseline_log=baseline_log,
                        baseline_rpt=baseline_rpt_path,
                        baseline_run_meta=baseline_run_meta,
                    )
                    dt = time.time() - t0

                    run_dir_out = best["run_dir"] or last["run_dir"]
                    log_out = best["log_path"] or last["log_path"]
                    rpt_out = best["rpt_path"] or last["rpt_path"]

                    hls_ok = bool(best["hls_ok"])
                    synth_ok = bool(hls_ok and (best["apply_ok"] or False and (best["apply_ok"] or (best.get("plan_clean") == []))))
                    run_meta = dict(best.get("run_meta") or {})
                    differential_evidence: Dict[str, Any] = {}
                    if args.differential_manifest and run_meta.get("csim_pass") is True and run_dir_out:
                        try:
                            differential_evidence = compare_run_outputs(
                                kernel_id=kernel_id,
                                run_dir=run_dir_out,
                                manifest_path=args.differential_manifest,
                            )
                        except Exception as exc:
                            differential_evidence = {
                                "available": False,
                                "pass": None,
                                "reason": f"differential comparison failed: {exc}",
                            }
                        run_meta["differential_evidence"] = differential_evidence
                        if differential_evidence.get("available"):
                            run_meta["differential_pass"] = differential_evidence.get("pass")
                            run_meta["differential_max_abs_error"] = differential_evidence.get("max_abs_error")
                            run_meta["differential_max_rel_error"] = differential_evidence.get("max_rel_error")
                    differential_required = bool(
                        differential_evidence.get("available")
                        or run_meta.get("differential_pass") is not None
                    )
                    functional_verification_pass = bool(
                        run_meta.get("csim_pass") is True
                        and (
                            not differential_required
                            or run_meta.get("differential_pass") is True
                        )
                    )
                    run_meta["functional_verification_pass"] = functional_verification_pass
                    run_meta["functional_verification_mode"] = (
                        "golden_output_differential"
                        if differential_required
                        else "native_self_checking_csim"
                    )
                    functional_fills = best.get("fills") or {}
                    retrieval_u = rmeta.get("retrieval_confidence") or retrieval_confidence_from_meta(rmeta, expected_topk=args.topk)
                    source_transform_manifest = best.get("source_transform_manifest") or {}
                    source_rewrite_like = bool(source_transform_manifest)
                    rewrite_type = "source_rewrite"
                    if source_transform_manifest:
                        rewrite_type = str(source_transform_manifest.get("candidate_family") or "deterministic_source_transform")
                    functional_u = functional_equivalence_uncertainty(
                        fills=functional_fills,
                        llm_raw=best.get("llm_raw") or "",
                        apply_ok=bool(best["apply_ok"]),
                        source_rewrite=source_rewrite_like,
                        rewrite_type=rewrite_type if source_rewrite_like else "",
                        differential_pass=run_meta.get("differential_pass"),
                        differential_max_abs_error=run_meta.get("differential_max_abs_error"),
                        differential_max_rel_error=run_meta.get("differential_max_rel_error"),
                        differential_coverage=(differential_evidence.get("coverage") if differential_evidence else None),
                        csim_pass=run_meta.get("csim_pass"),
                        cosim_pass=run_meta.get("cosim_pass"),
                        retrieval_meta=rmeta,
                    )
                    board_u = board_runnability_uncertainty(
                        baseline=base.__dict__,
                        new=(best["m_new"].__dict__ if best["m_new"] else None),
                        hls_ok=hls_ok,
                        synth_ok=synth_ok,
                    )
                    verify_gate = verification_decision(retrieval_u, functional_u, board_u)
                    kernel_uncertainty = {
                        "functional": functional_u,
                        "deployability": board_u,
                    }
                    auxiliary_evidence = {
                        "retrieval": retrieval_u,
                    }
                    llm_usage_total = _sum_llm_usage(candidate_records)
                    llm_truncated = any(bool(r.get("truncated_by_finish_reason")) for r in candidate_records)
                    observed_planner_prompt = latest_planner_prompt or best.get("planner_prompt") or ""
                    observed_llm_raw = latest_llm_raw or best.get("llm_raw") or ""
                    observed_slots = latest_slots or best.get("slots") or []
                    observed_call_record = next(
                        (
                            record
                            for record in reversed(candidate_records)
                            if int(record.get("num_llm_calls") or 0) > 0
                        ),
                        best.get("llm_call_record"),
                    )
                    observed_finish_reason = (
                        observed_call_record.get("last_finish_reason")
                        if isinstance(observed_call_record, dict)
                        else best.get("llm_finish_reason")
                    )
                    prompt_audit = _prompt_audit(
                        rmeta=rmeta,
                        max_context_chars=args.max_context_chars,
                        planner_prompt=observed_planner_prompt,
                        candidate_records=candidate_records,
                        llm_truncated=llm_truncated,
                    )
                    speedup_fields = speedup_variant_fields(best["speedup"], baseline_variant)
                    selected_run_dir = str(run_dir_out or best.get("run_dir") or "")
                    for outcome in candidate_outcomes:
                        if no_regression.get("selected_baseline"):
                            outcome["selected"] = outcome.get("candidate_goal") == "C0_baseline"
                        else:
                            outcome["selected"] = bool(selected_run_dir and outcome.get("run_dir") == selected_run_dir)
                    action_trace_ledger = _build_action_trace_ledger(
                        raw_slots=observed_slots,
                        planner_prompt=observed_planner_prompt,
                        candidate_outcomes=candidate_outcomes,
                    )
                    llm_only_best = _surface_best_summary(candidate_outcomes, surface="llm_only")
                    system_expert_best = _surface_best_summary(
                        candidate_outcomes,
                        surface="system_expert",
                    )
                    verified_expander_best = _surface_best_summary(
                        candidate_outcomes,
                        surface="verified_expander",
                    )
                    verified_multi_best = _surface_best_summary(
                        candidate_outcomes,
                        surface=None,
                        include_surfaces={"llm_only", "verified_expander"},
                    )
                    monotonic_multi_summary = (
                        {}
                    )
                    if monotonic_multi_summary:
                        primary_metric_name = "monotonic_multi_retained_speedup"
                        primary_metric_speedup = monotonic_multi_summary.get("retained_speedup")
                    else:
                        primary_metric_name = (
                            "llm_only_best_retained_speedup"
                        )
                        primary_metric_speedup = (
                            llm_only_best.get("retained_speedup")
                        )

                    fo.write(json.dumps({
                        "kernel_id": kernel_id,
                        "kernel_dir": display_benchmark_path(kernel_dir),
                        "dataset_tcl": display_benchmark_path(dataset_tcl),
                        "suite": t.get("suite") or kernel_id.split("/", 1)[0],
                        "scale_tier": t.get("scale_tier"),
                        "scale_score": t.get("scale_score"),
                        "testbench_oracle_strength": t.get("testbench_oracle_strength"),
                        "kb_label": args.kb_label,
                        "kb_index": args.kb_index,
                        "index_meta": idx_meta,

                        "query_mode": qmode,
                        "retrieval_mode": rmode,
                        "prompt_retrieval_label": args.prompt_retrieval_label or rmode,
                        "rag_card_mode": "dsepoint_document",
                        "rag_evidence_policy": args.rag_evidence_policy,
                        "parent_hydration_view": "direct_topk_chunks_v1",
                        "graph_retrieval_mode": args.graph_retrieval_mode,
                        "graph_binding_kg_dir": None,
                        "graph_binding_corpus": None,
                        "graph_binding_top_parents": args.graph_binding_top_parents,
                        "graph_retrieval_kg_dir": args.graph_retrieval_kg_dir or None,
                        "graph_parent_topk": args.graph_parent_topk,
                        "gen_mode": "single",
                        "generation_strategy": "rag_schema_mid_goal_single",
                        "llm_provider": args.llm_provider,
                        "llm_model": llm_model,
                        "openai_reasoning_effort": (
                            os.environ.get("OPENAI_REASONING_EFFORT") if args.llm_provider == "openai" else None
                        ),
                        "same_task_dse_mode": "off",
                        "retrieval_corpus_split": args.retrieval_corpus_split,
                        "retrieval_exclude_kernels_file": args.retrieval_exclude_kernels_file,
                        "retrieval_excluded_kernel_ids": sorted(retrieval_excluded_kernel_ids),
                        "prompt_freeze_id": args.prompt_freeze_id or None,
                        "api_call_ledger": args.api_call_ledger or None,
                        "frozen_contract": frozen_contract_info.get("path") or None,
                        "frozen_contract_sha256": frozen_contract_info.get("sha256") or None,
                        "runtime_import_closure_sha256": (
                            frozen_contract_info.get("runtime_import_closure_sha256") or None
                        ),
                        "candidate_goal": best.get("candidate_goal"),
                        "candidate_family": best.get("candidate_family"),
                        "llm_repair_mode": "off",
                        "strategy_version": args.strategy_version,
                        "sampling_seed_namespace": sampling_seed_namespace,
                        "validate_mode": args.validate_mode,
                        "effective_validate_mode": effective_validate_mode,
                        "llm_output_policy": "strict",
                        "llm_num_predict": args.llm_num_predict,
                        "slot_ablation_mode": "current_target_cards",
                        "prompt_ablation_mode": "cumulative_qor_r4_8_structured_evidence_binding",
                        "action_surface_mode": "cumulative_qor_r4_8_structured_evidence_binding" or "cumulative_qor_r4_8_structured_evidence_binding",
                        "max_total_pragmas": args.max_total_pragmas,
                        "unroll_max_factor": args.unroll_max_factor,
                        "partition_max_factor": args.partition_max_factor,
                        "apply_mode": "dp_template",
                        "dsepoint_root": display_benchmark_path(""),
                        "baseline_mode": args.baseline_mode,
                        "baseline_variant": baseline_variant,
                        "baseline_source_kernel_dir": display_benchmark_path(baseline_source_kernel_dir) if baseline_source_kernel_dir else "",
                        "requested_target_environment": target_environment,
                        "target_environment": target_environment,
                        "actual_target_environment": actual_target_environment,
                        "target_source_fingerprint": target_source_fingerprint,
                        "target_hls_pragma_configuration": target_hls_pragma_configuration,
                        "dataset_seen_pairing": t.get("dataset_seen_pairing"),

                        "retrieval_meta": rmeta,
                        "retrieved_chunk_ids": [chunks[i]["chunk_id"] for i in idxs][:50],

                        "baseline_rpt": baseline_rpt_path,
                        "baseline_source": baseline_source,
                        "baseline_run_dir": baseline_run_dir,
                        "baseline_log": baseline_log,
                        "baseline_run_meta": baseline_run_meta,
                        "baseline": base.__dict__,
                        "baseline_diagnostics": baseline_diagnostics,

                        "existing_directives_in_dataset_tcl": existing,
                        "array_candidates": array_cands,
                        "loop_candidates": loop_cands,

                        "plan_rationale": best["rationale"],
                        "plan_directives_raw": best.get("plan_raw"),
                        "plan_directives_parsed_raw": best.get("plan_parsed_raw"),
                        "directives": best.get("plan_clean"),
                        "plan_llm_raw": observed_llm_raw,
                        "planner_prompt": observed_planner_prompt,
                        "llm_usage": (
                            observed_call_record.get("usage_total")
                            if isinstance(observed_call_record, dict)
                            else best.get("llm_usage")
                        ),
                        "llm_usage_last_call": (
                            observed_call_record.get("last_usage")
                            if isinstance(observed_call_record, dict)
                            else best.get("llm_usage_last_call")
                        ),
                        "llm_usage_total": llm_usage_total,
                        "llm_finish_reason": observed_finish_reason,
                        "llm_truncated": llm_truncated,
                        "prompt_audit": prompt_audit,
                        "llm_call_record": observed_call_record,
                        "llm_candidate_records": candidate_records,
                        "candidate_outcomes": candidate_outcomes,
                        "fill_lifecycle_traces": [
                            outcome.get("fill_lifecycle_trace")
                            for outcome in candidate_outcomes
                            if outcome.get("fill_lifecycle_trace")
                        ],
                        "candidate_selection_audit": candidate_selection_audit,
                        "action_trace_ledger": action_trace_ledger,
                        "llm_only_best": llm_only_best,
                        "system_expert_best": system_expert_best,
                        "verified_expander_best": verified_expander_best,
                        "verified_multi_best": verified_multi_best,
                        "monotonic_multi_summary": monotonic_multi_summary,
                        "single_anchor_best_speedup": monotonic_multi_summary.get("single_anchor_best_speedup"),
                        "multi_extended_best_speedup": monotonic_multi_summary.get("multi_extended_best_speedup"),
                        "multi_incremental_gain": monotonic_multi_summary.get("multi_incremental_gain"),
                        "multi_extended_accepted": monotonic_multi_summary.get("multi_extended_accepted"),
                        "speedup_llm_only": llm_only_best.get("retained_speedup"),
                        "speedup_system_expert": system_expert_best.get("retained_speedup"),
                        "speedup_verified_expander": verified_expander_best.get("retained_speedup"),
                        "speedup_verified_multi": verified_multi_best.get("retained_speedup"),
                        "primary_metric": primary_metric_name,
                        "primary_metric_speedup": primary_metric_speedup,
                        "primary_metric_surface": (
                            "llm_only"
                        ),
                        "proposal_best_speedup": no_regression.get("proposal_best_speedup"),
                        "proposal_best_goal": no_regression.get("proposal_best_goal"),
                        "proposal_best_run_dir": no_regression.get("proposal_best_run_dir"),
                        "retained_system_speedup": no_regression.get("retained_system_speedup"),
                        "no_regression_selection": no_regression,

                        "dp_target_rel": best.get("target_rel"),
                        "dp_slots": best.get("slots"),
                        "dp_fills": best.get("fills"),
                        "source_transform_manifest": best.get("source_transform_manifest"),

                        "hls_ok": hls_ok,
                        "apply_ok": bool(best["apply_ok"]),
                        "apply_msg": best["apply_msg"],
                        "synth_ok": synth_ok,
                        "verification_mode": args.verification_mode,
                        "differential_manifest": args.differential_manifest,
                        "run_meta": run_meta,
                        "failure_stage": run_meta.get("failure_stage"),
                        "failure_reason_short": run_meta.get("failure_reason_short"),
                        "hls_wall_time_s": run_meta.get("hls_wall_time_s"),
                        "pre_hls_check_ok": run_meta.get("pre_hls_check_ok"),
                        "csim_pass": run_meta.get("csim_pass"),
                        "cosim_pass": run_meta.get("cosim_pass"),
                        "differential_pass": run_meta.get("differential_pass"),
                        "differential_evidence": differential_evidence,
                        "functional_verification_pass": functional_verification_pass,
                        "functional_verification_mode": run_meta.get("functional_verification_mode"),
                        "kernel_uncertainty": kernel_uncertainty,
                        "auxiliary_evidence": auxiliary_evidence,
                        "verification_decision": verify_gate,
                        "uncertainty": {
                            "deprecated": True,
                            "note": "Use kernel_uncertainty.functional and kernel_uncertainty.deployability for decisions; retrieval is auxiliary evidence.",
                            "retrieval": retrieval_u,
                            "functional_equivalence": functional_u,
                            "board_runnability": board_u,
                            "verification_decision": verify_gate,
                        },

                        "run_dir": run_dir_out,
                        "log_path": log_out,
                        "new_rpt": rpt_out,
                        "new": (best["m_new"].__dict__ if best["m_new"] else None),

                        "speedup": best["speedup"],
                        **speedup_fields,
                        "runtime_s": dt,
                    }, ensure_ascii=False) + "\n")
                    fo.flush()

                    if args.resume:
                        done.add(key)

    print(f"OK -> {outp}")


if __name__ == "__main__":
    main()
