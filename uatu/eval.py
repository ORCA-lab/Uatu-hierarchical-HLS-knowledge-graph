# uatu/eval.py
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def safe_float(x) -> Optional[float]:
    if x is None:
        return None
    try:
        v = float(x)
        if math.isfinite(v):
            return v
        return None
    except Exception:
        return None


def quantiles(xs: List[float], qs=(0.1, 0.5, 0.9)) -> Dict[str, float]:
    xs = sorted([x for x in xs if x is not None and math.isfinite(x)])
    if not xs:
        return {}
    out = {}
    n = len(xs)
    for q in qs:
        idx = int(q * (n - 1))
        out[f"p{int(q*100)}"] = xs[idx]
    return out


def stats(xs: List[float]) -> Dict[str, Any]:
    xs2 = [x for x in xs if x is not None and math.isfinite(x)]
    if not xs2:
        return {"avg": None, "geomean": None, "p10": None, "p50": None, "p90": None}
    avg = sum(xs2) / len(xs2)
    geomean = (
        math.exp(sum(math.log(x) for x in xs2) / len(xs2))
        if all(x > 0 for x in xs2)
        else None
    )
    qs = quantiles(xs2, (0.1, 0.5, 0.9))
    return {
        "avg": avg,
        "geomean": geomean,
        "p10": qs.get("p10"),
        "p50": qs.get("p50"),
        "p90": qs.get("p90"),
    }


def area_proxy(m: dict) -> float:
    # same weights as earlier; adjust if you want
    w = {"dsp": 100.0, "bram_18k": 500.0, "uram": 800.0, "lut": 1.0, "ff": 0.2}

    def g(k: str) -> float:
        v = m.get(k)
        return float(v) if v is not None else 0.0

    return w["dsp"] * g("dsp") + w["bram_18k"] * g("bram_18k") + w["uram"] * g("uram") + w["lut"] * g("lut") + w["ff"] * g("ff")


def strategy_key(r: dict) -> str:
    # Prefer explicit strategy_id if present
    sid = r.get("strategy_id")
    if sid:
        return str(sid)
    return (
        f'baseline={r.get("speedup_baseline_variant") or r.get("baseline_variant") or "provided_template"}|'
        f'{r.get("kb_label","")}|{r.get("query_mode","")}|{r.get("retrieval_mode","")}|'
        f'{r.get("gen_mode","")}|{r.get("generation_strategy","rag")}|'
        f'{r.get("validate_mode","")}|{r.get("apply_mode","")}'
    )


def is_candidate_success(r: dict) -> bool:
    return bool(r.get("synth_ok") or r.get("hls_ok"))


def normalized_failure_stage(r: dict) -> str:
    if r.get("status") == "baseline_failed":
        return "baseline_failed"
    if is_candidate_success(r):
        return "ok"

    meta = r.get("run_meta") or {}
    stage = meta.get("failure_stage") or r.get("failure_stage")
    if stage:
        return str(stage)

    msg = str(r.get("apply_msg") or "")
    reason = str(meta.get("failure_reason_short") or r.get("failure_reason_short") or "")
    rationale = str(r.get("plan_rationale") or "")
    fills = r.get("dp_fills")
    if "target file not found" in msg:
        return "source_detection_failed"
    if "LLM returned no valid" in msg or "no valid pragma fills" in rationale:
        return "no_fills"
    if isinstance(fills, dict) and not fills:
        return "no_fills"
    if reason:
        return reason
    return "unknown"


def llm_decision(r: dict) -> str:
    raw = r.get("plan_llm_raw")
    if not isinstance(raw, str) or not raw.strip():
        return ""
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return ""
    if not isinstance(parsed, dict):
        return ""
    return str(parsed.get("decision") or "").strip().lower()


def canonicalize_abstention(r: dict) -> Tuple[dict, bool]:
    """Apply the authoritative abstain decision to legacy result records."""
    if llm_decision(r) != "abstain":
        return r, False

    out = copy.deepcopy(r)
    baseline = copy.deepcopy(out.get("baseline") or {})
    if baseline:
        out["new"] = baseline
        out["new_rpt"] = out.get("baseline_rpt")
        out["run_dir"] = out.get("baseline_run_dir") or ""
        out["log_path"] = out.get("baseline_log")
    out["dp_fills"] = {}
    out["hls_ok"] = bool(baseline)
    out["synth_ok"] = bool(baseline)
    out["apply_ok"] = True
    out["apply_msg"] = "LLM abstained; retained the verified baseline."
    out["failure_stage"] = None
    out["failure_reason_short"] = None
    for key in (
        "speedup",
        "primary_metric_speedup",
        "proposal_best_speedup",
        "retained_system_speedup",
        "speedup_llm_only",
        "speedup_system_expert",
        "speedup_verified_expander",
        "speedup_verified_multi",
        "speedup_vs_minimal",
    ):
        if key in out:
            out[key] = 1.0
    for outcome in out.get("candidate_outcomes") or []:
        outcome["selected"] = outcome.get("candidate_goal") == "C0_baseline"
    out["metrics_semantic_correction"] = "abstain_retained_baseline"
    return out, True


def llm_candidate_outcomes(r: dict) -> List[dict]:
    if llm_decision(r) == "abstain":
        return [{
            "generator": "llm_abstention",
            "hls_ok": False,
            "run_dir": "",
            "failure_stage": "llm_abstained",
        }]
    return [
        outcome
        for outcome in (r.get("candidate_outcomes") or [])
        if str(outcome.get("generator") or "").startswith("llm")
    ]


def candidate_synthesis_summary(rows: List[dict]) -> Dict[str, Any]:
    outcomes = [outcome for row in rows for outcome in llm_candidate_outcomes(row)]
    attempted = [outcome for outcome in outcomes if bool(outcome.get("run_dir"))]
    succeeded = [outcome for outcome in outcomes if bool(outcome.get("hls_ok"))]
    failed = [outcome for outcome in attempted if not bool(outcome.get("hls_ok"))]
    not_synthesized = [outcome for outcome in outcomes if not bool(outcome.get("run_dir"))]
    failure_counts = Counter(
        normalized_failure_stage(outcome)
        for outcome in outcomes
        if not bool(outcome.get("hls_ok"))
    )
    return {
        "n_candidate_total": len(outcomes),
        "n_candidate_synth_attempted": len(attempted),
        "n_candidate_synth_ok": len(succeeded),
        "n_candidate_synth_failed": len(failed),
        "n_candidate_not_synthesized": len(not_synthesized),
        "candidate_synthesis_success_rate": (
            len(succeeded) / len(outcomes) if outcomes else None
        ),
        "attempted_synthesis_success_rate": (
            len(succeeded) / len(attempted) if attempted else None
        ),
        "candidate_failure_stage_counts": dict(sorted(failure_counts.items())),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="jsonl results (e.g., results/all.jsonl or grid_*.jsonl)")
    ap.add_argument("--out", required=True, help="output metrics json")
    ap.add_argument("--out_csv", default="", help="output metrics csv (one row per strategy). default: <out>.csv")
    args = ap.parse_args()

    rows: List[dict] = []
    with open(args.pred, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row, _ = canonicalize_abstention(json.loads(line))
                rows.append(row)
            except Exception:
                continue

    groups: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        if r.get("status") == "baseline_failed":
            continue
        groups[strategy_key(r)].append(r)

    report: Dict[str, Any] = {}
    csv_rows: List[Dict[str, Any]] = []

    for k, rs in groups.items():
        n_total = len(rs)
        semantic_correction_count = sum(
            1 for r in rs if r.get("metrics_semantic_correction")
        )
        candidate_synth = candidate_synthesis_summary(rs)
        n_hls_ok = sum(1 for r in rs if bool(r.get("hls_ok")))
        n_apply_ok = sum(
            1
            for r in rs
            if bool(r.get("apply_ok", r.get("directive_apply_ok"))) or (r.get("directives") == [])
        )
        n_synth_ok = sum(1 for r in rs if bool(r.get("synth_ok")) and r.get("new") is not None)
        failure_counts = Counter(normalized_failure_stage(r) for r in rs if not is_candidate_success(r))
        baseline_variant_counts = Counter(
            str(r.get("speedup_baseline_variant") or r.get("baseline_variant") or "provided_template")
            for r in rs
        )

        hls_ok_rate = (n_hls_ok / n_total) if n_total else None
        apply_ok_rate = (n_apply_ok / n_total) if n_total else None
        final_synth_ok_rate = (n_synth_ok / n_total) if n_total else None
        synth_ok_rate = candidate_synth["candidate_synthesis_success_rate"]

        speedups: List[float] = []
        speedups_primary_metric: List[float] = []
        speedups_llm_only: List[float] = []
        speedups_system_expert: List[float] = []
        speedups_verified_expander: List[float] = []
        speedups_verified_multi: List[float] = []
        speedups_minimal: List[float] = []
        speedups_provided_template: List[float] = []
        lat_base: List[float] = []
        lat_new: List[float] = []
        ii_base: List[float] = []
        ii_new: List[float] = []

        dlat: List[float] = []
        dii: List[float] = []

        # resources
        delta = {x: [] for x in ("dsp", "bram_18k", "lut", "ff", "uram")}
        ratio = {x: [] for x in ("dsp", "bram_18k", "lut", "ff", "uram")}
        area_ratio: List[float] = []
        sp_per_area: List[float] = []

        for r in rs:
            if not (bool(r.get("synth_ok")) and r.get("new") is not None):
                continue

            b = r.get("baseline") or {}
            new = r.get("new") or {}

            b_lat = safe_float(b.get("latency_max"))
            n_lat = safe_float(new.get("latency_max"))
            b_ii = safe_float(b.get("ii_max"))
            n_ii = safe_float(new.get("ii_max"))

            # speedup
            sp = safe_float(r.get("speedup"))
            if sp is None and b_lat is not None and n_lat is not None and n_lat > 0:
                sp = b_lat / n_lat
            if sp is not None:
                speedups.append(sp)
            sp_primary = safe_float(r.get("primary_metric_speedup"))
            if sp_primary is None:
                sp_primary = sp
            if sp_primary is not None:
                speedups_primary_metric.append(sp_primary)
            sp_llm_only = safe_float(
                r.get("speedup_llm_only")
                or ((r.get("llm_only_best") or {}).get("retained_speedup") if isinstance(r.get("llm_only_best"), dict) else None)
            )
            if sp_llm_only is not None:
                speedups_llm_only.append(sp_llm_only)
            sp_system_expert = safe_float(
                r.get("speedup_system_expert")
                or ((r.get("system_expert_best") or {}).get("retained_speedup") if isinstance(r.get("system_expert_best"), dict) else None)
            )
            if sp_system_expert is not None:
                speedups_system_expert.append(sp_system_expert)
            sp_verified_expander = safe_float(
                r.get("speedup_verified_expander")
                or (
                    (r.get("verified_expander_best") or {}).get("retained_speedup")
                    if isinstance(r.get("verified_expander_best"), dict)
                    else None
                )
            )
            if sp_verified_expander is not None:
                speedups_verified_expander.append(sp_verified_expander)
            sp_verified_multi = safe_float(
                r.get("speedup_verified_multi")
                or (
                    (r.get("verified_multi_best") or {}).get("retained_speedup")
                    if isinstance(r.get("verified_multi_best"), dict)
                    else None
                )
            )
            if sp_verified_multi is not None:
                speedups_verified_multi.append(sp_verified_multi)
            sp_minimal = safe_float(r.get("speedup_vs_minimal"))
            if sp_minimal is not None:
                speedups_minimal.append(sp_minimal)
            sp_template = safe_float(r.get("speedup_vs_provided_template"))
            if sp_template is not None:
                speedups_provided_template.append(sp_template)

            if b_lat is not None:
                lat_base.append(b_lat)
            if n_lat is not None:
                lat_new.append(n_lat)
            if b_lat is not None and n_lat is not None:
                dlat.append(n_lat - b_lat)

            if b_ii is not None:
                ii_base.append(b_ii)
            if n_ii is not None:
                ii_new.append(n_ii)
            if b_ii is not None and n_ii is not None:
                dii.append(n_ii - b_ii)

            # resources
            for res in delta.keys():
                vb = safe_float(b.get(res))
                vn = safe_float(new.get(res))
                if vb is None or vn is None:
                    continue
                delta[res].append(vn - vb)
                if vb != 0:
                    ratio[res].append(vn / vb)

            # area + perf/area
            try:
                a_b = area_proxy(b)
                a_n = area_proxy(new)
                if a_b > 0:
                    ar = a_n / a_b
                    area_ratio.append(ar)
                    if sp is not None:
                        sp_per_area.append(sp / ar)
            except Exception:
                pass

        entry = {
            "n_total": n_total,
            "n_synth_ok": candidate_synth["n_candidate_synth_ok"],
            **candidate_synth,
            "hls_ok_rate": hls_ok_rate,
            "directive_apply_ok_rate": apply_ok_rate,
            "synth_success_rate": synth_ok_rate,
            "n_final_retained_synth_ok": n_synth_ok,
            "final_retained_synth_success_rate": final_synth_ok_rate,
            "failure_stage_counts": candidate_synth["candidate_failure_stage_counts"],
            "final_failure_stage_counts": dict(sorted(failure_counts.items())),
            "semantic_gate_correction_count": semantic_correction_count,
            "positive_speedup_gt_1_count": sum(sp > 1.0 for sp in speedups),
            "positive_speedup_gt_1p01_count": sum(sp > 1.01 for sp in speedups),
            "baseline_variant_counts": dict(sorted(baseline_variant_counts.items())),

            "speedup": stats(speedups),
            "speedup_primary_metric": stats(speedups_primary_metric),
            "speedup_llm_only": stats(speedups_llm_only),
            "speedup_system_expert": stats(speedups_system_expert),
            "speedup_verified_expander": stats(speedups_verified_expander),
            "speedup_verified_multi": stats(speedups_verified_multi),
            "speedup_vs_minimal": stats(speedups_minimal),
            "speedup_vs_provided_template": stats(speedups_provided_template),

            "latency_max_base": stats(lat_base),
            "latency_max_new": stats(lat_new),
            "delta_latency_max": stats(dlat),

            "ii_max_base": stats(ii_base),
            "ii_max_new": stats(ii_new),
            "delta_ii_max": stats(dii),

            "delta_dsp": stats(delta["dsp"]),
            "delta_bram_18k": stats(delta["bram_18k"]),
            "delta_lut": stats(delta["lut"]),
            "delta_ff": stats(delta["ff"]),
            "delta_uram": stats(delta["uram"]),

            "ratio_dsp": stats(ratio["dsp"]),
            "ratio_bram_18k": stats(ratio["bram_18k"]),
            "ratio_lut": stats(ratio["lut"]),
            "ratio_ff": stats(ratio["ff"]),
            "ratio_uram": stats(ratio["uram"]),

            "area_ratio": stats(area_ratio),
            "speedup_per_area": stats(sp_per_area),
        }
        report[k] = entry

        # CSV row (one line per strategy)
        def pick(d: Dict[str, Any], path: Tuple[str, ...]) -> Any:
            cur: Any = d
            for p in path:
                if not isinstance(cur, dict):
                    return None
                cur = cur.get(p)
            return cur

        csv_rows.append({
            "strategy": k,
            "n_total": n_total,
            "n_synth_ok": candidate_synth["n_candidate_synth_ok"],
            "n_candidate_total": candidate_synth["n_candidate_total"],
            "n_candidate_synth_attempted": candidate_synth["n_candidate_synth_attempted"],
            "n_candidate_synth_failed": candidate_synth["n_candidate_synth_failed"],
            "n_candidate_not_synthesized": candidate_synth["n_candidate_not_synthesized"],
            "synth_success_rate": synth_ok_rate,
            "attempted_synthesis_success_rate": candidate_synth["attempted_synthesis_success_rate"],
            "n_final_retained_synth_ok": n_synth_ok,
            "final_retained_synth_success_rate": final_synth_ok_rate,
            "hls_ok_rate": hls_ok_rate,
            "directive_apply_ok_rate": apply_ok_rate,
            "failure_stage_counts": json.dumps(candidate_synth["candidate_failure_stage_counts"], sort_keys=True),
            "final_failure_stage_counts": json.dumps(dict(sorted(failure_counts.items())), sort_keys=True),
            "semantic_gate_correction_count": semantic_correction_count,
            "positive_speedup_gt_1_count": entry["positive_speedup_gt_1_count"],
            "positive_speedup_gt_1p01_count": entry["positive_speedup_gt_1p01_count"],
            "baseline_variant_counts": json.dumps(dict(sorted(baseline_variant_counts.items())), sort_keys=True),

            "speedup_avg": pick(entry, ("speedup", "avg")),
            "speedup_geomean": pick(entry, ("speedup", "geomean")),
            "speedup_p50": pick(entry, ("speedup", "p50")),
            "speedup_p10": pick(entry, ("speedup", "p10")),
            "speedup_p90": pick(entry, ("speedup", "p90")),
            "speedup_primary_metric_avg": pick(entry, ("speedup_primary_metric", "avg")),
            "speedup_primary_metric_p50": pick(entry, ("speedup_primary_metric", "p50")),
            "speedup_llm_only_avg": pick(entry, ("speedup_llm_only", "avg")),
            "speedup_llm_only_p50": pick(entry, ("speedup_llm_only", "p50")),
            "speedup_system_expert_avg": pick(entry, ("speedup_system_expert", "avg")),
            "speedup_system_expert_p50": pick(entry, ("speedup_system_expert", "p50")),
            "speedup_verified_expander_avg": pick(entry, ("speedup_verified_expander", "avg")),
            "speedup_verified_expander_p50": pick(entry, ("speedup_verified_expander", "p50")),
            "speedup_verified_multi_avg": pick(entry, ("speedup_verified_multi", "avg")),
            "speedup_verified_multi_p50": pick(entry, ("speedup_verified_multi", "p50")),
            "speedup_vs_minimal_avg": pick(entry, ("speedup_vs_minimal", "avg")),
            "speedup_vs_minimal_p50": pick(entry, ("speedup_vs_minimal", "p50")),
            "speedup_vs_provided_template_avg": pick(entry, ("speedup_vs_provided_template", "avg")),
            "speedup_vs_provided_template_p50": pick(entry, ("speedup_vs_provided_template", "p50")),

            "lat_base_avg": pick(entry, ("latency_max_base", "avg")),
            "lat_new_avg": pick(entry, ("latency_max_new", "avg")),
            "delta_lat_avg": pick(entry, ("delta_latency_max", "avg")),

            "ii_base_avg": pick(entry, ("ii_max_base", "avg")),
            "ii_new_avg": pick(entry, ("ii_max_new", "avg")),
            "delta_ii_avg": pick(entry, ("delta_ii_max", "avg")),

            "delta_dsp_avg": pick(entry, ("delta_dsp", "avg")),
            "delta_bram_avg": pick(entry, ("delta_bram_18k", "avg")),
            "delta_lut_avg": pick(entry, ("delta_lut", "avg")),
            "delta_ff_avg": pick(entry, ("delta_ff", "avg")),
            "delta_uram_avg": pick(entry, ("delta_uram", "avg")),

            "area_ratio_avg": pick(entry, ("area_ratio", "avg")),
            "speedup_per_area_avg": pick(entry, ("speedup_per_area", "avg")),
        })

    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(report, indent=2), encoding="utf-8")

    out_csv = Path(args.out_csv) if args.out_csv else outp.with_suffix(outp.suffix + ".csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    # stable column order
    cols = [
        "strategy",
        "n_total", "n_synth_ok",
        "n_candidate_total", "n_candidate_synth_attempted", "n_candidate_synth_failed",
        "n_candidate_not_synthesized", "synth_success_rate",
        "attempted_synthesis_success_rate", "n_final_retained_synth_ok",
        "final_retained_synth_success_rate", "hls_ok_rate", "directive_apply_ok_rate",
        "failure_stage_counts", "final_failure_stage_counts",
        "semantic_gate_correction_count", "positive_speedup_gt_1_count",
        "positive_speedup_gt_1p01_count", "baseline_variant_counts",
        "speedup_avg", "speedup_geomean", "speedup_p50", "speedup_p10", "speedup_p90",
        "speedup_primary_metric_avg", "speedup_primary_metric_p50",
        "speedup_llm_only_avg", "speedup_llm_only_p50",
        "speedup_system_expert_avg", "speedup_system_expert_p50",
        "speedup_verified_expander_avg", "speedup_verified_expander_p50",
        "speedup_verified_multi_avg", "speedup_verified_multi_p50",
        "speedup_vs_minimal_avg", "speedup_vs_minimal_p50",
        "speedup_vs_provided_template_avg", "speedup_vs_provided_template_p50",
        "lat_base_avg", "lat_new_avg", "delta_lat_avg",
        "ii_base_avg", "ii_new_avg", "delta_ii_avg",
        "delta_dsp_avg", "delta_bram_avg", "delta_lut_avg", "delta_ff_avg", "delta_uram_avg",
        "area_ratio_avg", "speedup_per_area_avg",
    ]

    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in sorted(csv_rows, key=lambda x: (str(x["strategy"]))):
            w.writerow(r)

    print(f"OK -> {outp}")
    print(f"OK -> {out_csv}")


if __name__ == "__main__":
    main()
