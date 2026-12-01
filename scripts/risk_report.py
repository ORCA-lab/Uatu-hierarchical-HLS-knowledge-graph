#!/usr/bin/env python3
"""Synthesis-risk scores and failure-detection metrics for the candidates of a results file.

Every model-authored candidate with a materialized run directory is scored from its source alone
(uatu/synthesis_risk.py): u0 = (legality flag, log(1 + baseline latency) + log(expansion factor)).
Labels come from the recorded outcome: 1 = synthesis timeout or tool rejection, 0 = synthesis passed;
candidates without added pragmas, without a run directory, or failing for another reason are left out.

The high-risk threshold is either given (--threshold LEGALITY,SCORE) or calibrated by k-fold
cross-validation over tasks under a false-positive-rate cap (--fpr_cap, default 0.10).

    scripts/risk_report.py --results out/uatu/results/uatu.jsonl --tasks tasks.jsonl --out risk.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uatu.synthesis_risk import calibrate_threshold, detection_metrics, is_high_risk, score_run_dir  # noqa: E402


REJECTION_CODES = ("[HLS 207-1186]", "[HLS 207-3776]", "[HLS 207-5514]", "[HLS 200-968]")


def outcome_label(candidate):
    """1 = synthesis timeout or tool rejection, 0 = synthesis passed, None = not a synthesis verdict."""
    stage = candidate.get("failure_stage") or ""
    reason = candidate.get("failure_reason_short") or ""
    if candidate.get("hls_ok"):
        return 0
    if "timeout" in reason or stage == "timeout":
        return 1
    if stage == "dataflow" or "dataflow_legality_failed" in reason:
        return 1
    log = Path(candidate["run_dir"]) / "vitis_hls_stdout.log"
    if log.is_file():
        text = log.read_text(errors="replace")
        if any("ERROR: " + code in text for code in REJECTION_CODES):
            return 1
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", required=True)
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--out", default="")
    parser.add_argument("--threshold", default="", help="fixed threshold 'LEGALITY,SCORE' instead of cross-validation")
    parser.add_argument("--fpr_cap", type=float, default=0.10)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    tasks = {json.loads(l)["kernel_id"]: json.loads(l) for l in open(args.tasks) if l.strip()}
    rows, skipped = [], {}
    for line in open(args.results):
        if not line.strip():
            continue
        row = json.loads(line)
        kernel = row["kernel_id"]
        cands = [c for c in row.get("candidate_outcomes", []) if c.get("selection_surface") == "llm_only"]
        if len(cands) != 1 or not cands[0].get("dp_fills") or not cands[0].get("run_dir"):
            skipped[kernel] = "no materialized candidate"
            continue
        c = cands[0]
        label = outcome_label(c)
        if label is None:
            skipped[kernel] = f"unlabelled failure ({c.get('failure_stage')})"
            continue
        try:
            scored = score_run_dir(c["run_dir"], Path(tasks[kernel]["dataset_tcl"]).parent, row["baseline"]["latency_max"])
        except (KeyError, OSError, ValueError) as exc:
            skipped[kernel] = str(exc)
            continue
        fold = int(hashlib.sha256(kernel.encode()).hexdigest(), 16) % args.folds
        rows.append({"kernel_id": kernel, "label": label, "fold": fold, **scored})

    if args.threshold:
        legality, value = args.threshold.split(",")
        thresholds = {f: (int(legality), float(value)) for f in range(args.folds)}
    else:
        thresholds = {f: calibrate_threshold([r for r in rows if r["fold"] != f], args.fpr_cap) for f in range(args.folds)}
    for r in rows:
        r["flag"] = is_high_risk(r["score"], thresholds[r["fold"]])
    failed = [r for r in rows if r["label"] == 1]
    total = sum(r.get("hls_wall_time_s") or 0 for r in failed)
    flagged = sum(r.get("hls_wall_time_s") or 0 for r in failed if r["flag"])
    report = {
        "metrics": detection_metrics(rows),
        "failed_synthesis_seconds": total,
        "flagged_failed_synthesis_seconds": flagged,
        "thresholds": {str(k): v for k, v in thresholds.items()},
        "skipped": skipped,
        "rows": [{k: r[k] for k in ("kernel_id", "label", "flag", "score", "effective_factor", "max_explicit_factor", "violations")} for r in rows],
    }
    print(json.dumps({k: report[k] for k in ("metrics", "failed_synthesis_seconds", "flagged_failed_synthesis_seconds", "thresholds")}, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
