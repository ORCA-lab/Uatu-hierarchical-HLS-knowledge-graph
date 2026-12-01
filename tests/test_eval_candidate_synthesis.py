import json

from uatu.eval import (
    candidate_synthesis_summary,
    canonicalize_abstention,
)


def test_abstain_with_nonempty_config_retains_baseline_for_metrics() -> None:
    row = {
        "plan_llm_raw": json.dumps({
            "decision": "abstain",
            "config": {
                "fills": [
                    {"slot_id": "DP_0001", "pragma": "#pragma HLS DATAFLOW"}
                ]
            },
        }),
        "baseline": {"top": "dut", "latency_max": 526},
        "baseline_rpt": "baseline/dut_csynth.rpt",
        "baseline_run_dir": "baseline",
        "baseline_log": "baseline/vitis_hls.log",
        "new": {"top": "dut", "latency_max": 525},
        "speedup": 526 / 525,
        "speedup_vs_minimal": 526 / 525,
        "dp_fills": {"DP_0001": "#pragma HLS DATAFLOW\n"},
        "candidate_outcomes": [
            {"candidate_goal": "C0_baseline", "selected": False},
            {
                "candidate_goal": "G1_throughput",
                "generator": "llm_template_fills_portfolio",
                "hls_ok": True,
                "run_dir": "generated",
                "selected": True,
            },
        ],
    }

    corrected, changed = canonicalize_abstention(row)

    assert changed is True
    assert corrected["new"] == row["baseline"]
    assert corrected["speedup"] == 1.0
    assert corrected["speedup_vs_minimal"] == 1.0
    assert corrected["dp_fills"] == {}
    assert corrected["candidate_outcomes"][0]["selected"] is True
    assert corrected["candidate_outcomes"][1]["selected"] is False


def test_candidate_synthesis_summary_counts_timeout_as_failure() -> None:
    rows = [
        {
            "plan_llm_raw": json.dumps({"decision": "optimize"}),
            "candidate_outcomes": [{
                "generator": "llm_template_fills_portfolio",
                "hls_ok": True,
                "run_dir": "ok-run",
            }],
        },
        {
            "plan_llm_raw": json.dumps({"decision": "optimize"}),
            "candidate_outcomes": [{
                "generator": "llm_template_fills_portfolio",
                "hls_ok": False,
                "run_dir": "timeout-run",
                "failure_stage": "timeout",
            }],
        },
        {
            "plan_llm_raw": json.dumps({"decision": "optimize"}),
            "candidate_outcomes": [{
                "generator": "llm_template_fills_portfolio",
                "hls_ok": False,
                "run_dir": "",
                "failure_stage": "no_fills",
            }],
        },
        {
            "plan_llm_raw": json.dumps({"decision": "abstain"}),
            "candidate_outcomes": [],
        },
    ]

    summary = candidate_synthesis_summary(rows)

    assert summary["n_candidate_total"] == 4
    assert summary["n_candidate_synth_attempted"] == 2
    assert summary["n_candidate_synth_ok"] == 1
    assert summary["n_candidate_synth_failed"] == 1
    assert summary["n_candidate_not_synthesized"] == 2
    assert summary["candidate_synthesis_success_rate"] == 0.25
    assert summary["attempted_synthesis_success_rate"] == 0.5
    assert summary["candidate_failure_stage_counts"] == {
        "llm_abstained": 1,
        "no_fills": 1,
        "timeout": 1,
    }
