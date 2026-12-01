"""Synthesis-risk estimation: expansion factor, legality warnings, threshold calibration."""

from uatu.synthesis_risk import (
    added_pragmas, analyze_sources, calibrate_threshold, is_high_risk, max_explicit_factor, risk_score,
)

BASE = """
#define N 8
void top(int a[N][N], int b[N]) {
  for (int i = 0; i < N; i++) {
    for (int j = 0; j < N; j++) {
      b[i] += a[i][j];
    }
  }
}
"""


def _with(lines):
    out = BASE
    for anchor, pragma in lines:
        out = out.replace(anchor, anchor + "\n" + pragma, 1)
    return out


def test_added_pragmas_is_a_multiset_difference():
    cand = _with([("for (int j = 0; j < N; j++) {", "#pragma HLS UNROLL factor=4")])
    assert added_pragmas([cand], [BASE]) == ["#pragma HLS UNROLL factor=4"]
    assert max_explicit_factor(["#pragma HLS UNROLL factor=4", "#pragma HLS PIPELINE II=1"]) == 4


def test_nested_unroll_factors_multiply_along_the_nest():
    cand = _with([
        ("for (int i = 0; i < N; i++) {", "#pragma HLS UNROLL factor=2"),
        ("for (int j = 0; j < N; j++) {", "#pragma HLS UNROLL factor=4"),
    ])
    pragmas = added_pragmas([cand], [BASE])
    out = analyze_sources({"top.c": cand}, pragmas, max_explicit_factor(pragmas))
    assert out["effective_factor"] == 8 and not out["legality_flag"]


def test_pipeline_expands_by_the_trip_count_of_inner_loops():
    cand = _with([("for (int i = 0; i < N; i++) {", "#pragma HLS PIPELINE II=1")])
    out = risk_score({"top.c": cand}, added_pragmas([cand], [BASE]), baseline_latency=100)
    assert out["effective_factor"] == 8
    assert out["score"][0] == 0 and out["score"][1] > 0


def test_pragma_outside_a_function_is_a_legality_warning():
    cand = "#pragma HLS PIPELINE II=1\n" + BASE
    out = risk_score({"top.c": cand}, ["#pragma HLS PIPELINE II=1"], baseline_latency=100)
    assert out["score"][0] == 1
    assert out["violations"][0]["check"] == "pragma_outside_function"


def test_threshold_respects_the_false_positive_cap():
    rows = [{"score": (0, float(i)), "label": int(i >= 8)} for i in range(10)]
    rows.append({"score": (1, 0.0), "label": 1})
    tau = calibrate_threshold(rows, fpr_cap=0.0)
    assert tau == (0, 8.0)
    assert is_high_risk((1, 0.0), tau) and is_high_risk((0, 9.0), tau) and not is_high_risk((0, 7.0), tau)
