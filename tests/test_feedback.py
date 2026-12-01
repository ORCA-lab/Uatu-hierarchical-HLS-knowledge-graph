"""Feedback requests: one appended tool message, deterministic seed, size gates."""

import json

import pytest

from uatu.feedback import (
    FEEDBACK_INSTRUCTION, BudgetExceeded, attempt_seed, first_round_status, make_feedback,
    next_feedback_request, select_best,
)


def _record(ok, latency=None, score=None):
    return {
        "baseline": {"latency_max": 1000},
        "candidate_outcomes": [
            {"selection_surface": "baseline"},
            {"selection_surface": "llm_only", "hls_ok": ok, "apply_ok": True, "dp_fills": {"DP_0001": "#pragma HLS PIPELINE"},
             "new": {"latency_max": latency} if latency else {}, "failure_stage": None if ok else "timeout",
             "failure_reason_short": None if ok else "hls_timeout", "selection_score": score},
        ],
    }


ORIGINAL = {"kernel_id": "suite/kernel", "model": "m", "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
            "kwargs": {"format": {"type": "object"}, "options": {"seed": 1, "temperature": 0.2}}}
RESPONSE = json.dumps({"decision": "optimize", "config": {"fills": [{"slot_id": "DP_0001", "pragma": "#pragma HLS PIPELINE"}]}})


def test_failed_attempt_reports_no_qor():
    fb = make_feedback(_record(False), RESPONSE, 1)
    assert fb["synthesis_success"] is False and fb["raw_speedup"] is None and fb["measured_metrics"] == {}
    assert fb["proposed_fills"][0]["slot_id"] == "DP_0001"


def test_round_two_appends_one_message_and_reseeds():
    fb = make_feedback(_record(False), RESPONSE, 1)
    req = next_feedback_request(ORIGINAL, fb, 2)
    assert req["messages"][:2] == ORIGINAL["messages"] and len(req["messages"]) == 3
    assert req["messages"][2]["content"].startswith(FEEDBACK_INSTRUCTION)
    assert req["kwargs"]["options"]["seed"] == attempt_seed("suite/kernel", 2)
    assert ORIGINAL["kwargs"]["options"]["seed"] == 1  # the original request is not mutated


def test_round_three_needs_the_compact_first_status():
    first = make_feedback(_record(False), RESPONSE, 1)
    second_record = _record(True, latency=250, score=[250, 0])
    second = make_feedback(second_record, RESPONSE, 2)
    with pytest.raises(ValueError):
        next_feedback_request(ORIGINAL, second, 3)
    status = first_round_status(first, [_record(False), second_record])
    assert status["best_candidate_id"] == 2 and status["best_latency_max"] == 250
    req = next_feedback_request(ORIGINAL, second, 3, status)
    assert json.loads(req["messages"][2]["content"].split("TOOL_FEEDBACK_JSON\n", 1)[1])["first_round_status"] == status


def test_select_best_keeps_the_baseline_without_an_improvement():
    assert select_best([_record(False), _record(True, latency=2000, score=[2000, 0])]) == 0


def test_oversized_request_is_deferred():
    fb = make_feedback(_record(False), RESPONSE, 1)
    with pytest.raises(BudgetExceeded):
        next_feedback_request(ORIGINAL, fb, 2, max_request_tokens=10)
