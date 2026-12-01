"""Risk recommendations and actual finalizer enforcement stay distinguishable."""

import pytest
from uatu.run_grid import (
    _CUMULATIVE_QOR_R4_8_STRUCTURED_EVIDENCE_BINDING_MODE,
    _HARD_PROBE_ONLY_MODES,
    _finalize_template_fills,
)


@pytest.mark.parametrize("hard_rejection", [False, True])
def test_risk_metadata_reports_actual_finalization(hard_rejection):
    pragma = "#pragma HLS PIPELINE II=4"
    slot = {
        "slot_id": "DP_P", "kind": "pipeline", "location": "top/outer",
        "function": "top", "candidates": [pragma],
        "mechanism_relaxation_policy": {"pipeline_ii_choices": [4]},
        "loop_features": {"tripcount_value": 32},
    }
    graph = [{"legal_action_closure": {"schedule_actions": [{
        "slot_id": "DP_P", "kind": "pipeline",
        "compile_risk": {"pipeline_family_probe_only": True},
    }]}}]
    fills, meta = _finalize_template_fills(
        {"DP_P": pragma + "\n"}, [slot], kernel_id="synthetic/risk_contract",
        candidate_goal="G1_throughput", max_total_pragmas=4,
        llm_provider="openai", generation_strategy="rag_schema_mid_goal_single",
        prompt_allowed_slot_ids=["DP_P"], probe_only_action_graph=graph,
        reject_probe_only_configuration=hard_rejection,
    )
    assert meta["probe_only_configuration"]["hard_rejection_enabled"] is hard_rejection
    assert meta["probe_only_configuration"]["rejected"] is hard_rejection
    assert bool(fills) is not hard_rejection


def test_r4_8_remains_advisory():
    assert _CUMULATIVE_QOR_R4_8_STRUCTURED_EVIDENCE_BINDING_MODE not in _HARD_PROBE_ONLY_MODES
