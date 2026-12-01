"""Provider-neutral rules shared by the goal prompts."""

from __future__ import annotations

import json
from typing import Any, Dict, List


SYSTEM_PROMPT = (
    "You are a Vitis HLS C/C++ source-pragma optimization expert. "
    "Select legal pragma deltas from typed baseline diagnostics and retrieved QoR evidence. "
    "Return one valid JSON object only, with no markdown or text outside JSON."
)

OUTPUT_CONTRACT = """\
OUTPUT CONTRACT
- Return JSON only: {{"decision":"optimize|abstain","fills":{{"DP_0000":"#pragma HLS ...\\n"}},"rationale":"...","evidence_ids":["E1"],"expected_effect":"..."}}.
- Return decision="abstain" with fills={{}} when no legal action has a defensible positive-QoR hypothesis.
- Fill keys must be exact slot IDs from CONTEXT_JSON.slot_candidates. Fill values may contain only valid '#pragma HLS ...' source pragmas.
- Do not output Tcl directives, source rewrites, invented slots or variables, markdown, or prose outside JSON.
- Pragma count and slot count are never targets. Select every action required by the complete goal-specific configuration; multiple independent mechanisms are allowed only when the goal policy requests multi-bottleneck coverage.
"""

COMMON_RULES = """\
EVIDENCE AND LEGALITY
- Optimize the effective synthesized baseline, not the source text alone. An automatically applied Vitis action is already present; never emit a family listed in baseline_effective_state.dominated_families.
- Diagnostics are typed and scope-specific. Function transaction interval is not loop achieved II. A loop diagnostic may support a slot only when its loop_uid matches exactly; memory-access containment does not transfer parent-loop II metrics.
- Rank targets by top_latency_impact_candidates. Exclude diagnostic_low_impact_slot_ids. MATERIAL evidence outranks UNKNOWN when expected impact is comparable; UNKNOWN is missing evidence, not contradiction.
- Retrieved source QoR polarity and current-target applicability are separate. A positive cross-kernel card is a mechanism prior, not proof for this target. Use it only when target-side diagnostics or source structure establish the same causal path.
- A canonical_action_closure or mechanism_closure_prior is an anonymized cross-kernel role/dependency prior. Map only its target-compatible roles to legal slots; an omitted source role never suppresses a report-backed target action.
- Use only a slot's pragma_space.allowed_families and exact allowed variable. syntax_examples show legal spelling, not parameter recommendations.
- mechanism_relaxation_policy is the hard parameter envelope. Respect its pipeline II choices, unroll bound and full-unroll flag, array factor bound, complete-partition flag, and legal dimensions.
- compile_risk is family-specific risk evidence, not structural illegality. Follow the active goal policy: when risk is advisory, a statically legal bounded action remains selectable in pass@1, but its expansion/resource risk must be justified against the target bottleneck and synthesis may reject it.

CAUSAL SELECTION
- Decide in this order: target bottleneck, hardware mechanism, required supporting actions, then parameters.
- Every fill must have a necessary role in the selected mechanism and an expected report-level effect, such as reducing a diagnosed II limiter or supplying concurrent accesses required by selected compute parallelism.
- A memory action may support a compute action only when the report-named array and source access path match that compute target. Do not partition unrelated or output-only storage as generic insurance.
- PIPELINE and UNROLL may share a loop when independent work and memory bandwidth support both. Parent/child loop conflicts, repeated same-variable memory actions, and exact duplicate actions are invalid.
- Choose parameters from useful parallelism, recurrence/dependence limits, access concurrency, tripcount, and resource risk. A lower II or larger factor is not inherently better.
- mechanism_bundles and critical_sweep_seed are ranked causal hypotheses, not required slots, exact recipes, parameter locks, or candidate-size targets.
- Treat negative_selection_hints as negative evidence. Do not compensate for an abstention or a duplicate mechanism by adding an unsupported pragma.
- In rationale, identify the target diagnostic, explain each fill's causal role, and state the expected report change and principal risk.
"""


def normalize_context_json(context_json: Any) -> str:
    if isinstance(context_json, str):
        return context_json
    return json.dumps(context_json, ensure_ascii=False, separators=(",", ":"))


def render_user_prompt(template: str, context_json: Any) -> str:
    return template.format(context_json=normalize_context_json(context_json))


def render_messages(template: str, context_json: Any) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": render_user_prompt(template, context_json)},
    ]
