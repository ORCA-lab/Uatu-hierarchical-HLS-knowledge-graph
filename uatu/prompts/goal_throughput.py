"""Throughput-goal planner prompt: the candidate with the largest expected latency reduction."""

from __future__ import annotations

from typing import Any, Dict, List

from .common import COMMON_RULES, OUTPUT_CONTRACT, SYSTEM_PROMPT
from .common import render_messages as _render_messages
from .common import render_user_prompt as _render_user_prompt


PROMPT_NAME = "goal_throughput"
GOAL_ID = "G1_throughput"

USER_PROMPT_TEMPLATE = f"""\
GOAL
G1 throughput: choose the legal causal mechanism with the largest expected reduction in top latency while remaining synthesizable within the benchmark budget.

{OUTPUT_CONTRACT}
{COMMON_RULES}
GOAL-SPECIFIC POLICY
- Anchor the candidate on the highest-impact supported compute, memory, or compute-memory bottleneck.
- Select aggressive parameters only when diagnostics show useful independent work and sufficient memory bandwidth for the added parallelism.
- Preserve a compute-memory causal closure when a selected schedule depends on report-matched bandwidth support; omit optional siblings and unrelated buffers.
- Do not collapse to a pipeline-only action when a directly matched memory limiter must be resolved for that pipeline to improve top latency.

CONTEXT_JSON
{{context_json}}

FINAL REMINDER
Return one JSON object. Maximize expected top-latency reduction, not numerical pragma aggressiveness.
"""


def render_user_prompt(context_json: Any) -> str:
    return _render_user_prompt(USER_PROMPT_TEMPLATE, context_json)


def render_messages(context_json: Any) -> List[Dict[str, str]]:
    return _render_messages(USER_PROMPT_TEMPLATE, context_json)


def render_full_prompt(context_json: Any) -> str:
    return f"SYSTEM\n{SYSTEM_PROMPT}\n\nUSER\n{render_user_prompt(context_json)}"
