"""Registry of goal prompts."""

from __future__ import annotations

from importlib import import_module
from types import ModuleType
from typing import Dict

_GOAL_MODULES: Dict[str, str] = {
    "G1_throughput": "uatu.prompts.goal_throughput",
}


def get_mid_goal_prompt_module(goal_id: str) -> ModuleType:
    if goal_id not in _GOAL_MODULES:
        known = ", ".join(_GOAL_MODULES)
        raise KeyError(f"unknown goal prompt {goal_id!r}; expected one of: {known}")
    return import_module(_GOAL_MODULES[goal_id])
