#!/usr/bin/env python3
"""Build every planner prompt of a run without calling the LLM or starting Vitis HLS.

Same arguments as ``python -m uatu.run_grid``; normally used through the launcher:

    UATU_ENTRY="python3 scripts/preview_prompts.py" scripts/run_uatu.sh uatu tasks.jsonl out/preview

The generator is replaced by a stand-in that answers "abstain" and any attempt to synthesize fails
loudly, so nothing is spent.  Each result row keeps the full prompt (``planner_prompt``), the retrieved
evidence and the constructed pragma slots.  Local embeddings (retrieval) stay real.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uatu import run_grid as runner  # noqa: E402

_real_make_llm_client = runner.make_llm_client


class OfflineGenerator:
    """Stands in for the generator; never opens a connection."""

    last_usage = None
    last_finish_reason = "stop"
    last_response_meta = None

    def __init__(self):
        self.call_history = []

    def chat(self, model, messages, **kwargs):
        return '{"decision":"abstain","fills":{},"rationale":"offline prompt capture"}'

    def embed(self, *args, **kwargs):
        raise AssertionError("the offline generator has no embedding endpoint")


def make_client(*args, **kwargs):
    provider = kwargs.get("provider") or (args[0] if args else "")
    if str(provider) == "openai":
        return OfflineGenerator()
    return _real_make_llm_client(*args, **kwargs)


def no_synthesis(*args, **kwargs):
    raise AssertionError("synthesis is disabled during offline prompt capture")


if __name__ == "__main__":
    import os

    os.environ.setdefault("OPENAI_API_KEY", "offline-preview-no-network")
    with patch.object(runner, "make_llm_client", make_client), patch.object(runner, "run_vitis_hls", no_synthesis):
        runner.main()
