#!/usr/bin/env python3
"""uatu.run_grid entry used by run_feedback.py; it never calls the generator itself.

FEEDBACK_MODE selects the behaviour:

* ``record``  save the exact generation request of every task (model, messages, kwargs) to
  $FEEDBACK_RECORD_DIR/<sha16(kernel)>.json; synthesis disabled.
* ``replay``  the planner's request must equal the saved original request byte for byte; the
  generator stand-in returns the given feedback-round response text, and the pipeline validates,
  applies and synthesizes it exactly like any candidate.
* ``dryrun``  replay with synthesis stubbed (reported as blocked).

Local embeddings (retrieval) stay real.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uatu import run_grid as runner  # noqa: E402

_real_make_llm_client = runner.make_llm_client
MODE = os.environ.get("FEEDBACK_MODE", "")


def _key(kernel: str) -> str:
    return hashlib.sha256(kernel.encode()).hexdigest()[:16]


class _Base:
    last_usage = None
    last_finish_reason = "stop"
    last_response_meta = None

    def __init__(self):
        self.call_history = []

    def embed(self, *args, **kwargs):
        raise AssertionError("the generator stand-in has no embedding endpoint")


class Recorder(_Base):
    """Saves the request the planner would send; answers abstain (no fills, no synthesis)."""

    def chat(self, model, messages, **kwargs):
        user = next(m["content"] for m in messages if m["role"] == "user")
        digest = hashlib.sha256(user.encode()).hexdigest()
        kernel = json.loads(os.environ.get("FEEDBACK_KERNEL_MAP", "{}")).get(digest)
        out = Path(os.environ["FEEDBACK_RECORD_DIR"])
        out.mkdir(parents=True, exist_ok=True)
        name = (_key(kernel) if kernel else "prompt_" + digest[:16]) + ".json"
        (out / name).write_text(json.dumps({"kernel_id": kernel, "model": model, "messages": messages, "kwargs": kwargs},
                                           ensure_ascii=False, indent=1) + "\n")
        return '{"decision":"abstain","fills":{},"rationale":"feedback request recording"}'


class Replayer(_Base):
    """Returns the saved feedback-round response for the exact original request."""

    def __init__(self):
        super().__init__()
        spec = json.loads(Path(os.environ["FEEDBACK_REPLAY_JSON"]).read_text())
        self.original, self.text = spec["original"], spec["text"]
        self.seen = 0

    def chat(self, model, messages, **kwargs):
        assert self.seen == 0, "exactly one generation per evaluation"
        assert model == self.original["model"], "model differs from the original request"
        assert messages == self.original["messages"], "planner prompt differs from the original request"
        assert json.loads(json.dumps(kwargs)) == self.original["kwargs"], "generation options differ from the original request"
        self.seen += 1
        return self.text


def make_client(*args, **kwargs):
    provider = kwargs.get("provider") or (args[0] if args else "")
    if str(provider) == os.environ.get("FEEDBACK_GENERATOR_PROVIDER", "openai"):
        return Recorder() if MODE == "record" else Replayer()
    return _real_make_llm_client(*args, **kwargs)


def no_synthesis(*args, **kwargs):
    raise AssertionError("synthesis is disabled while recording requests")


def blocked_synthesis(*args, **kwargs):
    return False, "", None, "", "", {"failure_stage": "offline_hls_blocked"}


if __name__ == "__main__":
    assert MODE in {"record", "replay", "dryrun"}, MODE
    os.environ.setdefault("OPENAI_API_KEY", "offline-feedback-entry-no-network")
    patches = [patch.object(runner, "make_llm_client", make_client)]
    if MODE == "record":
        patches.append(patch.object(runner, "run_vitis_hls", no_synthesis))
    elif MODE == "dryrun":
        patches.append(patch.object(runner, "run_vitis_hls", blocked_synthesis))
    for p in patches:
        p.start()
    try:
        runner.main()
    finally:
        for p in patches:
            p.stop()
