#!/usr/bin/env python3
"""Synthesis-feedback refinement for the tasks a single-shot run left without a valid candidate.

Round 1 is the existing single-shot result (reused, not regenerated).  Rounds 2 and 3 send the
unchanged original request plus one tool-feedback message (uatu/feedback.py) and evaluate each
response by replaying it through the method's unchanged pipeline (scripts/feedback_entry.py), so a
feedback-round candidate is validated, applied and synthesized exactly like a round-1 candidate.

    # originals + sizes only: no LLM call, no synthesis
    scripts/run_feedback.py record --method uatu --tasks tasks.jsonl --results out/uatu/results/uatu.jsonl --out out/feedback
    # LLM and synthesis stubbed (checks the plumbing)
    scripts/run_feedback.py dryrun --method uatu --tasks ... --results ... --out ...
    # real run: two extra generations and syntheses per unsuccessful task
    scripts/run_feedback.py run --method uatu --tasks ... --results ... --out ...

Environment: as for scripts/run_uatu.sh (UATU_INDEX, UATU_GRAPH, VITIS_ROOT, LLM_PROVIDER, LLM_MODEL, ...).
A request that was reserved but whose response was not saved is never retried automatically.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uatu.feedback import (  # noqa: E402
    BudgetExceeded, candidate_status, estimate_tokens, first_round_status, make_feedback,
    next_feedback_request, select_best,
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def rid(kernel: str) -> str:
    return sha(kernel.encode())[:16]


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")


def durable_once(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False)
        stream.flush()
        os.fsync(stream.fileno())


def rows_of(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def run_pipeline(args, kernels, out: Path, mode: str, extra_env=None) -> Path:
    """Run the method's pipeline on ``kernels`` through feedback_entry.py in the given mode."""
    tasks = {json.loads(l)["kernel_id"]: l for l in open(args.tasks) if l.strip()}
    out.mkdir(parents=True, exist_ok=True)
    task_file = out / "tasks.jsonl"
    task_file.write_text("".join(tasks[k] if tasks[k].endswith("\n") else tasks[k] + "\n" for k in kernels))
    env = {**os.environ, **(extra_env or {}), "FEEDBACK_MODE": mode,
           "FEEDBACK_GENERATOR_PROVIDER": os.environ.get("LLM_PROVIDER", "openai"),
           "UATU_ENTRY": f"{sys.executable} {ROOT / 'scripts/feedback_entry.py'}"}
    with (out / "pipeline.log").open("w") as log:
        code = subprocess.run(["bash", str(ROOT / "scripts/run_uatu.sh"), args.method, str(task_file), str(out)],
                              cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    if code:
        raise RuntimeError(f"pipeline failed ({mode}); see {out / 'pipeline.log'}")
    return out / "results" / f"{args.method}.jsonl"


def record_originals(args, root: Path, round1):
    """The exact generation request of every task, checked against its round-1 prompt.  No cost."""
    kmap = {sha(r["planner_prompt"].encode()): k for k, r in round1.items()}
    out = root / "_record"
    run_pipeline(args, sorted(round1), out, "record",
                 {"FEEDBACK_RECORD_DIR": str(out / "requests"), "FEEDBACK_KERNEL_MAP": json.dumps(kmap)})
    originals = {}
    for kernel, record in round1.items():
        path = out / "requests" / (rid(kernel) + ".json")
        if not path.exists():
            raise RuntimeError(f"{kernel}: the current prompt is not byte-identical to its round-1 prompt")
        request = read(path)
        user = next(m["content"] for m in request["messages"] if m["role"] == "user")
        assert user == record["planner_prompt"], kernel
        originals[kernel] = request
    return originals


def evaluate(args, kernel, original, text, folder: Path, mode: str):
    spec = folder / "replay_spec.json"
    write(spec, {"original": original, "text": text})
    results = run_pipeline(args, [kernel], folder / "eval", "replay" if mode == "run" else "dryrun",
                           {"FEEDBACK_REPLAY_JSON": str(spec)})
    return next(r for r in rows_of(results) if r["kernel_id"] == kernel)


def attempt_summary(number, record, *, text=None, usage=None, request=None, deferred=None):
    if deferred:
        return {"attempt": number, "deferred": deferred}
    candidate, valid, latency = candidate_status(record)
    baseline = record["baseline"]["latency_max"]
    try:
        proposed = json.loads(text if text is not None else record.get("plan_llm_raw") or "{}").get("config", {}).get("fills")
    except (ValueError, AttributeError):
        proposed = None
    return {"attempt": number, "proposed_fills": proposed, "applied_fills": candidate.get("dp_fills"),
            "apply_ok": candidate.get("apply_ok"), "synthesis_success": valid,
            "failure_stage": candidate.get("failure_stage"), "failure_reason": candidate.get("failure_reason_short"),
            "baseline_latency_max": baseline, "candidate_latency_max": latency if valid else None,
            "raw_speedup": baseline / latency if valid else None,
            "request_estimated_input_tokens": estimate_tokens(request) if request else None, "usage": usage}


def run_task(args, kernel, original, record1, root: Path, mode: str, client=None):
    folder = root / rid(kernel)
    write(folder / "original.json", original)
    feedback1 = make_feedback(record1, record1["plan_llm_raw"], 1)
    write(folder / "round1.json", {"kernel_id": kernel, "feedback": feedback1})
    records, attempts, texts = [record1], [attempt_summary(1, record1)], {1: record1["plan_llm_raw"]}
    for number in (2, 3):
        sub = folder / f"round_{number}"
        if (sub / "COMPLETE.json").exists():
            saved = read(sub / "COMPLETE.json")
            records.append(saved["record"]); attempts.append(saved["summary"]); texts[number] = saved["text"]
            continue
        try:
            if number == 2:
                request = next_feedback_request(original, feedback1, 2)
            else:
                if len(records) < 2:
                    raise BudgetExceeded("Previous round deferred; no real feedback available")
                feedback2 = make_feedback(records[1], texts[2], 2)
                request = next_feedback_request(original, feedback2, 3, first_round_status(feedback1, records))
        except BudgetExceeded as exc:
            write(sub / "DEFERRED.json", {"reason": str(exc), "no_call": True})
            attempts.append(attempt_summary(number, None, deferred=str(exc)))
            break
        assert request["messages"][:len(original["messages"])] == original["messages"]
        if (sub / "request.json").exists():
            assert read(sub / "request.json") == request, "request changed since reservation"
        write(sub / "request.json", request)
        digest = sha(json.dumps(request, sort_keys=True).encode())
        response_path, reservation = sub / "response.json", sub / "reservation.json"
        if response_path.exists():
            saved = read(response_path)
            assert saved["request_sha256"] == digest
        else:
            assert not reservation.exists(), "reserved request without a saved response: never auto-retry"
            durable_once(reservation, {"request_sha256": digest, "mode": mode})
            if mode == "run":
                text = client.chat(request["model"], request["messages"], **request["kwargs"])
                saved = {"request_sha256": digest, "text": text, "finish_reason": client.last_finish_reason,
                         "usage": client.last_usage, "metadata": client.last_response_meta, "offline": False}
            else:  # dry run: the round-1 response stands in for the model
                saved = {"request_sha256": digest, "text": record1["plan_llm_raw"], "finish_reason": "stop", "usage": {}, "offline": True}
            durable_once(response_path, saved)
        text = saved["text"] if saved.get("finish_reason") != "length" else "{}"  # truncated output is not repaired
        record = evaluate(args, kernel, original, text, sub, mode)
        summary = attempt_summary(number, record, text=text, usage=saved.get("usage"), request=request)
        write(sub / "COMPLETE.json", {"record": record, "summary": summary, "text": text})
        records.append(record); attempts.append(summary); texts[number] = text
    valid = [a for a in attempts if a.get("synthesis_success")]
    result = {"method": args.method, "kernel_id": kernel, "attempts": attempts, "recovered": bool(valid),
              "best_raw_speedup": max(a["raw_speedup"] for a in valid) if valid else None,
              "selected_attempt": select_best(records), "mode": mode}
    write(folder / "RESULT.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["record", "dryrun", "run"])
    parser.add_argument("--method", required=True)
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--results", required=True, help="single-shot results jsonl of the same method (round 1)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--lanes", type=int, default=4)
    args = parser.parse_args()
    args.tasks = str(Path(args.tasks).resolve())
    root = Path(args.out).resolve()

    round1 = {}
    for row in rows_of(args.results):
        if not row.get("plan_llm_raw") or not row.get("planner_prompt"):
            continue
        try:
            _, valid, _ = candidate_status(row)
        except StopIteration:
            continue  # no model-authored candidate (abstention)
        if not valid:
            round1[row["kernel_id"]] = row
    if args.limit:
        round1 = dict(list(round1.items())[: args.limit])
    print(json.dumps({"unsuccessful_tasks": len(round1)}))
    if not round1:
        return

    originals_path = root / "originals.json"
    originals = read(originals_path) if originals_path.exists() else {}
    missing = {k: v for k, v in round1.items() if k not in originals}
    if missing:
        originals.update(record_originals(args, root / f"_record_{len(originals)}", missing))
        write(originals_path, originals)
    if args.mode == "record":
        for kernel, record in round1.items():
            feedback = make_feedback(record, record["plan_llm_raw"], 1)
            try:
                tokens = estimate_tokens(next_feedback_request(originals[kernel], feedback, 2))
            except BudgetExceeded as exc:
                tokens = f"DEFERRED ({exc})"
            print(json.dumps({"kernel": kernel, "original_tokens": estimate_tokens(originals[kernel]), "round2_tokens": tokens}))
        return

    client = None
    if args.mode == "run":
        from uatu.llm_clients import make_llm_client
        client = make_llm_client(os.environ.get("LLM_PROVIDER", "openai"), ollama_host=os.environ.get("EMBED_HOST", "http://127.0.0.1:11434"))
    jobs = []
    for kernel, record in round1.items():
        folder = root / rid(kernel)
        orphans = [n for n in (2, 3) if (folder / f"round_{n}" / "reservation.json").exists() and not (folder / f"round_{n}" / "response.json").exists()]
        if orphans and args.mode == "run":
            print(json.dumps({"held_task": kernel, "orphaned_rounds": orphans}), flush=True)
            continue
        jobs.append((kernel, originals[kernel], record))
    with ThreadPoolExecutor(max_workers=args.lanes) as pool:
        results = list(pool.map(lambda j: run_task(args, j[0], j[1], j[2], root, args.mode, client), jobs))
    with open(root / "results.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(json.dumps({"tasks": len(results), "recovered": sum(r["recovered"] for r in results)}, indent=1))


if __name__ == "__main__":
    main()
