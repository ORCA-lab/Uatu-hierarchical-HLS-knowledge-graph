#!/usr/bin/env python3
"""Build the hierarchical evidence graph (L1 program entities, L2 directives and outcomes, L3 similarity)
and the retrieval artifacts derived from it.

Inputs
  --corpus    canonical design-point corpus (jsonl).  Every document embeds its design-point source
              files (``## DSE_SOURCE_FILE:<name>`` sections); they are written out and checked against
              the recorded pragma line numbers.
  --manifest  design-point manifest (jsonl), one row per historical design point.
  --tasks     task tree: <tasks>/<kernel id>/baseline/{source/,report/,driver.tcl}.

Stages (all written into --out/graph)
  1. program / run / slot / similarity layers                         (kg_build.py)
  2. design-level retrieval index (sparse + dense) and structure index (kg_retrieval.py, kg_structure.py)
  3. aligned evidence store                                           (kg_aligned.py)
  4. loop-nest units, one per (design point, loop nest)               (kg_nest.py)

    python3 scripts/build_graph.py --corpus corpus.jsonl --manifest dsepoints.jsonl --tasks tasks/ --out kg/
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402

from uatu.kg_aligned import build_aligned_evidence_store  # noqa: E402
from uatu.kg_build import (  # noqa: E402
    audit_evidence_graph,
    build_evidence_graph,
)
from uatu.kg_nest import build_nest_units  # noqa: E402
from uatu.kg_retrieval import build_kg_parent_retrieval_artifacts  # noqa: E402
from uatu.ollama_client import OllamaClient  # noqa: E402

_SECTION = re.compile(r"^## ([A-Z_]+)(?::(.*))?$", re.MULTILINE)
_SOURCE_PRAGMA = re.compile(r"^(?P<file>.+?):(?P<line>\d+):\s*(?P<body>#\s*pragma\s+HLS\s+.+?)\s*$", re.IGNORECASE)


def embedded_sources(text: str) -> dict:
    sections = list(_SECTION.finditer(text))
    files = {}
    for i, match in enumerate(sections):
        if match.group(1) != "DSE_SOURCE_FILE":
            continue
        end = sections[i + 1].start() if i + 1 < len(sections) else len(text)
        body = text[match.end():end]
        files[match.group(2).strip()] = body[1:] if body.startswith("\n") else body  # blank line after the header
    return files


def materialize(docs, root: Path) -> dict:
    """Write each design point's source files; verify every source pragma sits on its recorded line."""
    checked = mismatched = 0
    dirs = {}
    for doc in docs:
        target = root / doc["kernel_id"] / doc["dsepoint_id"]
        files = embedded_sources(doc["text"])
        for name, body in files.items():
            path = target / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(body.lstrip("\n") if not body.strip() else body, encoding="utf-8")
        for raw in doc["historical_directives"]:
            match = _SOURCE_PRAGMA.match(str(raw).strip())
            if not match:
                continue
            checked += 1
            names = [n for n in files if n == match.group("file") or Path(n).name == Path(match.group("file")).name]
            lines = files[names[0]].split("\n") if names else []
            line = int(match.group("line"))
            same = line <= len(lines) and " ".join(lines[line - 1].split()) == " ".join(match.group("body").split())
            mismatched += not same
        dirs[doc["parent_dsepoint_id"]] = target
    if mismatched:
        raise ValueError(f"{mismatched}/{checked} source pragmas are not on their recorded line")
    print(f"materialized {len(dirs)} design points; {checked} source pragma lines verified")
    return dirs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--embed-model", default="qwen3-embedding:4b-q8_0")
    parser.add_argument("--ollama-host", default="http://127.0.0.1:11434")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    work = args.out
    work.mkdir(parents=True, exist_ok=True)

    docs = [json.loads(line) for line in open(args.corpus, encoding="utf-8") if line.strip()]
    sources = work / "dse_sources"
    source_dirs = materialize(docs, sources)

    rows = []
    for line in open(args.manifest, encoding="utf-8"):
        if not line.strip():
            continue
        row = json.loads(line)
        kernel = row["kernel_id"]
        baseline = args.tasks / kernel / "baseline"
        report = baseline / "report" / Path(row["evidence"]["baseline_report"]).name
        if not ((baseline / "source").is_dir() and report.is_file()):
            raise FileNotFoundError(f"baseline source or report missing for {kernel}")
        row["evidence"]["baseline_source"] = str(baseline / "source")
        row["evidence"]["baseline_report"] = str(report)
        row["evidence"]["dse_source"] = str(source_dirs[f"dsepoint::{kernel}::{row['dsepoint_id']}"])
        row["runner"]["dataset_tcl"] = str(baseline / "driver.tcl")
        row["runner"]["kernel_dir"] = str(baseline / "source")
        rows.append(row)
    manifest = work / "manifest_local.jsonl"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    n_tasks, n_points = len({r["kernel_id"] for r in rows}), len(rows)

    graph = work / "graph"
    result = build_evidence_graph(
        manifest_path=manifest,
        canonical_corpus_path=args.corpus,
        out_dir=graph,
        expected_task_count=n_tasks,
        expected_dsepoint_count=n_points,
        positive_only=False,
    )
    audit = audit_evidence_graph(kg_dir=graph, expected_task_count=n_tasks, expected_dsepoint_count=n_points)
    (work / "BUILD_REPORT.json").write_text(json.dumps({"build": result, "audit": audit}, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"build": result, "audit": {k: audit[k] for k in ("pass", "alignment_rate", "unbound_historical_directive_count", "historical_slot_count")}}, indent=2, sort_keys=True))
    if not audit["pass"]:
        return 2

    stats = build_kg_parent_retrieval_artifacts(
        graph,
        embed_client=OllamaClient(host=args.ollama_host),
        embed_model=args.embed_model,
        batch_size=args.batch_size,
    )
    print(stats)

    index = joblib.load(graph / "kg_structure_index.joblib")
    store = build_aligned_evidence_store(graph, args.corpus, sources, args.tasks, index)
    joblib.dump(store, graph / "kg_aligned_evidence.joblib")
    units = build_nest_units(store, index)
    joblib.dump(units, graph / "kg_nest_units.joblib")
    print(json.dumps({
        "design_points": len(store["design_points"]),
        "nest_units": len(units["units"]),
        "nest_roots_with_units": len(units["by_root"]),
        "design_points_with_units": len({u["design_point"] for u in units["units"].values()}),
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
