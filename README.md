# Uatu

Code for our ICFPT 2026 paper, *Uatu: Uncertainty-Guided Agentic HLS Optimization with Hierarchical
Function-Aware Knowledge Graphs*.

Uatu takes a C/C++ kernel and its baseline Vitis HLS report, and asks an LLM to choose pragmas for
it. Three things keep the LLM on track:

- **A pragma-slot space built from the code.** We parse the kernel with tree-sitter, line the loops
  and arrays up with the baseline synthesis diagnostics, and turn them into typed slots with legal
  parameter ranges. The model fills slots instead of writing free-form pragmas. No per-kernel
  annotation is needed.
- **A hierarchical knowledge graph of past designs.** Previously synthesized design points are
  stored as program entities (L1), the directives applied to them and what came out of synthesis
  (L2), and similarity links across designs (L3). For a new kernel we retrieve whole designs
  (BM25 + dense, fused with RRF) and individual loop nests that look structurally like the
  target's loops.
- **A synthesis-risk estimate and feedback.** A score computed from the source alone flags
  candidates that are likely to time out or be rejected. Candidates that fail are retried with the
  tool's messages in the prompt.

Every candidate is validated, written into the source, and synthesized with Vitis HLS.

## Setup

You need:

- Python 3.9 or newer
- AMD Vitis HLS (we used 2024.2)
- An [Ollama](https://ollama.com) server for embeddings (we used `qwen3-embedding:4b-q8_0`)
- An LLM: either an OpenAI-compatible endpoint, or a model served by Ollama

```bash
pip install -r requirements.txt
ollama pull qwen3-embedding:4b-q8_0
```

## Quick start

`examples/` has five small PolyBench kernels (atax, bicg, gemm, gesummv, k2mm), each with a
baseline report and one optimized design point. It is enough to try every step. Run the commands
from the repository root, since the example files use relative paths.

**1. Build the knowledge base.** This takes about a minute on the example data.

```bash
# text index: code-aware chunks, BM25, dense embeddings
python -m uatu.build_index --corpus examples/corpus.jsonl --outdir out/index \
    --embed_model qwen3-embedding:4b-q8_0

# knowledge graph and the loop-nest units used by Uatu
python scripts/build_graph.py --corpus examples/corpus.jsonl \
    --manifest examples/dsepoints.jsonl --tasks examples/tasks --out out/kg
```

**2. Look at the prompts.** Nothing is sent to an LLM and nothing is synthesized, so this is free.

```bash
export UATU_INDEX=out/index UATU_GRAPH=out/kg/graph
export VITIS_ROOT=/path/to/Vitis_HLS/2024.2

UATU_ENTRY="python3 scripts/preview_prompts.py" \
    scripts/run_uatu.sh uatu examples/tasks.jsonl out/preview
```

**3. Run it.** One LLM call and one Vitis HLS run per task.

```bash
export OPENAI_API_KEY=...       # or: export LLM_PROVIDER=ollama LLM_MODEL=<your model>

scripts/run_uatu.sh uatu examples/tasks.jsonl out/uatu
```

Results go to `out/uatu/results/uatu.jsonl`, one row per task, with the prompt, the raw model
output, the validated slot fills, the synthesis metrics and the speedup over the baseline. Each
candidate's Vitis run directory is under `out/uatu/work/`.

A kernel never retrieves its own design points, so with five kernels each task sees evidence from
the other four. Don't expect the paper's numbers from a knowledge base this small.

The full benchmark (112 kernels and their design points) is not in this repository yet. We plan to
release it separately.

## Methods

The first argument of `run_uatu.sh` picks the method. These are the rows of the main table in the
paper, except the vanilla LLM baseline (it has no slot space and is not part of this code).

| Method | What the model sees |
|---|---|
| `structured` | the slot space only, no retrieved evidence |
| `sparse`, `dense`, `hybrid` | slot space + text chunks retrieved with BM25, dense embeddings, or both (RRF) |
| `kg` | slot space + designs retrieved over the knowledge graph |
| `kg_slot` | text chunks (RRF), with slots refined using L1 structure: resolved trip counts, performance-critical loops, bounded unroll ranges |
| `uatu` | `kg_slot` plus loop-nest subgraphs retrieved from L2 |

## Risk estimation and feedback

```bash
# risk score per candidate, with the threshold calibrated under a false-positive cap
scripts/risk_report.py --results out/uatu/results/uatu.jsonl \
    --tasks examples/tasks.jsonl --out out/risk.json

# two rounds of feedback for the tasks that ended without a valid candidate
scripts/run_feedback.py run --method uatu --tasks examples/tasks.jsonl \
    --results out/uatu/results/uatu.jsonl --out out/feedback
```

`run_feedback.py record` and `run_feedback.py dryrun` take the same arguments and only build the
requests, without calling the model.

## Using your own designs

The pipeline reads three files. The ones in `examples/` are the best reference for the exact
fields.

- **Task list** (`tasks.jsonl`): one kernel per line, with `kernel_id`, `top_func`, the source
  directory (`kernel_dir`), the synthesis script (`dataset_tcl`), the baseline csynth report
  (`baseline_rpt`), and the target part and clock (`target_environment`).
- **Design-point corpus** (`corpus.jsonl`): one document per historical design point. It holds the
  directives that were applied, the QoR before and after, and a `text` field with the report facts
  and the design's source files.
- **Design-point manifest** (`dsepoints.jsonl`): one row per design point, pointing to its reports
  and sources.

Task directories look like `<tasks>/<kernel id>/baseline/{source/, report/, driver.tcl}`.
`uatu/build_kb_corpus.py` is what we used to turn raw DSE runs into corpus documents.

## Citation

```bibtex
@INPROCEEDINGS{yang2026uatu,
  author={Yang, Hao and Wu, Nan},
  booktitle={2026 International Conference on Field Programmable Technology (ICFPT)},
  title={Uatu: Uncertainty-Guided Agentic HLS Optimization with Hierarchical Function-Aware Knowledge Graphs},
  year={2026}
}
```

## License

The code is released under the MIT License (see `LICENSE`). The example kernels in `examples/` are
adapted from PolyBench/C and keep the PolyBench license.
