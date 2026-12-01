# Example data

Five PolyBench kernels (atax, bicg, gemm, gesummv, k2mm) in the layout the pipeline expects.

- `tasks.jsonl`: the task list
- `tasks/polybench/<kernel>/baseline/`: sources, synthesis script, and the baseline Vitis HLS
  2024.2 report and log (target `xczu9eg-ffvb1156-2-i`, 10 ns clock)
- `corpus.jsonl`: one optimized design point per kernel, as a knowledge-base document
- `dsepoints.jsonl`: the manifest rows for those design points

Paths inside the files are relative to the repository root. A few fields that pointed to files we
do not ship (raw DSE run directories) were replaced with `removed/<file name>`; the pipeline does
not read them.

The kernels are HLS adaptations of [PolyBench/C](https://sourceforge.net/projects/polybench/) and
remain under the PolyBench license.
