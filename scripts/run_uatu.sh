#!/usr/bin/env bash
# Run one method on a task list: retrieval -> one LLM generation -> pragma insertion -> Vitis HLS.
#
#   scripts/run_uatu.sh <method> <tasks.jsonl> <out dir> [extra uatu.run_grid args]
#
# Methods (all share the automatically constructed pragma-slot space):
#   structured  no retrieval
#   sparse      text-chunk RAG, BM25
#   dense       text-chunk RAG, dense embeddings
#   hybrid      text-chunk RAG, sparse + dense fused by RRF
#   kg          KG RAG: design-level retrieval ranked over the evidence graph
#   kg_slot     hybrid + pragma slots refined by the graph's L1 program structure
#               (resolved trip counts, performance-critical loops, bounded unroll ranges)
#   uatu        kg_slot + retrieval over historical loop-nest subgraphs (Nest-KG RAG)
#
# Environment:
#   UATU_INDEX    retrieval index built by `python -m uatu.build_index`          (required)
#   UATU_GRAPH    evidence graph built by scripts/build_graph.py (.../graph)     (kg, kg_slot, uatu)
#   VITIS_ROOT    Vitis HLS installation root                                    (required)
#   LLM_PROVIDER  openai | ollama (default openai); LLM_MODEL the generator model
#   EMBED_MODEL   Ollama embedding model (default qwen3-embedding:4b-q8_0); EMBED_HOST its server
#   (The retrieval label echoed in the prompt is "hybrid_rrf" for sparse / dense / hybrid alike, as in
#   the paper runs, so those prompts differ only in the retrieved evidence.)
#   KB_LABEL, STRATEGY_VERSION, SEED_NAMESPACE
#                 opaque run labels.  The knowledge-base label is echoed in the planner prompt and the
#                 seed namespace derives the sampling seed, so the defaults are the values of the
#                 paper runs (changing them changes the prompt bytes / seeds, not the method).
#   UATU_ENTRY    alternative entry point (scripts/preview_prompts.py builds prompts without any
#                 LLM call or synthesis; scripts/feedback_entry.py is used by run_feedback.py)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
METHOD="${1:?method}"; TASKS="${2:?tasks jsonl}"; OUT="${3:?output dir}"; shift 3
INDEX="${UATU_INDEX:?set UATU_INDEX to the retrieval index directory}"
VITIS="${VITIS_ROOT:?set VITIS_ROOT to the Vitis HLS installation}"
GRAPH="${UATU_GRAPH:-}"
PROVIDER="${LLM_PROVIDER:-openai}"; MODEL="${LLM_MODEL:-gpt-5.6-sol}"
EMBED="${EMBED_MODEL:-qwen3-embedding:4b-q8_0}"; HOST="${EMBED_HOST:-http://127.0.0.1:11434}"

need_graph() { [[ -n "$GRAPH" && -d "$GRAPH" ]] || { echo "method $METHOD needs UATU_GRAPH" >&2; exit 2; }; }
EVIDENCE=default
case "$METHOD" in
  structured) R=(--retrieval_modes hybrid_rrf --prompt_retrieval_label hybrid_rrf); EVIDENCE=none ;;
  sparse)     R=(--retrieval_modes sparse --prompt_retrieval_label hybrid_rrf) ;;
  dense)      R=(--retrieval_modes dense --prompt_retrieval_label hybrid_rrf) ;;
  hybrid)     R=(--retrieval_modes hybrid_rrf --prompt_retrieval_label hybrid_rrf) ;;
  kg)         need_graph
              R=(--retrieval_modes graph_parent_retrieval --graph_retrieval_mode graph_parent_retrieval
                 --prompt_retrieval_label graph_parent_retrieval --graph_retrieval_kg_dir "$GRAPH" --graph_parent_topk 3) ;;
  kg_slot)    need_graph
              R=(--retrieval_modes hybrid_rrf --prompt_retrieval_label hybrid_rrf --kg_surface_dir "$GRAPH" --kg_relax_heavy_loops) ;;
  uatu)       need_graph
              R=(--retrieval_modes hybrid_rrf --prompt_retrieval_label hybrid_rrf --kg_surface_dir "$GRAPH" --kg_relax_heavy_loops
                 --kg_nest_retrieval coverage) ;;
  *) echo "unknown method: $METHOD" >&2; exit 2 ;;
esac
if [[ "$PROVIDER" == "openai" ]]; then LLM=(--llm_provider openai --openai_llm "$MODEL"); export OPENAI_REASONING_EFFORT="${OPENAI_REASONING_EFFORT:-none}"
else LLM=(--llm_provider ollama --ollama_llm "$MODEL"); fi

mkdir -p "$OUT/results" "$OUT/work"
cd "$ROOT"
read -r -a ENTRY <<< "${UATU_ENTRY:-python3 -m uatu.run_grid}"
"${ENTRY[@]}" \
  --tasks "$TASKS" --kb_index "$INDEX" --kb_label "${KB_LABEL:-paper_clean112_s1_direct_topk_v1}" \
  --out "$OUT/results/$METHOD.jsonl" --work_root "$OUT/work" \
  "${LLM[@]}" --embed_provider ollama --ollama_host "$HOST" --ollama_embed "$EMBED" \
  --vitis_root "$VITIS" \
  --topk 3 --alpha 0.7 --max_context_chars 1000000000 \
  --timeout_s "${TIMEOUT_S:-600}" --verification_mode "${VERIFICATION_MODE:-synth_only}" \
  "${R[@]}" --rag_evidence_policy "$EVIDENCE" \
  --retrieval_corpus_split "${CORPUS_SPLIT:-all}" \
  --bestof_temp 0.2 --baseline_mode minimal_pragmas \
  --strategy_version "${STRATEGY_VERSION:-kg10_v1}" --sampling_seed_namespace "${SEED_NAMESPACE:-paper_clean112_s1_contract_v3}" \
  --validate_mode loose \
  --unroll_max_factor 16 --partition_max_factor 8 \
  --dp_max_files 24 --dp_max_slots 48 --max_total_pragmas 20 --llm_num_predict 2048 \
  --resume "$@"
