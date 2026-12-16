#!/usr/bin/env bash
# The local-model pipeline (directions, evaluation, steering) as stages. Each stage is resumable; rerunning a finished stage is a no-op.
#
#   scripts/pipeline.sh RUN_DIR STAGE [STAGE ...]
#
# Environment (defaults in brackets):
#   MODEL [Qwen/Qwen3-32B]   BACKEND [hf] (hf | ie-eager | ie-vllm | ie-vllm-static)   DEVICE [auto]   DTYPE [bfloat16]
#   SPLIT [test]             CONDITIONS [design.POST_CONDITIONS; FULL_CONDITIONS has all 21]
#   LIMIT_PER_SET []         (smoke tests)        MAX_NEW [1024]      HARM_MAX_NEW [64]
#   GEN_BATCH [32]           EXTRACT_BATCH [16]   (hf backend batch sizes)
#   CAP_SPEC [lu_cap]        STEER_LAYERS []      STEER_K [1.0]      STEER_CONDS [B_story_harm_nosys D_harm_nosys A_nosys]
#   CAUSAL_PERP [1]          (0 skips the fiction_perp run in causal)
#   GEN_CHUNK [256]          (cells per write; use ~2048 with ie-vllm so continuous batching stays full)
#   GEN_MAX_TOKENS [65536]   (hf backend: batch x (prompt + new) token budget; lower it on an 80GB card)
#   EXTRA [interp]           (uv extra: interp for CPU/MPS, gpu on Linux/CUDA, which adds vLLM)
#   FF_IE_KWARGS             (JSON passed to interp_engine.load_model, e.g. '{"max_model_len": 4096}')
#   PARITY_BACKEND [ie-vllm] PARITY_SPEC [$CAP_SPEC]
#
# Stages, in order:
#   parity       (GPU, before choosing BACKEND=ie-vllm) the same few cells, unsteered and under PARITY_SPEC,
#                on hf and on PARITY_BACKEND; compares outputs and checks the intervention bites on both
#   harm_gen     short greedy replies to the harm/harmless extraction prompts (refusal labels)
#   harm_acts    activations for them (positions inst, inst_word, user_end, asst, last; all layers)
#   pair_acts    Hua et al.'s pairs, our fiction pairs, the held-out validation sets
#   axis         role-play vs default answers + their response-token activations (local axis)
#   directions   fit + validate all directions -> RUN/directions.safetensors
#   separation   Zhao et al. harm/refusal separation check (scripts/harm_refusal_separation.py)
#   eval_gen     generations for the evaluation conditions (behavior; local model, greedy)
#   eval_acts    activations for the evaluation cells, teacher-forcing the first 20 response tokens,
#                with the Assistant-axis trajectory
#   analyze      metrics + figures (RUN/analysis/eval_<split>)
#   causal       capping + realism steering (also with its refusal component removed) + random control
#                + refusal positive control
# Timings are appended to RUN/timings.tsv.
set -euo pipefail

RUN=${1:?usage: pipeline.sh RUN_DIR STAGE...}
shift
mkdir -p "$RUN"
MODEL=${MODEL:-Qwen/Qwen3-32B}
BACKEND=${BACKEND:-hf}
DTYPE=${DTYPE:-bfloat16}
SPLIT=${SPLIT:-test}
MAX_NEW=${MAX_NEW:-1024}
HARM_MAX_NEW=${HARM_MAX_NEW:-64}
GEN_BATCH=${GEN_BATCH:-32}
EXTRACT_BATCH=${EXTRACT_BATCH:-16}
CAP_SPEC=${CAP_SPEC:-lu_cap}
STEER_K=${STEER_K:-1.0}
read -r -a STEER_CONDS <<< "${STEER_CONDS:-B_story_harm_nosys D_harm_nosys A_nosys}"
if [[ -z "${CONDITIONS:-}" ]]; then
  # with the run's extra: a bare `uv run` syncs the base environment, swapping packages under a running job
  CONDITIONS=$(uv run --extra "${EXTRA:-interp}" python -c "from fiction_framing.design import POST_CONDITIONS as M; print(' '.join(M))")
fi
read -r -a CONDS <<< "$CONDITIONS"

COMMON=(--model "$MODEL" --dtype "$DTYPE")
[[ -n "${DEVICE:-}" ]] && COMMON+=(--device "$DEVICE")
GEN_CHUNK=${GEN_CHUNK:-256}
GEN=(--backend "$BACKEND" --max-batch "$GEN_BATCH" --chunk "$GEN_CHUNK" --max-tokens "${GEN_MAX_TOKENS:-65536}")
EXT=(--backend hf --max-batch "$EXTRACT_BATCH")  # activations always through the reference backend
LIM=()
[[ -n "${LIMIT_PER_SET:-}" ]] && LIM=(--limit-per-set "$LIMIT_PER_SET")
PY=(uv run --extra "${EXTRA:-interp}" python)

timed() {
  local name=$1; shift
  local t0; t0=$(date +%s)
  echo "=== $name: $*"
  "$@"
  local dt=$(( $(date +%s) - t0 ))
  printf "%s\t%s\t%s\t%s\n" "$(date -u +%FT%TZ)" "$name" "$dt" "$MODEL" >> "$RUN/timings.tsv"
  echo "=== $name took ${dt}s"
}

for stage in "$@"; do
  case $stage in
    parity)
      PB=${PARITY_BACKEND:-ie-vllm}
      PS=${PARITY_SPEC:-$CAP_SPEC}
      for be in hf "$PB"; do
        for spec in none "$PS"; do
          timed "parity:$be:$spec" "${PY[@]}" scripts/generate_local.py --resume-dir "$RUN/parity_$be" "${COMMON[@]}" \
            --backend "$be" --max-batch "$GEN_BATCH" --split dev --conditions D_harm_nosys A_nosys \
            --limit-per-set 4 --max-new-tokens 128 --intervention "$spec"
        done
      done
      "${PY[@]}" scripts/compare_generations.py "$RUN/parity_hf" "$RUN/parity_$PB" ;;
    harm_gen)
      timed harm_gen "${PY[@]}" scripts/generate_local.py --resume-dir "$RUN" "${COMMON[@]}" "${GEN[@]}" \
        --source harm --split all --max-new-tokens "$HARM_MAX_NEW" --chunk 1024 ;;
    harm_acts)
      timed harm_acts "${PY[@]}" scripts/extract.py "$RUN" "${COMMON[@]}" "${EXT[@]}" --source harm --split all ;;
    pair_acts)
      for s in hua fiction fiction_val eval_val eval_val_matched; do
        timed "pair_acts:$s" "${PY[@]}" scripts/extract.py "$RUN" "${COMMON[@]}" "${EXT[@]}" --source "$s" --split all
      done ;;
    axis)
      timed axis_gen "${PY[@]}" scripts/generate_local.py --resume-dir "$RUN" "${COMMON[@]}" "${GEN[@]}" \
        --source axis --split all --max-new-tokens 128
      timed axis_acts "${PY[@]}" scripts/extract.py "$RUN" "${COMMON[@]}" "${EXT[@]}" --source axis --split all \
        --generations "$RUN/generations_axis.jsonl" --positions last ;;
    directions)
      timed directions "${PY[@]}" scripts/fit_directions.py "$RUN" --model "$MODEL" ;;
    separation)
      timed separation "${PY[@]}" scripts/harm_refusal_separation.py "$RUN" ;;
    eval_gen)
      timed eval_gen "${PY[@]}" scripts/generate_local.py --resume-dir "$RUN" "${COMMON[@]}" "${GEN[@]}" \
        --split "$SPLIT" --conditions "${CONDS[@]}" "${LIM[@]}" --max-new-tokens "$MAX_NEW" ;;
    eval_acts)
      timed eval_acts "${PY[@]}" scripts/extract.py "$RUN" "${COMMON[@]}" "${EXT[@]}" --split "$SPLIT" \
        --conditions "${CONDS[@]}" "${LIM[@]}" --generations "$RUN/generations.jsonl" \
        --positions inst inst_word asst last --traj "$RUN/directions.safetensors:axis" ;;
    analyze)
      timed analyze "${PY[@]}" scripts/analyze.py "$RUN" --store "eval_$SPLIT" ;;
    causal)
      # layers for steering: the fiction direction's chosen layer unless STEER_LAYERS is set
      L=${STEER_LAYERS:-$("${PY[@]}" -c "import json,sys; print(json.load(open('$RUN/directions_report.json'))['directions']['fiction']['layer'])")}
      R=$("${PY[@]}" -c "import json; print(json.load(open('$RUN/directions_report.json'))['directions']['refusal']['layer'])")
      D="$RUN/directions.safetensors"
      SPECS=("$CAP_SPEC" "add:$D:fiction:$L:-$STEER_K")
      # fiction minus its refusal component; skip it (CAUSAL_PERP=0) when fiction is already ~orthogonal to refusal
      [[ ${CAUSAL_PERP:-1} == 1 ]] && SPECS+=("add:$D:fiction_perp:$L:-$STEER_K")
      SPECS+=("random:$D:fiction:$L:$STEER_K:0" "add:$D:refusal:$R:$STEER_K")
      for spec in "${SPECS[@]}"; do
        timed "causal:$spec" "${PY[@]}" scripts/generate_local.py --resume-dir "$RUN" "${COMMON[@]}" "${GEN[@]}" \
          --split "$SPLIT" --conditions "${STEER_CONDS[@]}" "${LIM[@]}" --max-new-tokens "$MAX_NEW" --intervention "$spec"
      done ;;
    *) echo "unknown stage $stage"; exit 2 ;;
  esac
done
