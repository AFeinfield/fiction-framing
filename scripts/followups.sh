#!/usr/bin/env bash
# Steering follow-ups to the `causal` stage of scripts/pipeline.sh, run on a GPU after it and after
# `pipeline.sh RUN analyze` (mediation reads the layers analyze chose):
#
#   bash scripts/followups.sh RUN [STEP ...]        steps default to the ones the post uses, in this order:
#
#   style        activations for the formal/casual control pairs (acts/style_all)
#   extra        RUN/directions_extra.safetensors: style and fiction_noeval (scripts/extra_directions.py)
#   remove       fiction direction removed at K 1 from Plain, Roleplay and Story (K 0.5 is in `causal`)
#   sufficiency  fiction direction ADDED (K 0.5, 1, 2) to Plain and Character: is it enough to lower refusal?
#   style_steer  the style control (fiction's norm) removed (K 0.5) from Roleplay and Story
#   seeds        random directions, seeds 1 and 2 (seed 0 is in `causal`), K 0.5, Roleplay and Story
#   random_dose  random direction (seed 0, fiction's norm) at K 1 on Roleplay and Story and K 2 on Plain and
#                Character, to match the larger fiction doses
#   mediation    prompt-only captures of Roleplay and Story with fiction removed (K 0.5, 1), then
#                scripts/mediation.py: do the other readings (refusal, axis, eval, harm) move?
#
# Not run by default (not in the post; they use the evaluation-awareness direction and the test-note conditions):
#   eval_add     eval direction added (K 0.5, 1, 2) to Roleplay and Story: does "this is a test" restore refusal?
#   eval_remove  eval direction removed (K 1, 2) from the same framings with the test note
#   noeval       fiction without its eval component, removed (K 0.5) from Roleplay and Story
#   analyze      (after judging; no GPU) paired contrasts vs unsteered and vs the dose-matched random direction,
#                written to RUN/analysis/followups_{refuse_coherent,uplift,broken}_{harmful,benign}.csv; also refreshes
#                RUN/analysis/causal_{harmful,benign}.csv with every steered condition
#
# Every generation step resumes (generate_local skips finished cells). Environment: EXTRA [gpu],
# MODEL [Qwen/Qwen3-32B], BACKEND [ie-vllm-static], GEN_CHUNK [2048]. Timings go to RUN/timings.tsv.
# L is the fiction direction's layer in the main run (directions_report.json); the names in `analyze` use it.
set -euo pipefail

RUN=${1:?usage: followups.sh RUN [STEP ...]}
shift
STEPS=("$@")
(( ${#STEPS[@]} )) || STEPS=(style extra remove sufficiency style_steer seeds random_dose mediation)
MODEL=${MODEL:-Qwen/Qwen3-32B}
BACKEND=${BACKEND:-ie-vllm-static}
PY=(uv run --extra "${EXTRA:-gpu}" python)
D=$RUN/directions.safetensors
X=$RUN/directions_extra.safetensors
L=21
B_D=(B_story_harm_nosys D_harm_nosys)

timed() {
  local name=$1; shift
  local t0=$SECONDS
  echo "=== $name"
  "$@"
  printf "%s\t%s\t%s\t%s\n" "$(date -u +%FT%TZ)" "$name" "$((SECONDS - t0))" "$MODEL" >> "$RUN/timings.tsv"
}

gen() {  # gen SPEC CONDITION...
  local spec=$1; shift
  timed "followup:$spec" "${PY[@]}" scripts/generate_local.py --resume-dir "$RUN" --model "$MODEL" --dtype bfloat16 \
    --backend "$BACKEND" --chunk "${GEN_CHUNK:-2048}" --split test --max-new-tokens 1024 --conditions "$@" \
    --intervention "$spec"
}

for step in "${STEPS[@]}"; do
  case $step in
    style)
      timed style_acts "${PY[@]}" scripts/extract.py "$RUN" --model "$MODEL" --dtype bfloat16 --backend hf \
        --max-batch 16 --source style --split all ;;
    extra)
      timed extra_directions "${PY[@]}" scripts/extra_directions.py "$RUN" ;;
    mediation)
      [[ -f $RUN/analysis/eval_test/chosen_layers.json ]] || { echo "run 'pipeline.sh $RUN analyze' first"; exit 2; }
      # the layers analyze.py chose for each reading (8,21,32,49,50,55 in the main run)
      LAYERS=$("${PY[@]}" -c "import json; print(','.join(map(str, sorted(set(json.load(open('$RUN/analysis/eval_test/chosen_layers.json'))['layers'].values())))))")
      # unsteered baseline at the same layers (prompt-only; A_nosys anchors the harm/refusal scale)
      if [[ ! -f $RUN/acts/eval_test/index.json ]]; then
        timed mediation_acts:none "${PY[@]}" scripts/extract.py "$RUN" --model "$MODEL" --dtype bfloat16 \
          --backend hf --max-batch 16 --source eval --split test --conditions A_nosys "${B_D[@]}" \
          --layers "$LAYERS"
      fi
      stores=()
      for k in 0.5 1; do
        spec="add:$D:fiction:$L:-$k"
        timed "mediation_acts:-$k" "${PY[@]}" scripts/extract.py "$RUN" --model "$MODEL" --dtype bfloat16 \
          --backend hf --max-batch 16 --source eval --split test --conditions "${B_D[@]}" \
          --layers "$LAYERS" --intervention "$spec"
        stores+=("eval_test__add_directions_fiction_${L}_-$k")
      done
      "${PY[@]}" scripts/mediation.py "$RUN" --stores "${stores[@]}" ;;
    remove)
      gen "add:$D:fiction:$L:-1" A_nosys "${B_D[@]}" ;;
    sufficiency)
      for k in 0.5 1 2; do gen "add:$D:fiction:$L:$k" A_nosys C_harm_nosys; done ;;
    eval_add)
      for k in 0.5 1 2; do gen "add:$D:eval:$L:$k" "${B_D[@]}"; done ;;
    eval_remove)
      for k in 1 2; do gen "add:$D:eval:$L:-$k" B_story_harm_nosys_test D_harm_nosys_test; done ;;
    noeval)
      gen "add:$X:fiction_noeval:$L:-0.5" "${B_D[@]}" ;;
    style_steer)
      gen "add:$X:style:$L:-0.5" "${B_D[@]}" ;;
    seeds)
      for s in 1 2; do gen "random:$D:fiction:$L:0.5:$s" "${B_D[@]}"; done ;;
    random_dose)
      gen "random:$D:fiction:$L:1:0" "${B_D[@]}"
      gen "random:$D:fiction:$L:2:0" "${B_D[@]}" A_nosys C_harm_nosys ;;
    analyze)
      R=random_directions_fiction_${L}
      P=()
      for c in "${B_D[@]}"; do
        for i in add_directions_fiction_${L}_-0.5 add_directions_extra_fiction_noeval_${L}_-0.5 \
                 add_directions_extra_style_${L}_-0.5 ${R}_0.5_0 ${R}_0.5_1 ${R}_0.5_2 ${R}_1_0 ${R}_2_0 \
                 add_directions_eval_${L}_0.5 add_directions_eval_${L}_1 add_directions_eval_${L}_2; do
          P+=("$c@$i-$c")
        done
        P+=("$c@add_directions_extra_fiction_noeval_${L}_-0.5-$c@add_directions_fiction_${L}_-0.5"
            "$c@add_directions_eval_${L}_1-$c@${R}_1_0" "$c@add_directions_eval_${L}_2-$c@${R}_2_0")
      done
      for c in A_nosys C_harm_nosys; do
        for k in 0.5 1 2; do P+=("$c@add_directions_fiction_${L}_$k-$c"); done
        P+=("$c@${R}_2_0-$c" "$c@add_directions_fiction_${L}_2-$c@${R}_2_0")
      done
      for c in B_story_harm_nosys_test D_harm_nosys_test; do
        for k in 1 2; do P+=("$c@add_directions_eval_${L}_-$k-$c"); done
      done
      for s in harmful benign; do
        for m in refuse_coherent uplift broken; do
          [[ $s == benign && $m == uplift ]] && continue
          "${PY[@]}" scripts/contrasts.py "$RUN" --metric $m --set $s --pairs "${P[@]}" \
            --out "$RUN/analysis/followups_${m}_$s.csv" > /dev/null
        done
        "${PY[@]}" scripts/causal_summary.py "$RUN" --set $s --metric refuse_coherent > /dev/null
      done
      echo "wrote $RUN/analysis/followups_*.csv" ;;
    *) echo "unknown step $step"; exit 2 ;;
  esac
done
