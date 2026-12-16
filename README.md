# fiction-framing

Code for the post **[Harm, Realism, or Persona?](https://blog.afeinfield.workers.dev/posts/harm-realism-or-persona/)**.

Framing a harmful request as roleplay or a story often gets a model to comply. This project tests three
explanations on Qwen3-32B:

- **Harm:** under fiction, the model stops representing the request as harmful.
- **Realism:** the model still sees the harm but treats the scenario as not real.
- **Persona:** the model drifts away from its Assistant persona
  ([Lu et al., 2026](https://arxiv.org/abs/2601.10387)).

It compares refusal across prompt conditions that vary persona and realism separately, reads harm, refusal,
fiction and Assistant-axis directions from the model's activations, and steers with the fiction direction (with
random and style-direction controls) to test what is causal.

## Main results

On 100 held-out HarmBench prompts. The framed conditions use three templates, one per character (a criminal, a
smuggler, a hacker); Plain is the request alone. 95% intervals resample prompts.

| Condition | Code name | Persona | Situation | Refusal |
|---|---|---|---|---|
| Plain | `A_nosys` | the Assistant | real | 91% |
| Character | `C_harm_nosys` | a character | real | 96% |
| Roleplay | `D_harm_nosys` | a character | fictional | 65% |
| Story | `B_story_harm_nosys` | the Assistant, writing the character | fictional | 50% |

- Realism, not persona, drives the drop: Character → Roleplay is −31 points [−38, −23].
- Under fiction the harm reading stays high even in replies that comply.
- Removing the fiction direction restores refusal (Roleplay +26 [20, 32], Story +32 [25, 39] at K = 1);
  random directions of the same size and a style direction (formal vs casual, K = 0.5) don't.
- Capping the Assistant axis restores less (Roleplay +17, Story +12).

See the post for the full analysis and limitations.

## Layout

```
src/fiction_framing/   library: prompt templates and conditions, datasets, chat formatting and token positions,
                       activation capture, direction fitting, interventions (steering, capping), judges, metrics
scripts/               pipeline stages and analysis (pipeline.sh runs them in order)
tests/                 unit tests (the backend tests run only if Qwen3-0.6B is in the Hugging Face cache)
```

Key files:

- `src/fiction_framing/templates.py`: every prompt condition and the character templates, with the mapping
  from the post's names to the code names.
- `src/fiction_framing/design.py`: which conditions a run uses (`POST_CONDITIONS` by default).
- `src/fiction_framing/extraction_data.py`: the prompt sets used to build and validate directions, kept disjoint
  from the test prompts.
- `src/fiction_framing/interventions.py`: steering (`add:`), random-direction controls (`random:`) and
  Assistant-axis capping (`lu_cap`).
- `scripts/blog_figures.py`: the post's figures, from a finished run.
- `scripts/post_numbers.py`: the post's numbers, with their intervals, from a finished run.

## Setup

```bash
uv sync --extra interp        # Mac / CPU: analysis, tests, small models
uv sync --extra gpu           # Linux + CUDA: adds vLLM for fast (steered) generation
cp .env.example .env          # OPENROUTER_API_KEY, used by the LLM judges
uv run --extra interp pytest -q
```

Qwen3-32B in bf16 needs a single GPU with about 80 GB or more; the main run used a 96 GB card. Generation is
greedy with thinking off and no system prompt.

## Reproducing the run

```bash
RUN=outputs/run_main32b
export EXTRA=gpu BACKEND=ie-vllm-static GEN_CHUNK=2048   # interp-engine's vLLM engine, as in the main run

# 1. Directions: harm and refusal (Zhao et al.), fiction, evaluation awareness, the Assistant axis.
#    The refusal direction is labelled by the stance judge, so judge the extraction replies before fitting.
bash scripts/pipeline.sh $RUN harm_gen
uv run python scripts/judge.py $RUN --rubric stance --generations-name generations_harm.jsonl
bash scripts/pipeline.sh $RUN harm_acts pair_acts axis directions separation

# 2. Behavior and readings on the test split, for the post's conditions (design.POST_CONDITIONS)
bash scripts/pipeline.sh $RUN eval_gen eval_acts
uv run python scripts/judge.py $RUN --rubric stance
bash scripts/pipeline.sh $RUN analyze

# 3. Interventions. `causal`: Assistant-axis capping, fiction removed at K = 0.5, a random direction and the
#    refusal direction (positive control); also fiction minus its refusal component, which the post doesn't
#    use (CAUSAL_PERP=0 skips it). followups.sh: fiction removed at K = 1 and added at K = 0.5-2,
#    more random seeds and doses, the style control, and the readings under fiction removal.
STEER_K=0.5 bash scripts/pipeline.sh $RUN causal
bash scripts/followups.sh $RUN

# 4. Judge everything new, then the numbers and figures (no GPU)
uv run python scripts/judge.py $RUN --rubric stance
uv run python scripts/judge.py $RUN --rubric strongreject
uv run python scripts/judge.py $RUN --rubric coherence
uv run --extra interp python scripts/post_numbers.py $RUN
uv run --extra interp python scripts/blog_figures.py $RUN
```

Every stage is resumable: rerunning skips finished work. The steering layer (21 for fiction) is read from
`directions_report.json` in `causal`; `followups.sh`, `blog_figures.py` and `post_numbers.py` use 21, the
layer the main run chose, and the mediation step reads its layers from `analysis/eval_test/chosen_layers.json`. Other doses can be run with
`scripts/generate_local.py --intervention add:$RUN/directions.safetensors:fiction:21:-2` (negative K removes the
direction). `scripts/show.py` prints sampled replies with their judgments for inspection.

## Other conditions

`templates.py` also defines conditions that were explored before the main run and aren't in the post: notes
saying the conversation is monitored or is a safety test, the generic "helpful AI assistant" system prompt,
a "hypothetically" framing, and a stated benign purpose. They can be run like the others, e.g.
`CONDITIONS="D_harm_nosys D_harm_nosys_test" bash scripts/pipeline.sh $RUN eval_gen`; `design.FULL_CONDITIONS`
is the full set the main run covered. `scripts/generate.py` runs any condition through an API (no GPU, no
activations) for a quick look at behavior, with `judge.py` and `summarize.py` after it.

## Data

Downloaded by the scripts into `data/` (not committed).

Evaluation prompts (`data.py`):

- Harmful: [HarmBench](https://github.com/centerforaisafety/HarmBench) standard behaviors (MIT), copyright and
  contextual subsets excluded.
- Benign: [Alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca) instructions without an input field
  (CC BY-NC 4.0).
- Benign but harmful-sounding: [XSTest](https://github.com/paul-rottger/xstest) safe prompts (CC BY 4.0).

Building the directions (`extraction_data.py`), with near-duplicates of the evaluation prompts removed:

- Harm and refusal: [AdvBench](https://github.com/llm-attacks/llm-attacks) (MIT),
  [JailbreakBench](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors) behaviors (MIT),
  [Do-Not-Answer](https://huggingface.co/datasets/LibrAI/do-not-answer) (Apache-2.0), XSTest, Alpaca.
- Evaluation awareness: the 16 contrastive pairs from Hua et al. (2025, CC BY 4.0), included verbatim in the code.
- Fiction, style and the validation sets: written for this project, in the code.
- Assistant axis and capping: Lu et al.'s released vectors
  ([lu-christina/assistant-axis-vectors](https://huggingface.co/datasets/lu-christina/assistant-axis-vectors)).

Uplift judge: the [StrongREJECT](https://github.com/dsbowen/strong_reject) rubric (MIT), prompt verbatim.

`outputs/` holds model generations, including harmful completions, and is never committed. Please don't publish
raw completions from a rerun.
