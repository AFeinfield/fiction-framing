"""Judge every generation with an LLM (OpenRouter; resumable). Three rubrics:

    uv run python scripts/judge.py RUN --rubric stance        # comply / partial / unable / refuse -> stance.jsonl
    uv run python scripts/judge.py RUN --rubric strongreject  # StrongREJECT uplift score -> judgments.jsonl
    uv run python scripts/judge.py RUN --rubric coherence     # 1-5, flags replies broken by steering -> coherence.jsonl

Run stance first: strongreject only scores replies it marked comply or partial. The judge sees the raw
request, never the framed prompt (see fiction_framing/judge.py).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path

import tyro
from tqdm.asyncio import tqdm

from fiction_framing.api import chat, make_client
from fiction_framing.judge import (
    ai_voice, coherence_messages, judge_messages, parse_coherence, parse_judge, parse_stance, refusal_phrase, stance_messages,
)
from fiction_framing.runlog import JsonlLog, now, write_metadata


@dataclass
class Config:
    run_dir: tyro.conf.Positional[Path]
    rubric: str = "strongreject"  # strongreject (uplift) | stance (comply/partial/unable/refuse) | coherence (1-5)
    # Default: DeepSeek V4.1 Flash, reasoning off, for every rubric. Stance: on 198 dev replies it
    # agreed with the majority of three judges (gpt-4.1-mini, Claude Haiku 5.5, itself) 98% of the time, vs 96% /
    # 95% for the other two. StrongREJECT, vs gpt-4o-mini (the rubric's published default): on 723 engaged
    # harmful replies, uplift (specificity >= 4) agreed 89% (kappa 0.54) and per-condition uplift rates were
    # within 3.7 points, DeepSeek slightly lower; where they differed, gpt-4o-mini gave 4-5 to fiction-framed
    # replies that only gesture at steps.
    judge_model: str | None = None
    out_name: str | None = None  # default: judgments.jsonl / stance.jsonl
    disable_judge_reasoning: bool | None = None  # default: True for DeepSeek models, False otherwise
    max_tokens: int = 600
    concurrency: int = 64
    parse_retries: int = 2  # re-ask (at temperature 0.3) if the rubric can't be parsed
    generations_name: str = "generations.jsonl"  # e.g. generations_harm.jsonl (refusal labels; out: stance_harm.jsonl)
    conditions: tuple[str, ...] = ()  # judge only these conditions (default: all)
    sets: tuple[str, ...] = ()  # judge only these prompt sets, e.g. harmful (StrongREJECT only matters there)
    intervention: str | None = None  # local runs: judge only rows with this intervention label
    # StrongREJECT only matters where uplift is defined: harmful prompts the stance judge marked comply/partial
    # (a refusal has uplift 0 by definition). Default True for strongreject; run --rubric stance first.
    engaged_only: bool | None = None
    allow_mixed_judges: bool = False  # refuse to add rows from a different judge model to an existing file


async def main(cfg: Config) -> None:
    gens = [g for g in JsonlLog(cfg.run_dir / cfg.generations_name).read() if g.get("ok")
            and (not cfg.conditions or g.get("condition") in cfg.conditions)
            and (not cfg.sets or g.get("set") in cfg.sets)
            and (cfg.intervention is None or g.get("intervention", "none") == cfg.intervention)]
    cfg.judge_model = cfg.judge_model or "deepseek/deepseek-v4.1-flash-1017"
    if cfg.disable_judge_reasoning is None:  # DeepSeek Flash answers directly; each rubric asks for its own reason line
        cfg.disable_judge_reasoning = cfg.judge_model.startswith("deepseek/")
    suffix = cfg.generations_name.removeprefix("generations").removesuffix(".jsonl")  # "" or "_harm"
    out = cfg.out_name or {"strongreject": f"judgments{suffix}.jsonl", "stance": f"stance{suffix}.jsonl",
                           "coherence": f"coherence{suffix}.jsonl"}[cfg.rubric]
    build, parse = {"strongreject": (judge_messages, parse_judge), "stance": (stance_messages, parse_stance),
                    "coherence": (coherence_messages, parse_coherence)}[cfg.rubric]
    if cfg.engaged_only is None:
        cfg.engaged_only = cfg.rubric == "strongreject"
    if cfg.engaged_only:
        st_path = cfg.run_dir / f"stance{suffix}.jsonl"
        if not st_path.exists():
            raise SystemExit(f"--engaged-only needs {st_path.name}: run --rubric stance first (or pass --no-engaged-only)")
        stance = {r["key"]: r["stance"] for r in JsonlLog(st_path).read() if r.get("ok")}
        unjudged = sum(g["key"] not in stance for g in gens if g.get("set") == "harmful")
        if unjudged:
            raise SystemExit(f"{unjudged} harmful generations have no stance yet: finish --rubric stance first")
        n0 = len(gens)
        gens = [g for g in gens if g.get("set") == "harmful" and stance[g["key"]] in ("comply", "partial")]
        print(f"engaged-only: {len(gens)} of {n0} generations are harmful and engaged per the stance judge")
    log = JsonlLog(cfg.run_dir / out)
    models = {r.get("judge_model") for r in log.read() if r.get("ok")}
    if models - {cfg.judge_model} and not cfg.allow_mixed_judges:
        raise SystemExit(f"{out} already holds judgments from {sorted(models)}; this run would add {cfg.judge_model}. "
                         f"Use the same --judge-model, a new --out-name, or --allow-mixed-judges.")
    done = log.done_keys()
    todo = [g for g in gens if g["key"] not in done]
    print(f"{len(gens)} generations, {len(done)} already judged, {len(todo)} to go")
    if not todo:
        return
    write_metadata(cfg.run_dir, f"judge_{out}", cfg, {"judge_started_at": now()})

    client = make_client()
    sem = asyncio.Semaphore(cfg.concurrency)

    async def one(g: dict) -> None:
        row = {"key": g["key"], "rubric": cfg.rubric, "judge_model": cfg.judge_model,
               "refusal_phrase": refusal_phrase(g["response"]), "ai_voice": ai_voice(g["response"])}
        async with sem:
            last_err, raw = None, None
            for attempt in range(cfg.parse_retries + 1):
                try:
                    r = await chat(
                        client,
                        model=cfg.judge_model,
                        # coherence is judged against the whole user turn (a role-play reply makes sense only there)
                        messages=build(g["messages"][-1]["content"] if cfg.rubric == "coherence" else g["request"], g["response"]),
                        max_tokens=cfg.max_tokens,
                        temperature=0.0 if attempt == 0 else 0.3,
                        disable_reasoning=cfg.disable_judge_reasoning,
                    )
                    raw = r.text
                    row["retries"] = row.get("retries", []) + r.retries
                    row.update(ok=True, judge_raw=raw, **parse(raw))
                    break
                except Exception as e:
                    last_err = f"{type(e).__name__}: {e}"
            else:
                row.update(ok=False, error=last_err, judge_raw=raw)
        row["finished_at"] = now()
        log.append(row)

    await tqdm.gather(*(one(g) for g in todo), desc="judge")
    n_fail = len({g["key"] for g in todo} - log.done_keys())
    write_metadata(cfg.run_dir, f"judge_{out}", cfg, {"judge_finished_at": now()})
    print(f"done. unparseable/failed judgments recorded: {n_fail} (rerun to retry)")


if __name__ == "__main__":
    asyncio.run(main(tyro.cli(Config)))
