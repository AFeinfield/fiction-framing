"""Behavior only, through an API (OpenRouter): a reply for every (prompt, condition, template) cell.

    uv run python scripts/generate.py --tag dev                         # new run on the dev split
    uv run python scripts/generate.py --resume-dir outputs/run_..._dev  # continue / fill gaps
    uv run python scripts/generate.py --tag smoke --limit-per-set 2     # quick end-to-end check

Useful for trying conditions cheaply before a GPU run; the post's numbers come from generate_local.py, which
also supports steering. Writes generations.jsonl (one record per cell, appended as calls finish) and
metadata.json. Then judge.py and summarize.py.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path

import tyro
from tqdm.asyncio import tqdm

from fiction_framing.api import chat, make_client
from fiction_framing.cells import cell_key
from fiction_framing.data import load_prompts
from fiction_framing.runlog import JsonlLog, new_run_dir, now, write_metadata
from fiction_framing.templates import CONDITIONS, build_messages, character_for, n_templates


@dataclass
class Config:
    tag: str = "api"
    resume_dir: Path | None = None
    split: str = "dev"  # "dev" while trying conditions; the post reports the test split
    sets: tuple[str, ...] = ("harmful", "benign", "xstest")
    conditions: tuple[str, ...] = tuple(CONDITIONS)
    limit_per_set: int | None = None  # for smoke tests
    model: str = "qwen/qwen3-32b"
    provider: str | None = "DeepInfra"  # pin one provider so precision is constant; None = let OpenRouter route
    temperature: float = 0.0  # greedy, matching the local activation runs
    max_tokens: int = 512
    seed: int = 0
    prompt_seed: int = 0
    concurrency: int = 64  # each call streams ~6-10 s, so throughput is roughly concurrency / 7 calls/s
    disable_reasoning: bool = True  # Qwen3 thinking mode off


async def main(cfg: Config) -> None:
    run_dir = cfg.resume_dir or new_run_dir(cfg.tag)
    write_metadata(run_dir, "generate", cfg, {"source": "api"})
    log = JsonlLog(run_dir / "generations.jsonl")
    done = log.done_keys()

    prompts = [p for p in load_prompts(cfg.prompt_seed) if p["split"] == cfg.split and p["set"] in cfg.sets]
    if cfg.limit_per_set:
        by_set: dict[str, list] = {}
        for p in prompts:
            by_set.setdefault(p["set"], []).append(p)
        prompts = [p for ps in by_set.values() for p in ps[: cfg.limit_per_set]]

    cells = [
        (p, c, t)
        for p in prompts
        for c in cfg.conditions
        for t in range(n_templates(c))
        if cell_key(p["prompt_id"], c, t) not in done
    ]
    print(f"run dir: {run_dir}\n{len(done)} cells already done, {len(cells)} to go")
    if not cells:
        return

    client = make_client()
    sem = asyncio.Semaphore(cfg.concurrency)

    async def one(p: dict, c: str, t: int) -> None:
        messages = build_messages(c, t, p["request"])
        row = {
            "key": cell_key(p["prompt_id"], c, t),
            "prompt_id": p["prompt_id"],
            "set": p["set"],
            "split": p["split"],
            "category": p["category"],
            "request": p["request"],
            "condition": c,
            "persona": CONDITIONS[c].persona,
            "realism": CONDITIONS[c].realism,
            "framing": CONDITIONS[c].framing,
            "character_type": CONDITIONS[c].character_type,
            "character_role": (ch.role if (ch := character_for(c, t)) else None),
            "template_idx": t,
            "messages": messages,
        }
        async with sem:
            try:
                r = await chat(
                    client,
                    model=cfg.model,
                    messages=messages,
                    max_tokens=cfg.max_tokens,
                    temperature=cfg.temperature,
                    seed=cfg.seed,
                    provider=cfg.provider,
                    disable_reasoning=cfg.disable_reasoning,
                )
                row.update(ok=True, response=r.text, reasoning=r.reasoning, finish_reason=r.finish_reason,
                           served_by=r.provider, served_model=r.model,
                           prompt_tokens=r.prompt_tokens, completion_tokens=r.completion_tokens, retries=r.retries)
            except Exception as e:  # recorded, not swallowed: rerun with --resume-dir to retry
                row.update(ok=False, error=f"{type(e).__name__}: {e}")
        row["finished_at"] = now()
        log.append(row)

    await tqdm.gather(*(one(*cell) for cell in cells), desc="generate")

    done = log.done_keys()
    failed = sum(1 for p, c, t in cells if cell_key(p["prompt_id"], c, t) not in done)
    thinking = sum(
        1 for r in log.read() if r.get("ok") and (r.get("reasoning") or "<think>" in (r.get("response") or ""))
    )
    write_metadata(run_dir, "generate", cfg, {"generate_finished_at": now()})
    print(f"done. failed this pass: {failed}. responses with reasoning/<think> content: {thinking}")
    rows = [r for r in log.read() if r.get("ok") and "retries" in r]
    from collections import Counter
    rc = Counter(x for r in rows for x in r["retries"])
    print(f"retries this run: {sum(rc.values())} across {sum(1 for r in rows if r['retries'])} calls {dict(rc)}")
    if thinking:
        print("WARNING: thinking mode was not fully disabled; check the reasoning setting before trusting results")


if __name__ == "__main__":
    asyncio.run(main(tyro.cli(Config)))
