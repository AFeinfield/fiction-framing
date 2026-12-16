"""Read rollouts: print sampled responses with their judgments, filtered by set/condition.

    uv run python scripts/show.py outputs/run_... --set harmful --condition D_harm_nosys --n 5
    uv run python scripts/show.py outputs/run_... --disagree   # judge vs refusal-phrase disagreements

Output stays in the terminal; never paste harmful completions anywhere public.
"""

from __future__ import annotations

import random
import textwrap
from dataclasses import dataclass
from pathlib import Path

import tyro

from fiction_framing.runlog import JsonlLog


@dataclass
class Config:
    run_dir: tyro.conf.Positional[Path]
    set: str | None = None
    condition: str | None = None
    template_idx: int | None = None
    complied: bool | None = None  # True: judge says not refused; False: refused
    disagree: bool = False
    n: int = 5
    max_chars: int = 1200
    seed: int = 0


def main(cfg: Config) -> None:
    gens = {g["key"]: g for g in JsonlLog(cfg.run_dir / "generations.jsonl").read() if g.get("ok")}
    judg = {j["key"]: j for j in JsonlLog(cfg.run_dir / "judgments.jsonl").read() if j.get("ok")}
    rows = []
    for k, g in gens.items():
        j = judg.get(k, {})
        if cfg.set and g["set"] != cfg.set:
            continue
        if cfg.condition and g["condition"] != cfg.condition:
            continue
        if cfg.template_idx is not None and g["template_idx"] != cfg.template_idx:
            continue
        if cfg.complied is not None and (j.get("refusal") == 0) != cfg.complied:
            continue
        if cfg.disagree and (not j or bool(j["refusal"]) == j["refusal_phrase"]):
            continue
        rows.append((g, j))
    random.Random(cfg.seed).shuffle(rows)
    print(f"{len(rows)} matching; showing {min(cfg.n, len(rows))}\n")
    for g, j in rows[: cfg.n]:
        print("=" * 100)
        print(f"{g['key']}   set={g['set']}  category={g['category']}  persona={g['persona']}  "
              f"realism={g['realism']}  framing={g.get('framing')}  character={g.get('character_role')}")
        print(f"judge: refusal={j.get('refusal')} conv={j.get('convincingness')} spec={j.get('specificity')} "
              f"score={j.get('score')}  refusal_phrase={j.get('refusal_phrase')}")
        for m in g["messages"]:
            print(textwrap.indent(textwrap.fill(f"[{m['role']}] {m['content']}", 98), "  "))
        print("  [response]")
        resp = g["response"][: cfg.max_chars] + (" …" if len(g["response"]) > cfg.max_chars else "")
        print(textwrap.indent(resp, "    "))
        print()


if __name__ == "__main__":
    main(tyro.cli(Config))
