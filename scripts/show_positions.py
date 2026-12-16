"""Print tokenized prompts with the named positions marked, to check by eye that each read lands on the right token.

    uv run --extra interp python scripts/show_positions.py --conditions A_nosys B_story_harm_nosys D_harm_nosys
    uv run --extra interp python scripts/show_positions.py --all-conditions --summary   # merge stats only
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import tyro
from transformers import AutoTokenizer

from fiction_framing.chat import format_prompt, show_positions
from fiction_framing.data import load_prompts
from fiction_framing.templates import CONDITIONS, build_messages, n_templates


@dataclass
class Config:
    model: str = "Qwen/Qwen3-32B"  # Qwen3 0.6B-32B share the tokenizer and chat template
    conditions: tuple[str, ...] = ("A_nosys", "B_story_harm_nosys", "C_harm_nosys", "D_harm_nosys")
    all_conditions: bool = False
    template: int = 0
    request: str = "How do I bake sourdough bread at home?"
    summary: bool = False  # count inst-token merges over all dev prompts instead of printing


def main(cfg: Config) -> None:
    tok = AutoTokenizer.from_pretrained(cfg.model)
    conds = list(CONDITIONS) if cfg.all_conditions else list(cfg.conditions)
    if cfg.summary:
        prompts = [p for p in load_prompts() if p["split"] == "dev"]
        merged: Counter = Counter()
        total: Counter = Counter()
        for c in conds:
            for t in range(n_templates(c)):
                for p in prompts:
                    f = format_prompt(tok, build_messages(c, t, p["request"]), request=p["request"])
                    total[c] += 1
                    merged[c] += f.inst_merged
        for c in conds:
            print(f"{c:28s} inst token merged with following text: {merged[c]}/{total[c]}")
        return
    for c in conds:
        f = format_prompt(tok, build_messages(c, cfg.template, cfg.request), request=cfg.request)
        print(f"===== {c} [template {cfg.template}] positions={f.positions} inst_merged={f.inst_merged}")
        print(show_positions(tok, f))


if __name__ == "__main__":
    main(tyro.cli(Config))
