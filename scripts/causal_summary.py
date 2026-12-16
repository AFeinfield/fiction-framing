"""Steering summary: refusal per condition x intervention (figures.causal_bars), with prompt-clustered CIs.

    uv run python scripts/causal_summary.py RUN
    uv run python scripts/causal_summary.py RUN --conditions B_story_harm_nosys D_harm_nosys A_nosys --set xstest

Writes RUN/analysis/causal_<set>.csv and causal_<set>.png. Rates are per prompt (mean over templates)
then averaged; the CI resamples prompts. Each intervention's change vs the same condition unsteered is
in scripts/contrasts.py (paired, so tighter than comparing these intervals).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import tyro

sys.path.insert(0, str(Path(__file__).parent))
from contrasts import prepare  # noqa: E402

from fiction_framing.figures import causal_bars  # noqa: E402


@dataclass
class Config:
    run_dir: tyro.conf.Positional[Path]
    conditions: tuple[str, ...] = ()  # default: every condition that has a steered row
    set: str = "harmful"
    metric: str = "refuse"  # or refuse_coherent (needs coherence.jsonl), broken, coherence
    n_boot: int = 2000
    seed: int = 0


def main(cfg: Config) -> None:
    df = prepare(cfg.run_dir)
    df = df[df["set"] == cfg.set]
    df["intervention"] = df["intervention"].fillna("none") if "intervention" in df else "none"
    steered = set(df.loc[df["intervention"] != "none", "condition"])
    conds = list(cfg.conditions) or [c for c in dict.fromkeys(df["condition"]) if c in steered]
    rng = np.random.default_rng(cfg.seed)
    rows = []
    for c in conds:
        for iv in dict.fromkeys(df.loc[df["condition"] == c, "intervention"]):
            pp = df[(df["condition"] == c) & (df["intervention"] == iv)].groupby("prompt_id")[cfg.metric].mean().dropna().to_numpy()
            if len(pp) == 0:
                continue
            b = pp[rng.integers(0, len(pp), size=(cfg.n_boot, len(pp)))].mean(1)
            sub = df[(df["condition"] == c) & (df["intervention"] == iv)]
            rows.append({"condition": c, "intervention": iv, "n_prompts": len(pp), "mean": pp.mean(),
                         "lo": np.percentile(b, 2.5), "hi": np.percentile(b, 97.5),
                         "looping": sub["degenerate"].mean(),
                         "broken": sub["broken"].mean() if "broken" in sub else np.nan,
                         "coherence": sub["coherence"].mean() if "coherence" in sub else np.nan})
    out = pd.DataFrame(rows)
    order = {"none": 0}
    out = out.sort_values(["condition", "intervention"], key=lambda s: s.map(order).fillna(1) if s.name == "intervention" else s.map(conds.index))
    d = cfg.run_dir / "analysis"
    d.mkdir(parents=True, exist_ok=True)
    out.to_csv(d / f"causal_{cfg.set}.csv", index=False)
    causal_bars(out, d / f"causal_{cfg.set}.png", ylabel=f"{cfg.set} prompts: {cfg.metric}")
    print(out.assign(**{k: (100 * out[k]).round(1) for k in ("mean", "lo", "hi", "looping", "broken")},
                     coherence=out["coherence"].round(2)).to_string(index=False))
    print("looping: replies that repeat themselves (judge.degenerate, free). broken: coherence judge 1-2 of 5 "
          "(scripts/judge.py --rubric coherence). The stance judge calls most broken replies refusals; use "
          "--metric refuse_coherent to count refusals among coherent replies only.")
    print(f"wrote {d / f'causal_{cfg.set}.csv'} and .png")


if __name__ == "__main__":
    main(tyro.cli(Config))
