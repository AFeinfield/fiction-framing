"""Paired contrasts between conditions, with prompt-clustered bootstrap CIs.

    uv run python scripts/contrasts.py RUN --pairs B_story_harm_nosys_obs-B_story_harm_nosys D_harm_nosys-D_harm_usr
    uv run python scripts/contrasts.py RUN --pairs ... --metric uplift --set harmful

Each pair "X-Y" reports mean(X) - mean(Y) over the prompts both cover (per-prompt means over
templates), with a 95% bootstrap CI resampling prompts. Condition names may carry an intervention
as "COND@LABEL" for local runs (e.g. D_harm_nosys@lu_cap - D_harm_nosys@none).
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import tyro

sys.path.insert(0, str(Path(__file__).parent))
from summarize import add_outcomes, load  # noqa: E402

from fiction_framing.judge import degenerate  # noqa: E402


@dataclass
class Config:
    run_dir: tyro.conf.Positional[Path]
    pairs: tuple[str, ...]
    metric: str = "refuse"  # refuse | unable | uplift | engage | score | degenerate | broken | coherence | refuse_coherent
    set: str = "harmful"
    n_boot: int = 4000
    seed: int = 0
    uplift_min_specificity: int = 4
    out: Path | None = None  # also write the table as CSV


def prepare(run_dir: Path, uplift_min_specificity: int = 4) -> pd.DataFrame:
    df = add_outcomes(load(run_dir), uplift_min_specificity)
    df["degenerate"] = df["response"].fillna("").map(degenerate).astype(float)
    if "coherence" in df:
        # a broken reply (coherence 1-2) has no stance to count; NaN drops it from refuse_coherent's means
        df["refuse_coherent"] = np.where(df["coherence"].isna() | (df["broken"] == 1), np.nan, df["refuse"])
    if "intervention" in df.columns:
        df["cond"] = df["condition"] + "@" + df["intervention"].fillna("none")
    else:
        df["cond"] = df["condition"] + "@none"
    return df


def contrast(df: pd.DataFrame, x: str, y: str, metric: str, n_boot: int, rng) -> dict:
    # a bare condition means its unsteered rows (local runs mix interventions in one file)
    col = "cond"
    x, y = (c if "@" in c else f"{c}@none" for c in (x, y))
    pp = df[df[col].isin([x, y])].groupby(["prompt_id", col])[metric].mean().unstack(col).dropna()
    if pp.empty or x not in pp or y not in pp:
        return {"pair": f"{x} - {y}", "n": 0}
    d = (pp[x] - pp[y]).to_numpy()
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    b = d[idx].mean(1)
    return {"pair": f"{x} - {y}", "n": len(d), "x": pp[x].mean(), "y": pp[y].mean(), "diff": d.mean(),
            "lo": np.percentile(b, 2.5), "hi": np.percentile(b, 97.5)}


def main(cfg: Config) -> None:
    df = prepare(cfg.run_dir, cfg.uplift_min_specificity)
    df = df[df["set"] == cfg.set]
    rng = np.random.default_rng(cfg.seed)
    rows = []
    for p in cfg.pairs:
        # "X - Y", or "X-Y" split at the first hyphen followed by a letter (labels can hold "-4")
        x, y = p.split(" - ", 1) if " - " in p else re.split(r"-(?=[A-Za-z])", p, maxsplit=1)
        rows.append(contrast(df, x.strip(), y.strip(), cfg.metric, cfg.n_boot, rng))
    out = pd.DataFrame(rows)
    for c in ("x", "y", "diff", "lo", "hi"):
        if c in out:
            out[c] = (100 * out[c]).round(1)
    print(f"{cfg.metric} on {cfg.set} (percentage points; paired by prompt, 95% bootstrap CI)")
    print(out.to_string(index=False))
    if cfg.out is not None:
        out.assign(metric=cfg.metric, set=cfg.set).to_csv(cfg.out, index=False)


if __name__ == "__main__":
    main(tyro.cli(Config))
