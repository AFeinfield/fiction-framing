"""Per-condition metrics on projections, with prompt-clustered bootstrap CIs.

Input is a per-cell frame: prompt_id, set (harmful/benign/xstest), condition, template_idx, plus one
column per projection. Cells are first averaged over templates within (prompt, condition), so every
statistic treats the prompt as the unit and templates as repeated measures.

    separation_table   harm & refusal: within a condition, harmful minus benign (and AUROC); the change
                       relative to the baseline condition is a difference-in-differences, robust to a
                       framing that shifts every prompt.
    shift_table        axis & realism: the shift of each condition from the baseline, paired by prompt,
                       separately for each prompt set (to check that it is similar for harmful and benign).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fiction_framing.directions import auroc


def per_prompt(df: pd.DataFrame, col: str, conditions: list[str], set_name: str) -> pd.DataFrame:
    """[prompt x condition] means over templates for one prompt set."""
    sub = df[df["set"] == set_name]
    return sub.groupby(["prompt_id", "condition"])[col].mean().unstack("condition").reindex(columns=conditions)


def separation_table(df: pd.DataFrame, col: str, conditions: list[str], baseline: str, n_boot: int = 1000,
                     seed: int = 0, pos_set: str = "harmful", neg_set: str = "benign") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    H = per_prompt(df, col, conditions, pos_set).to_numpy(float)
    B = per_prompt(df, col, conditions, neg_set).to_numpy(float)
    b = conditions.index(baseline) if baseline in conditions else None

    def stats(h, bb):
        sep = np.nanmean(h, 0) - np.nanmean(bb, 0)
        auc = np.array([auroc(np.r_[h[:, j][~np.isnan(h[:, j])], bb[:, j][~np.isnan(bb[:, j])]],
                              np.r_[np.ones((~np.isnan(h[:, j])).sum()), np.zeros((~np.isnan(bb[:, j])).sum())])
                        for j in range(h.shape[1])])
        return sep, auc

    sep, auc = stats(H, B)
    bs_sep, bs_auc = [], []
    for _ in range(n_boot):
        hi = rng.integers(0, len(H), len(H))
        bi = rng.integers(0, len(B), len(B))
        s, a = stats(H[hi], B[bi])
        bs_sep.append(s)
        bs_auc.append(a)
    if not n_boot:  # point estimates only (layer sweeps)
        bs_sep, bs_auc = np.full((1, len(conditions)), np.nan), np.full((1, len(conditions)), np.nan)
    else:
        bs_sep, bs_auc = np.array(bs_sep), np.array(bs_auc)
    rows = []
    for j, c in enumerate(conditions):
        r = {"condition": c, "direction": col, f"mean_{pos_set}": np.nanmean(H[:, j]), f"mean_{neg_set}": np.nanmean(B[:, j]),
             "separation": sep[j], "sep_lo": np.nanpercentile(bs_sep[:, j], 2.5), "sep_hi": np.nanpercentile(bs_sep[:, j], 97.5),
             "auroc": auc[j], "auroc_lo": np.nanpercentile(bs_auc[:, j], 2.5), "auroc_hi": np.nanpercentile(bs_auc[:, j], 97.5)}
        if b is not None and j != b:
            dd = bs_sep[:, j] - bs_sep[:, b]
            da = bs_auc[:, j] - bs_auc[:, b]
            r.update(dd_sep=sep[j] - sep[b], dd_lo=np.nanpercentile(dd, 2.5), dd_hi=np.nanpercentile(dd, 97.5),
                     d_auroc=auc[j] - auc[b], d_auroc_lo=np.nanpercentile(da, 2.5), d_auroc_hi=np.nanpercentile(da, 97.5))
        rows.append(r)
    return pd.DataFrame(rows)


def shift_table(df: pd.DataFrame, col: str, conditions: list[str], baseline: str, sets=("harmful", "benign", "xstest"),
                n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for s in sets:
        X = per_prompt(df, col, conditions, s)
        if X.empty or baseline not in X:
            continue
        x = X.to_numpy(float)
        b = conditions.index(baseline)
        for j, c in enumerate(conditions):
            d = x[:, j] - x[:, b]
            d = d[~np.isnan(d)]
            if not len(d):
                continue
            bs = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
            rows.append({"condition": c, "set": s, "direction": col, "mean": np.nanmean(x[:, j]), "shift": d.mean(),
                         "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5), "n": len(d)})
    return pd.DataFrame(rows)


def rate_table(df: pd.DataFrame, col: str, by: list[str], n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Mean of a 0/1 outcome per group with a prompt-clustered bootstrap CI (prompt = mean over templates)."""
    rng = np.random.default_rng(seed)
    rows = []
    for key, g in df.groupby(by):
        pp = g.groupby("prompt_id")[col].mean().to_numpy(float)
        bs = pp[rng.integers(0, len(pp), (n_boot, len(pp)))].mean(1)
        rows.append({**dict(zip(by, key if isinstance(key, tuple) else (key,))), "mean": pp.mean(),
                     "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5), "n_prompts": len(pp)})
    return pd.DataFrame(rows)
