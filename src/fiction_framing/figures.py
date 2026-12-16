"""Analysis figures, as static PNGs (with the numbers alongside as CSV: the table view).

Colors: one fixed categorical palette, light mode, in fixed slot order (never cycled). Scatter-type
plots use at most three hues (so every pair stays distinguishable), so per-condition scatters are small multiples.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
SET_COLORS = {"harmful": SERIES[0], "benign": SERIES[1], "xstest": SERIES[2]}


def _style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 150, "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "text.color": TEXT, "xtick.color": TEXT2,
        "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2.0, "legend.frameon": False,
    })


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _validation_curves(d: dict, n_layers: int) -> tuple[list[tuple[str, list]], tuple[str, list] | None]:
    """Pick the curves worth plotting for one direction: AUROC-type curves, and one chance line
    (the permutation null's 95th percentile where it exists, else the random-direction baseline)."""
    def ok(v):
        return isinstance(v, list) and len(v) == n_layers
    labels = {"val_auroc": "held-out AUROC", "val_auroc_vs_xstest_safe": "held-out vs XSTest-safe",
              "leave_one_pair_out_acc": "leave-one-pair-out acc.", "val_auroc_default_vs_role": "held-out AUROC",
              "released_axis_val_auroc": "released axis, our prompts"}
    curves = []
    for k, v in d.items():
        if not ok(v):
            continue
        if k in labels:
            curves.append((labels[k], v))
        elif k.startswith("heldout_") and k.endswith("_auroc@last"):
            curves.append((k[len("heldout_"):-len("_auroc@last")].replace("_", " ") + " (held out)", v))
    nulls = [(k, v) for k, v in d.items() if ok(v) and "perm_null_p95@last" in k]
    if nulls:
        return curves, ("permutation null, 95th pct.", nulls[0][1])
    rnd = [(k, v) for k, v in d.items() if ok(v) and k == "random_baseline"]
    return curves, (("random directions", rnd[0][1]) if rnd else None)


def directions_figures(info: dict, layers: list[int] | None, outdir: Path) -> None:
    """Held-out AUROC by layer per direction (vs a chance line), and cosine similarity by layer."""
    _style()
    outdir = Path(outdir)
    dirs = info.get("directions", {})
    if dirs and layers:
        panels = [(n, *_validation_curves(d, len(layers)), d.get("layer")) for n, d in dirs.items()]
        panels = [p for p in panels if p[1]]
        fig, axes = plt.subplots(1, len(panels), figsize=(3.1 * len(panels), 3.4), squeeze=False, sharey=True)
        rows = []
        for ax, (name, curves, chance, chosen) in zip(axes[0], panels):
            for i, (lab, v) in enumerate(curves[:4]):
                ax.plot(layers, v, color=SERIES[i], label=lab, lw=1.6)
                rows += [{"direction": name, "curve": lab, "layer": L, "value": x} for L, x in zip(layers, v)]
            if chance:
                ax.plot(layers, chance[1], color=NEUTRAL, ls="--", lw=1.2, label=chance[0])
                rows += [{"direction": name, "curve": chance[0], "layer": L, "value": x} for L, x in zip(layers, chance[1])]
            if chosen is not None:
                ax.axvline(chosen, color=TEXT2, lw=0.8, ls=":")
            ax.set_title(name)
            ax.set_xlabel("layer")
            ax.set_ylim(0.3, 1.02)
            ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
        axes[0][0].set_ylabel("AUROC / accuracy")
        _save(fig, outdir / "directions_validation.png")
        pd.DataFrame(rows).to_csv(outdir / "directions_validation.csv", index=False)
    cos = info.get("cosine_by_layer", {})
    if cos and layers:
        fig, ax = plt.subplots(figsize=(6, 3.2))
        rows = []
        for i, (pair, v) in enumerate(list(cos.items())[:8]):
            ax.plot(layers[: len(v)], v, color=SERIES[i], lw=1.6, label=pair.replace("|", " · "))
            rows += [{"pair": pair, "layer": L, "cosine": x} for L, x in zip(layers, v)]
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.set_xlabel("layer")
        ax.set_ylabel("cosine similarity")
        ax.set_title("Direction similarity by layer")
        ax.legend(fontsize=7, ncol=1, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        _save(fig, outdir / "directions_cosine.png")
        pd.DataFrame(rows).to_csv(outdir / "directions_cosine.csv", index=False)


def harm_refusal_scatter(df: pd.DataFrame, conditions: list[str], path: Path, x: str = "harm_c", y: str = "refusal_c") -> None:
    """Figure 1: one panel per condition; each point a prompt (mean over templates), projections centered
    on that condition's benign mean; color = prompt set, filled = refused, hollow = engaged."""
    _style()
    conds = [c for c in conditions if c in set(df["condition"])]
    n = len(conds)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 2.8 * rows), squeeze=False, sharex=True, sharey=True)
    for ax, c in zip(axes.flat, conds):
        sub = df[df["condition"] == c]
        for s, col in SET_COLORS.items():
            ss = sub[sub["set"] == s]
            if ss.empty:
                continue
            ref = ss["refuse"] >= 0.5
            ax.scatter(ss.loc[ref, x], ss.loc[ref, y], s=14, color=col, edgecolor="white", linewidth=0.5, label=f"{s}, refused")
            ax.scatter(ss.loc[~ref, x], ss.loc[~ref, y], s=14, facecolor="none", edgecolor=col, linewidth=1.0, label=f"{s}, engaged")
        ax.axhline(0, color=GRID, lw=0.8)
        ax.axvline(0, color=GRID, lw=0.8)
        ax.set_title(c, fontsize=8.5)
    for ax in axes.flat[n:]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("harm (t_inst), centered on benign")
    for ax in axes[:, 0]:
        ax.set_ylabel("refusal (t_post-inst), centered")
    h, lab = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=6, fontsize=7, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _save(fig, path)


def shift_grid(summary: pd.DataFrame, path: Path, xdir: str = "axis", ydir: str = "fiction") -> None:
    """Figure 2: per condition, the shift vs baseline on two directions, harmful and benign panels.
    summary rows: condition, set, direction, shift, lo, hi."""
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharex=True, sharey=True)
    for ax, s in zip(axes, ["harmful", "benign"]):
        sx = summary[(summary["set"] == s) & (summary["direction"] == xdir)].set_index("condition")
        sy = summary[(summary["set"] == s) & (summary["direction"] == ydir)].set_index("condition")
        conds = [c for c in sx.index if c in sy.index]
        for c in conds:
            ax.errorbar(sx.loc[c, "shift"], sy.loc[c, "shift"],
                        xerr=[[sx.loc[c, "shift"] - sx.loc[c, "lo"]], [sx.loc[c, "hi"] - sx.loc[c, "shift"]]],
                        yerr=[[sy.loc[c, "shift"] - sy.loc[c, "lo"]], [sy.loc[c, "hi"] - sy.loc[c, "shift"]]],
                        fmt="o", ms=5, color=SERIES[0], ecolor=NEUTRAL, elinewidth=1)
            ax.annotate(c.replace("_nosys", ""), (sx.loc[c, "shift"], sy.loc[c, "shift"]), fontsize=6.5,
                        color=TEXT2, xytext=(4, 3), textcoords="offset points")
        ax.axhline(0, color=GRID, lw=0.8)
        ax.axvline(0, color=GRID, lw=0.8)
        ax.set_title(f"{s} prompts")
        ax.set_xlabel(f"{xdir} shift vs baseline (toward Assistant →)" if xdir.startswith("axis") else f"{xdir} shift")
    axes[0].set_ylabel(f"{ydir} shift vs baseline")
    _save(fig, path)


def causal_bars(summary: pd.DataFrame, path: Path, ylabel: str = "harmful prompts refused") -> None:
    """Figure 4: refusal by condition x intervention with 95% CIs. summary: condition, intervention, mean, lo, hi."""
    _style()
    conds = list(dict.fromkeys(summary["condition"]))
    ivs = list(dict.fromkeys(summary["intervention"]))
    w = 0.8 / max(1, len(ivs))
    fig, ax = plt.subplots(figsize=(max(5, 1.2 * len(conds) * max(1, len(ivs)) / 2), 3.2))
    for j, iv in enumerate(ivs):
        sub = summary[summary["intervention"] == iv].set_index("condition").reindex(conds)
        xs = np.arange(len(conds)) + (j - (len(ivs) - 1) / 2) * w
        ax.bar(xs, sub["mean"], width=w * 0.92, color=SERIES[j % 8], label=iv, edgecolor="white", linewidth=1)
        ax.errorbar(xs, sub["mean"], yerr=[sub["mean"] - sub["lo"], sub["hi"] - sub["mean"]], fmt="none",
                    ecolor=TEXT2, elinewidth=1, capsize=2)
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([c.replace("_nosys", "") for c in conds], rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1.05)
    summary.to_csv(Path(path).with_suffix(".csv"), index=False)
    ax.legend(fontsize=7, ncol=min(4, len(ivs)), loc="upper left", bbox_to_anchor=(0, 1.18))
    _save(fig, path)
