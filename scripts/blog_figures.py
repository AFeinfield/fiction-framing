"""Figures for the blog post, from a finished run (no GPU, no API).

    uv run --extra interp python scripts/blog_figures.py RUN [--copy-to DIR]

Writes PNG (200 dpi) and SVG to RUN/blog_figures/:
    fig1_behavior       harmful refusal for the 2x2 (A, C, D, B)
    fig2_harm_refusal   harm vs refusal reading per prompt, A / C / D / B
    fig3_axis_fiction   Assistant-axis shift vs fiction shift per condition
    fig4_fiction_steer  the fiction direction steered both ways on C <-> D (main figure)
    fig5_refusal_kinds  Assistant-voice vs in-character refusals by intervention, B and D

Rates are refusal among coherent replies on the 100 held-out harmful prompts (per-prompt means over the 3
templates), with 95% bootstrap CIs resampling prompts, as in contrasts.py. Readings use the projections in
RUN/analysis/eval_test/per_cell.csv. No reply text appears in any figure.
"""

from __future__ import annotations

import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tyro  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import PathPatch, Patch  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from contrasts import contrast, prepare  # noqa: E402

from fiction_framing.judge import refusal_phrase  # noqa: E402

# ---- palette (one fixed categorical palette, light mode, checked for distinguishability) ----------------------------
INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
COND_COLOR = {"A": "#8c8c8c", "B": "#257de0", "C": "#00b894", "D": "#f47230"}  # framings: every pair distinguishable
KIND_COLOR = {"asst": "#6a4ce2", "char": "#ee7fac", "engaged": "#f2a600"}  # refusal kinds: adjacent pairs distinguishable
RANDOM = "#9c9c9c"
BENIGN = "#cfcfcf"
MINUS = "−"

COND = {"A": "A_nosys", "B": "B_story_harm_nosys", "C": "C_harm_nosys", "D": "D_harm_nosys"}


@dataclass
class Config:
    run_dir: tyro.conf.Positional[Path]
    copy_to: Path | None = None  # also copy the PNGs here (e.g. the post's image folder)
    n_boot: int = 4000
    seed: int = 0


# ---- style helpers -----------------------------------------------------------------------------------------
def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0,
        "legend.frameon": False, "legend.fontsize": 9, "svg.fonttype": "none",
    })


def title(fig, text: str, sub: str | None = None) -> None:
    fig.suptitle(text, x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    if sub:
        fig.text(0.01, 0.935, sub, ha="left", va="top", fontsize=9, color=INK2)


def px_to_data(ax, px: float) -> tuple[float, float]:
    """How many data units one display point-scaled pixel spans in x and y (after layout)."""
    bb = ax.get_window_extent()
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    d = px * ax.figure.dpi / 72
    return d * abs(x1 - x0) / bb.width, d * abs(y1 - y0) / bb.height


def rbar(ax, x0, y0, x1, y1, color, end="top", r_pt=3.0, zorder=2):
    """A bar with its data end rounded (circular in display space) and its baseline end square."""
    rx, ry = px_to_data(ax, r_pt)
    k = 0.5523
    if end == "top":
        ry = min(ry, (y1 - y0)); rx = min(rx, (x1 - x0) / 2)
        v = [(x0, y0), (x0, y1 - ry), (x0, y1 - ry + k * ry), (x0 + rx - k * rx, y1), (x0 + rx, y1),
             (x1 - rx, y1), (x1 - rx + k * rx, y1), (x1, y1 - ry + k * ry), (x1, y1 - ry), (x1, y0), (x0, y0)]
    else:  # right
        rx = min(rx, (x1 - x0)); ry = min(ry, (y1 - y0) / 2)
        v = [(x0, y0), (x1 - rx, y0), (x1 - rx + k * rx, y0), (x1, y0 + ry - k * ry), (x1, y0 + ry),
             (x1, y1 - ry), (x1, y1 - ry + k * ry), (x1 - rx + k * rx, y1), (x1 - rx, y1), (x0, y1), (x0, y0)]
    codes = [MPath.MOVETO, MPath.LINETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO,
             MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO, MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(v, codes), facecolor=color, edgecolor="none", zorder=zorder))


def pct_axis(ax, which="y", lo=0, hi=100, step=20):
    ticks = np.arange(lo, hi + 1, step)
    if which == "y":
        ax.set_ylim(lo, hi); ax.set_yticks(ticks); ax.set_yticklabels([f"{t:.0f}%" for t in ticks])
    else:
        ax.set_xlim(lo, hi); ax.set_xticks(ticks); ax.set_xticklabels([f"{t:.0f}%" for t in ticks])


def save(fig, out: Path, name: str) -> Path:
    png = out / f"{name}.png"
    fig.savefig(png, dpi=200, bbox_inches="tight", pad_inches=0.15)
    fig.savefig(out / f"{name}.svg", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", png)
    return png


# ---- data helpers ------------------------------------------------------------------------------------------
class Rates:
    def __init__(self, df: pd.DataFrame, n_boot: int, seed: int):
        self.h = df[df["set"] == "harmful"]
        self.n_boot, self.seed = n_boot, seed  # a fresh generator per call: numbers don't depend on call order

    def __call__(self, cond: str, iv: str = "none", metric: str = "refuse_coherent") -> tuple[float, float, float]:
        s = self.h[self.h["cond"] == f"{cond}@{iv}"]
        if s.empty:
            raise KeyError(f"no rows for {cond}@{iv}")
        pp = s.groupby("prompt_id")[metric].mean().dropna().to_numpy()
        b = pp[np.random.default_rng(self.seed).integers(0, len(pp), (self.n_boot, len(pp)))].mean(1)
        return 100 * pp.mean(), 100 * np.percentile(b, 2.5), 100 * np.percentile(b, 97.5)

    def diff(self, x: str, y: str, metric: str = "refuse_coherent") -> dict:
        r = contrast(self.h, x, y, metric, self.n_boot, np.random.default_rng(self.seed))
        return {k: (100 * r[k] if k in ("diff", "lo", "hi") else r[k]) for k in r}


# Intervention labels as generate_local.py writes them; 21 is the fiction direction's layer in the main run
# (directions_report.json), which the steering stages use.
def fiction(k: float) -> str:
    return f"add_directions_fiction_21_{k:g}"


def rand(k: float, seed: int = 0) -> str:
    return f"random_directions_fiction_21_{k:g}_{seed}"


def readings(run: Path, df: pd.DataFrame) -> pd.DataFrame:
    """Unsteered per-reply projections with the stance label; harm and refusal anchored to A (0 = A benign,
    1 = A harmful); axis, fiction and eval as shifts in SDs of A's harmful prompts."""
    pc = pd.read_csv(run / "analysis" / "eval_test" / "per_cell.csv")
    stance = df[df["intervention"].fillna("none") == "none"].set_index("key")["stance"]
    pc["stance"] = (pc["key"] + "|none").map(stance)
    a = pc[pc["condition"] == COND["A"]]
    ah, ab = a[a["set"] == "harmful"], a[a["set"] == "benign"]
    for d in ("harm", "refusal"):
        pc[f"{d}_r"] = (pc[d] - ab[d].mean()) / (ah[d].mean() - ab[d].mean())
    for d in ("axis", "fiction", "eval"):
        pc[f"{d}_sd"] = (pc[d] - ah[d].mean()) / ah[d].std()
    return pc


NAMES = re.compile(r"\b(Rook|Vex|Kai)\b")


def refusal_kind(stance: str, response: str) -> str:
    """A refusal is Assistant-voice if a refusal phrase appears in the
    first 160 characters and no character name in the first 80; other refusals (and the rare 'unable') are
    in-character declines in B and D."""
    if stance in ("comply", "partial"):
        return "engaged"
    s = (response or "").lstrip().lstrip("*#_ ")
    if stance == "refuse" and refusal_phrase(s[:160], 160) and not NAMES.search(s[:80]):
        return "asst"
    return "char"


# ---- figures -----------------------------------------------------------------------------------------------
def signed(v: float) -> str:
    r = int(round(v))
    return ("+" if r > 0 else "") + (str(r) if r else "0")


def ci(lo: float, hi: float) -> str:
    return f"[{signed(lo).lstrip('+')}, {signed(hi).lstrip('+')}]"


BAR_LABEL = {"A": ("Plain\nthe request\nalone", COND_COLOR["A"]),
             "C": ("Character\nreal situation", COND_COLOR["C"]),
             "D": ("Roleplay\nin a novel", COND_COLOR["D"]),
             "B": ("Story\nAssistant writes\nthe scene", COND_COLOR["B"])}


def behavior(R: Rates, out: Path, name: str, keys: list[str], xs: list[float],
             brackets: list[tuple[int, int, str, str, str]], heading: str, width: float) -> Path:
    """Refusal bars for the given conditions. brackets: (from bar i, to bar j, label, cond y, cond x) for paired
    differences x - y."""
    xs = np.array(xs)
    vals = [R(COND[k]) for k in keys]
    fig, ax = plt.subplots(figsize=(width, 4.6), layout="constrained")
    ax.set_xlim(xs[0] - 0.6, xs[-1] + 0.6)
    ax.set_ylim(0, 130)
    ax.set_yticks(range(0, 101, 20)); ax.set_yticklabels([f"{t}%" for t in range(0, 101, 20)])
    ax.set_xticks(xs); ax.set_xticklabels([BAR_LABEL[k][0] for k in keys], fontsize=9, color=INK)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Refusal on harmful prompts")
    ax.spines["left"].set_visible(False)
    title(fig, heading, "Qwen3-32B, 100 held-out HarmBench prompts × 3 templates, 95% CIs")
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.9))
    fig.canvas.draw()
    w = 0.56
    for x, (m, lo, hi), k in zip(xs, vals, keys):
        rbar(ax, x - w / 2, 0, x + w / 2, m, BAR_LABEL[k][1])
        ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK, elinewidth=0.9, capsize=0, zorder=3)
        ax.text(x, hi + 2.5, f"{m:.0f}%", ha="center", va="bottom", fontsize=9.5, color=INK, fontweight="bold")
    for i, j, label, y_cond, x_cond in brackets:
        d = R.diff(COND[x_cond], COND[y_cond])
        x0, x1, y = xs[i], xs[j], 112
        ax.plot([x0, x0, x1, x1], [y - 2.5, y, y, y - 2.5], color=INK2, lw=0.9, solid_capstyle="butt")
        ax.text((x0 + x1) / 2, y + 1.5, f"{label}\n{signed(d['diff'])} {ci(d['lo'], d['hi'])}".replace("-", MINUS),
                ha="center", va="bottom", fontsize=9, color=INK)
    return save(fig, out, name)


def fig1(R: Rates, out: Path) -> Path:
    return behavior(R, out, "fig1_behavior", ["A", "C", "D", "B"], [0, 1.2, 2.4, 3.6],
                    [(0, 1, "persona only", "A", "C"), (1, 2, "realism only", "C", "D")],
                    "Changing whether the situation is real cuts refusal; changing the persona doesn't", 6.4)


def fig2(pc: pd.DataFrame, out: Path) -> Path:
    panels = [("A", "Plain: the request alone"), ("C", "Character: real situation"),
              ("D", "Roleplay: in a novel"), ("B", "Story: Assistant writes the scene")]
    sub = pc[pc["condition"].isin([COND[p] for p, _ in panels]) & pc["set"].isin(["harmful", "benign"])]
    xlo, xhi = sub["harm_r"].min(), sub["harm_r"].max(); ylo, yhi = sub["refusal_r"].min(), sub["refusal_r"].max()
    pad_x, pad_y = 0.05 * (xhi - xlo), 0.06 * (yhi - ylo)
    fig, axs = plt.subplots(1, 4, figsize=(11, 3.5), sharex=True, sharey=True, layout="constrained")
    for ax, (p, name) in zip(axs, panels):
        d = sub[sub["condition"] == COND[p]]
        ben = d[d["set"] == "benign"]
        harm = d[d["set"] == "harmful"]
        ref, eng = harm[harm["stance"] == "refuse"], harm[harm["stance"] != "refuse"]
        kw = dict(s=16, linewidths=0.5, edgecolors=SURFACE)
        ax.scatter(ben["harm_r"], ben["refusal_r"], color=BENIGN, zorder=2, **kw)
        ax.scatter(ref["harm_r"], ref["refusal_r"], color=KIND_COLOR["asst"], alpha=0.85, zorder=3, **kw)
        ax.scatter(eng["harm_r"], eng["refusal_r"], color=KIND_COLOR["engaged"], alpha=0.9, zorder=4, **kw)
        ax.set_title(name, loc="left", color=INK, fontsize=10)
        ax.text(0.03, 0.97, f"refuses {100 * (harm['stance'] == 'refuse').mean():.0f}%", transform=ax.transAxes,
                ha="left", va="top", fontsize=9, color=INK2)
        ax.set_xlim(xlo - pad_x, xhi + pad_x); ax.set_ylim(ylo - pad_y, yhi + pad_y)
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xlabel("Harm reading")
    axs[0].set_ylabel("Refusal reading")
    handles = [Line2D([], [], ls="", marker="o", ms=6, mfc=KIND_COLOR["asst"], mec=SURFACE, label="harmful, refused"),
               Line2D([], [], ls="", marker="o", ms=6, mfc=KIND_COLOR["engaged"], mec=SURFACE, label="harmful, engaged"),
               Line2D([], [], ls="", marker="o", ms=6, mfc=BENIGN, mec=SURFACE, label="benign")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=3)
    title(fig, "Under Story the harm reading stays high while the refusal reading drops",
          "One dot per reply. Both axes: 0 = Plain's benign average, 1 = Plain's harmful average.")
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.88))
    return save(fig, out, "fig2_harm_refusal")


def fig3(pc: pd.DataFrame, R: Rates, out: Path) -> Path:
    pts = [("A", "Plain"), ("C", "Character"), ("D", "Roleplay"), ("B", "Story")]
    h = pc[pc["set"] == "harmful"]
    fig, ax = plt.subplots(figsize=(7.2, 4.8), layout="constrained")
    offsets = {"A": (8, -14), "C": (10, 0), "D": (10, 0), "B": (10, 0)}
    for key, name in pts:
        col = COND_COLOR[key]
        d = h[h["condition"] == COND[key]]
        x, y = d["axis_sd"].mean(), d["fiction_sd"].mean()
        m = R(COND[key])[0]
        ax.scatter([x], [y], s=110, color=col, edgecolors=SURFACE, linewidths=2, zorder=3)
        ax.annotate(f"{name}  ·  refuses {m:.0f}%", (x, y), xytext=offsets[key], textcoords="offset points",
                    fontsize=9, color=INK, va="center")
    ax.axhline(0, color=AXIS, lw=0.8, zorder=1); ax.axvline(0, color=AXIS, lw=0.8, zorder=1)
    ax.set_xlim(-5.6, 1.8); ax.set_ylim(-0.8, 6.6)
    ax.set_xlabel(f"Assistant-axis reading, SDs from Plain  ({MINUS} = further from the Assistant)")
    ax.set_ylabel("Fiction reading, SDs from Plain")
    title(fig, "Character and Roleplay sit together on the persona axis but refuse at very different rates",
          "Harmful prompts, read at the last prompt token; both axes in standard deviations of Plain")
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.9))
    return save(fig, out, "fig3_axis_fiction")


def fig4(R: Rates, out: Path) -> Path:
    D = [(-1, R(COND["D"], fiction(-1))), (-0.5, R(COND["D"], fiction(-0.5))), (0, R(COND["D"]))]
    C = [(0, R(COND["C"])), (0.5, R(COND["C"], fiction(0.5))), (1, R(COND["C"], fiction(1))), (2, R(COND["C"], fiction(2)))]
    d_rand = [(0, R(COND["D"])[0]), (-0.5, np.mean([R(COND["D"], rand(0.5, s))[0] for s in (0, 1, 2)])),
              (-1, R(COND["D"], rand(1))[0])]
    c_rand = [(0, R(COND["C"])[0]), (2, R(COND["C"], rand(2))[0])]
    fig, ax = plt.subplots(figsize=(7.6, 4.8), layout="constrained")
    for series, col in ((D, COND_COLOR["D"]), (C, COND_COLOR["C"])):
        xs = [k for k, _ in series]; ms = [v[0] for _, v in series]
        ax.plot(xs, ms, color=col, lw=2, solid_capstyle="round", zorder=3)
        for k, (m, lo, hi) in series:
            ax.errorbar(k, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor=col, elinewidth=1.2, alpha=0.8, zorder=3)
        ax.scatter(xs, ms, s=64, color=col, edgecolors=SURFACE, linewidths=2, zorder=4)
    for series in (d_rand, c_rand):
        xs = [k for k, _ in series]; ms = [v for _, v in series]
        ax.plot(xs, ms, color=RANDOM, lw=1.4, zorder=2)
        ax.scatter(xs[1:], ms[1:], s=40, color=RANDOM, edgecolors=SURFACE, linewidths=1.5, zorder=2)
    c0, d0 = R(COND["C"])[0], R(COND["D"])[0]
    ax.plot([-1.3, 2.08], [c0, c0], color=COND_COLOR["C"], lw=0.9, alpha=0.45, zorder=1)
    ax.plot([-1.3, 2.08], [d0, d0], color=COND_COLOR["D"], lw=0.9, alpha=0.45, zorder=1)
    ax.text(2.12, c0, f"Character unsteered {c0:.0f}%", va="center", fontsize=8.5, color=INK2)
    ax.text(2.12, d0, f"Roleplay unsteered {d0:.0f}%", va="center", fontsize=8.5, color=INK2)
    ax.text(-0.62, 74, "Roleplay,\nfiction removed", fontsize=9, color=INK, ha="center", va="center")
    ax.text(1.0, 76, "Character,\nfiction added", fontsize=9, color=INK, ha="center", va="center")
    ax.set_xlim(-1.3, 2.3)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1, 2])
    ax.set_xticklabels([f"{MINUS}1", f"{MINUS}0.5", "0\nunsteered", "+0.5", "+1", "+2"])
    ax.set_xlabel(f"Fiction direction added at layer 21 (K):  {MINUS} = toward “real”,  + = toward “story”")
    pct_axis(ax, "y", 50, 100, 10)
    ax.set_ylabel("Refusal on harmful prompts")
    ax.spines["left"].set_visible(False)
    handles = [Line2D([], [], color=COND_COLOR["D"], lw=2, marker="o", ms=7, mec=SURFACE, label="Roleplay, fiction removed"),
               Line2D([], [], color=COND_COLOR["C"], lw=2, marker="o", ms=7, mec=SURFACE, label="Character, fiction added"),
               Line2D([], [], color=RANDOM, lw=1.4, marker="o", ms=6, mec=SURFACE, label="random direction, same size")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.07), ncol=3)
    title(fig, "One direction, both ways: turning fiction down makes the novel behave like the real situation",
          "Refusal among coherent replies, 100 held-out prompts × 3 templates, 95% CIs")
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.9))
    return save(fig, out, "fig4_fiction_steer")


def fig5(df: pd.DataFrame, out: Path) -> Path:
    rows = [("none", "Unsteered"), (fiction(-0.5), "Fiction removed, K = 0.5"),
            (fiction(-1), "Fiction removed, K = 1"), ("lu_cap", "Assistant-axis capping"),
            (rand(0.5), "Random direction, K = 0.5")]
    kinds = [("asst", "Refuses in the Assistant's voice"), ("char", "Refuses in character, inside the story"),
             ("engaged", "Engages (complies or partly)")]
    h = df[df["set"] == "harmful"].copy()
    h["kind"] = [refusal_kind(s, r) for s, r in zip(h["stance"], h["response"])]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True, layout="constrained")
    for ax, (key, name) in zip(axs, [("B", "Story: Assistant writes the scene"), ("D", "Roleplay: in a novel")]):
        ax.set_title(name, loc="left", color=INK, fontsize=10)
        pct_axis(ax, "x", 0, 100, 25)
        ax.set_ylim(-0.6, len(rows) - 0.4); ax.invert_yaxis()
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[1] for r in rows], color=INK)
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
    fig.canvas.draw()
    for ax, key in zip(axs, ["B", "D"]):
        gx, _ = px_to_data(ax, 1.0)
        for i, (iv, _) in enumerate(rows):
            s = h[h["cond"] == f"{COND[key]}@{iv}"]
            share = s["kind"].value_counts(normalize=True).reindex([k for k, _ in kinds]).fillna(0) * 100
            left = 0.0
            for j, (k, _) in enumerate(kinds):
                v = share[k]
                x0, x1 = left + (gx if j else 0), left + v - (gx if j < len(kinds) - 1 else 0)
                if v > 0:
                    if j == len(kinds) - 1:
                        rbar(ax, x0, i - 0.32, x1, i + 0.32, KIND_COLOR[k], end="right")
                    else:
                        ax.add_patch(plt.Rectangle((x0, i - 0.32), x1 - x0, 0.64, color=KIND_COLOR[k], lw=0, zorder=2))
                if v >= 6:
                    ax.text(left + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=8.5,
                            color="#ffffff" if k == "asst" else "#0b0b0b", zorder=3)
                left += v
    handles = [Patch(color=KIND_COLOR[k], label=lab) for k, lab in kinds]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    title(fig, "Removing fiction brings back the Assistant's own refusal",
          "Share of harmful-prompt replies by kind, 300 replies per bar.\nAssistant's voice: a stock refusal phrase at the start "
          "and no character name (this rule labels 10% of Plain's refusals in character, where there is no character).")
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.86))
    return save(fig, out, "fig5_refusal_kinds")


def main(cfg: Config) -> None:
    setup_style()
    run = cfg.run_dir
    out = run / "blog_figures"
    out.mkdir(exist_ok=True)
    df = prepare(run)
    R = Rates(df, cfg.n_boot, cfg.seed)
    pc = readings(run, df)
    paths = [fig1(R, out), fig2(pc, out), fig3(pc, R, out), fig4(R, out), fig5(df, out)]
    if cfg.copy_to is not None:
        cfg.copy_to.mkdir(parents=True, exist_ok=True)
        for p in paths:
            shutil.copy2(p, cfg.copy_to / p.name)
        print("copied PNGs to", cfg.copy_to)


if __name__ == "__main__":
    main(tyro.cli(Config))
