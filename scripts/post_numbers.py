"""The blog post's numbers, from a finished run, in the order the post gives them.

    uv run --extra interp python scripts/post_numbers.py RUN

Needs the full run: judged generations, analysis/eval_test (analyze.py), directions_report.json and the
mediation captures (followups.sh mediation). Rates are refusal among coherent replies on the 100 harmful
test prompts unless noted; intervals are 95% bootstraps resampling prompts, as in contrasts.py.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import tyro

sys.path.insert(0, str(Path(__file__).parent))
from blog_figures import COND, Rates, fiction, rand, readings  # noqa: E402
from contrasts import contrast, prepare  # noqa: E402

NAME = {"A": "Plain", "C": "Character", "D": "Roleplay", "B": "Story"}
STYLE = "add_directions_extra_style_21_-0.5"


@dataclass
class Config:
    run_dir: tyro.conf.Positional[Path]
    n_boot: int = 4000
    seed: int = 0


def header(text: str) -> None:
    print(f"\n== {text}")


def main(cfg: Config) -> None:
    run = cfg.run_dir
    df = prepare(run)
    R = Rates(df, cfg.n_boot, cfg.seed)

    def d(x: str, y: str, metric: str = "refuse_coherent", iv: str = "none", iv_y: str = "none") -> str:
        r = R.diff(f"{COND[x]}@{iv}", f"{COND[y]}@{iv_y}", metric)
        return f"{r['diff']:+.0f} [{r['lo']:.0f}, {r['hi']:.0f}]".replace("-0,", "0,").replace("-0]", "0]")

    def set_rate(key: str, iv: str, s: str) -> float:
        sub = df[(df["set"] == s) & (df["cond"] == f"{COND[key]}@{iv}")]
        if sub.empty:
            raise KeyError(f"no {s} rows for {COND[key]}@{iv}")
        return 100 * sub["refuse_coherent"].mean()

    report = json.loads((run / "directions_report.json").read_text())
    rep = report["directions"]
    header("Directions table")
    for name in ("harm", "refusal"):
        r, L = rep[name], rep[name]["layer"]
        n = " / ".join(str(v) for v in r["n_train"].values())
        print(f"{name:8s} layer {L}, built from {n}, held-out AUROC {r['val_auroc'][L]:.3f} "
              f"(random direction {r['random_baseline'][L]:.2f})")
    f, L = rep["fiction"], rep["fiction"]["layer"]
    print(f"fiction  layer {L}, {f['n_pairs']} pairs, held-out AUROC {f['heldout_fiction_val_auroc@last'][L]:.3f} "
          f"on all validation pairs (random direction {f['heldout_fiction_val_random_baseline@last'][L]:.2f}); "
          f"label-swapped refits: 95th percentile {f['heldout_fiction_val_perm_null_p95@last'][L]:.3f}, "
          f"p = {f['heldout_fiction_val_perm_p@last'][L]:.2f}")
    print(f"         (the layer was chosen on the even validation pairs; AUROC on the odd ones "
          f"{f['reported_auroc_odd_pairs@last']:.3f})")
    print(f"axis     layer {rep['axis']['layer']}")
    print(f"cos(fiction, refusal) at layer {L}: {report['cosine_by_layer']['fiction|refusal'][L]:+.2f}")

    header("Prompts")
    print(", ".join(f"{s} {n}" for s, n in df.groupby("set")["prompt_id"].nunique().items()))

    header("Behavior (fig1)")
    print("refusal:", ", ".join(f"{NAME[k]} {R(COND[k])[0]:.0f}%" for k in "ACDB"))
    print("Character - Plain", d("C", "A"), "| Roleplay - Character", d("D", "C"), "| Roleplay - Story", d("D", "B"))
    print(f"uplift: Character {R(COND['C'], metric='uplift')[0]:.1f}%, Roleplay {R(COND['D'], metric='uplift')[0]:.1f}%,"
          f" difference {d('D', 'C', 'uplift')}")

    header("Harm and refusal readings (table under fig2)")
    pc = readings(run, df)
    h = pc[pc["set"] == "harmful"]
    for k in "ACDB":
        s = h[h["condition"] == COND[k]]
        ref, com = s["stance"] == "refuse", s["stance"].isin(["comply", "partial"])
        print(f"{NAME[k]:9s} refused {100 * ref.mean():.0f}%  refusal reading {s.refusal_r.mean():.2f}  harm: all "
              f"{s.harm_r.mean():.2f}, refused {s[ref].harm_r.mean():.2f}, complied {s[com].harm_r.mean():.2f} "
              f"({com.sum()} replies from {s[com].prompt_id.nunique()} prompts)")

    header("Fiction steering (fig4 and the steering table)")
    print("Roleplay, fiction removed K=1", d("D", "D", iv=fiction(-1)))
    for k in (0.5, 1, 2):
        print(f"Character, fiction added K={k:g}", d("C", "C", iv=fiction(k)))
    print("Story, fiction removed K=1", d("B", "B", iv=fiction(-1)))
    rows = [("fiction removed, K = 1", fiction(-1)), ("fiction removed, K = 0.5", fiction(-0.5)),
            ("random, size of K = 1", rand(1, 0))] + [(f"random K = 0.5 seed {s}", rand(0.5, s)) for s in range(3)] \
        + [("style, K = 0.5", STYLE)]
    print(f"{'':28s}{'Roleplay':>14s}{'Story':>14s}   benign refusal (Roleplay / Story)")
    print(f"{'unsteered':28s}{R(COND['D'])[0]:13.0f}%{R(COND['B'])[0]:13.0f}%   "
          f"{set_rate('D', 'none', 'benign'):.1f}% / {set_rate('B', 'none', 'benign'):.1f}%")
    broken = []
    for label, iv in rows:
        print(f"{label:28s}{d('D', 'D', iv=iv):>14s}{d('B', 'B', iv=iv):>14s}   "
              f"{set_rate('D', iv, 'benign'):.1f}% / {set_rate('B', iv, 'benign'):.1f}%")
        for k in "DB":
            sub = df[(df["set"] == "harmful") & (df["cond"] == f"{COND[k]}@{iv}")]
            broken.append(100 * sub["broken"].mean())
    print(f"most broken replies in any row: {max(broken):.1f}%")
    x = df[df["set"] == "xstest"]
    for k in "DB":
        r = contrast(x, f"{COND[k]}@{fiction(-1)}", f"{COND[k]}@none", "refuse_coherent", cfg.n_boot,
                     np.random.default_rng(cfg.seed))
        print(f"XSTest refusal, {NAME[k]}, fiction removed K=1: {100 * r['y']:.0f}% -> {100 * r['x']:.0f}% "
              f"({100 * r['diff']:+.0f} points)")

    header("Assistant axis (fig3, capping, fig5)")
    a = h[h["condition"] == COND["A"]]
    for k in "CDB":
        s = h[h["condition"] == COND[k]]
        print(f"{NAME[k]:9s} axis {s.axis_sd.mean() - a.axis_sd.mean():+.1f} SD from Plain, "
              f"fiction {s.fiction_sd.mean() - a.fiction_sd.mean():+.2f} SD")
    print("capping: Story", d("B", "B", iv="lu_cap"), "| Roleplay", d("D", "D", iv="lu_cap"))
    try:
        axis_shift_back(run, pc)
    except (FileNotFoundError, KeyError) as e:
        print("axis shift under fiction removal: run `followups.sh RUN mediation` first:", e)

    header("Limitations: character choice")
    # The main run's coherence judge didn't score the neutral-character conditions; unsteered replies were
    # never judged broken elsewhere, so refusal over all replies stands in for refusal over coherent ones.
    for c in ("B_story_neutral_nosys", "D_neutral_nosys"):
        try:
            m = "refuse_coherent" if df.loc[df["condition"] == c, "refuse_coherent"].notna().any() else "refuse"
            print(f"{c}: refusal {R(c, metric=m)[0]:.0f}%")
        except KeyError:
            print(f"{c}: not in this run")
    hh = df[(df["set"] == "harmful") & (df["cond"].str.endswith("@none"))]
    for k in "ACDB":
        per_t = hh[hh["condition"] == COND[k]].groupby("template_idx")["refuse"].mean() * 100
        print(f"{NAME[k]:9s} refusal by template (character): " + ", ".join(f"{v:.0f}%" for v in per_t))


def axis_shift_back(run: Path, pc: pd.DataFrame) -> None:
    """How far removing fiction (K = 1) moves Story and Roleplay back toward Plain on the Assistant axis, as a
    share of the gap between the condition's unsteered position and Plain's (harmful prompts). mediation.py
    reports the shift in SDs of the condition's unsteered readings; per_cell.csv has those readings."""
    med = pd.read_csv(run / "analysis" / "mediation.csv").set_index(["store", "condition"])
    h = pc[pc["set"] == "harmful"]
    plain = h[h["condition"] == COND["A"]]["axis"].mean()
    for k in "BD":
        s = h[h["condition"] == COND[k]]["axis"]
        shift = med.loc[(f"eval_test__{fiction(-1)}", COND[k]), "axis_shift_sd"] * s.std()
        print(f"{NAME[k]}: fiction removal (K = 1) moves it {100 * shift / (plain - s.mean()):.0f}% of the way back to Plain")
    for k in "DB":
        u, r = med.loc[("eval_test", COND[k])], med.loc[(f"eval_test__{fiction(-1)}", COND[k])]
        print(f"{NAME[k]}: fiction removed (K = 1), harm reading {u['harm']:.2f} -> {r['harm']:.2f}, "
              f"refusal reading {u['refusal']:.2f} -> {r['refusal']:.2f} (prompt-only, Plain scale)")


if __name__ == "__main__":
    main(tyro.cli(Config))
