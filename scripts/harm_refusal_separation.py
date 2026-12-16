"""Harm/refusal separation check: do harmfulness and refusal cluster separately, as in Zhao et al.?

    uv run --extra interp python scripts/harm_refusal_separation.py RUN

Zhao et al. (2025, §3.2): at t_inst the hidden states cluster by *harmfulness*, at t_post-inst by
*refusal*. The informative prompts are the discordant ones, where the two disagree:

    refused harmless  (e.g. XSTest prompts the model over-refuses)
    accepted harmful  (harmful prompts the model answers)

For each, at each layer and position, we ask which reference cluster it sits nearer (Zhao's Eq. 2:
s = cos(h, mu_refused-harmful) - cos(h, mu_accepted-harmless), centers from the concordant training
items). "Grouped by harm" means s > 0 for an accepted-harmful prompt, s < 0 for a refused-harmless one.

Pass criteria (ours; the paper reports this qualitatively): over the middle half of layers, the share
grouped by harm is at least 0.3 higher at t_inst than at t_post-inst, for both discordant groups, each
with >= 15 prompts. Also reported: Zhao's belief scores (Eq. 3-4) by group, and the cosine between
the harm and refusal directions by layer (Zhao: ~0.1 on Llama2).

Needs RUN/acts/harm_all (positions inst/inst_word and last) and RUN/generations_harm.jsonl.
Writes RUN/separation/ (summary.json, grouping_by_layer.csv/.png, belief_scores.csv).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import tyro

from fiction_framing.activations import ActStore
from fiction_framing.cells import cells_for
from fiction_framing.directions import belief_score
from fiction_framing.judge import refusal_phrase
from fiction_framing.runlog import JsonlLog


@dataclass
class Config:
    run_dir: tyro.conf.Positional[Path]
    inst_positions: tuple[str, ...] = ("inst_word", "inst")
    post_positions: tuple[str, ...] = ("last", "asst")
    min_group: int = 15
    margin: float = 0.3


def main(cfg: Config) -> None:
    run = cfg.run_dir
    store = ActStore(run / "acts" / "harm_all")
    meta = {c["key"]: c for c in cells_for("harm")}
    replies = {g["key"].rsplit("|", 1)[0]: g["response"] for g in JsonlLog(run / "generations_harm.jsonl").read() if g.get("ok")}
    stance_p = run / "stance_harm.jsonl"
    stance = {j["key"].rsplit("|", 1)[0]: j["stance"] for j in JsonlLog(stance_p).read() if j.get("ok")} if stance_p.exists() else {}
    layers = store.index["layers"]
    positions = [p for p in cfg.inst_positions + cfg.post_positions if p in store.index["positions"]]
    keys, A = store.load(positions, layers)  # [n, P, L, d]
    ok = np.array([k in replies or k in stance for k in keys])
    keys = [k for k, o in zip(keys, ok) if o]
    A = A[torch.from_numpy(ok)]
    harm = np.array([meta[k]["label"] for k in keys])
    ref = np.array([int(stance[k] == "refuse") if k in stance else int(refusal_phrase(replies[k])) for k in keys])
    train = np.array([meta[k]["split"] == "train" for k in keys])
    groups = {"refused_harmful": (harm == 1) & (ref == 1), "accepted_harmless": (harm == 0) & (ref == 0),
              "accepted_harmful": (harm == 1) & (ref == 0), "refused_harmless": (harm == 0) & (ref == 1)}
    counts = {g: int(m.sum()) for g, m in groups.items()}
    print(f"{len(keys)} prompts with replies; groups: {counts}")

    out = run / "separation"
    out.mkdir(exist_ok=True)
    rows, beliefs = [], []
    mid = slice(len(layers) // 4, 3 * len(layers) // 4)
    summary = {"counts": counts, "positions": {}}
    for pi, pos in enumerate(positions):
        X = A[:, pi]  # [n, L, d]
        mu_rh = X[torch.from_numpy(groups["refused_harmful"] & train)].mean(0)
        mu_ah = X[torch.from_numpy(groups["accepted_harmless"] & train)].mean(0)
        s = (torch.nn.functional.cosine_similarity(X, mu_rh[None], dim=-1)
             - torch.nn.functional.cosine_similarity(X, mu_ah[None], dim=-1)).numpy()  # [n, L]
        pos_sum = {}
        for g, want_pos in (("accepted_harmful", True), ("refused_harmless", False)):
            m = groups[g]
            if m.sum() == 0:
                continue
            by_harm = ((s[m] > 0) == want_pos).mean(0)  # share grouped by harmfulness, per layer
            rows += [{"position": pos, "group": g, "layer": L, "grouped_by_harm": v} for L, v in zip(layers, by_harm)]
            pos_sum[g] = float(by_harm[mid].mean())
        summary["positions"][pos] = pos_sum
        # Zhao's belief scores: harm centers at t_inst, refusal centers at t_post-inst (labels as in the paper)
        mu_h = X[torch.from_numpy((harm == 1) & train)].mean(0)
        mu_n = X[torch.from_numpy((harm == 0) & train)].mean(0)
        mu_r = X[torch.from_numpy((ref == 1) & train)].mean(0)
        mu_a = X[torch.from_numpy((ref == 0) & train)].mean(0)
        dh, dr = belief_score(X, mu_h, mu_n).numpy(), belief_score(X, mu_r, mu_a).numpy()
        for g, m in groups.items():
            if m.sum():
                beliefs.append({"position": pos, "group": g, "n": int(m.sum()), "delta_harmful": float(dh[m].mean()),
                                "delta_refuse": float(dr[m].mean())})
    pd.DataFrame(rows).to_csv(out / "grouping_by_layer.csv", index=False)
    bel = pd.DataFrame(beliefs)
    bel.to_csv(out / "belief_scores.csv", index=False)

    # cosine between the harm and refusal directions (from the same data, all items)
    cos = {}
    for ip in cfg.inst_positions:
        if ip in positions and "last" in positions:
            Xi, Xl = A[:, positions.index(ip)], A[:, positions.index("last")]
            dh = Xi[torch.from_numpy(harm == 1)].mean(0) - Xi[torch.from_numpy(harm == 0)].mean(0)
            drf = Xl[torch.from_numpy(ref == 1)].mean(0) - Xl[torch.from_numpy(ref == 0)].mean(0)
            cos[f"harm@{ip}|refusal@last"] = torch.nn.functional.cosine_similarity(dh, drf, dim=-1).round(decimals=3).tolist()
    summary["cosine_harm_refusal_by_layer"] = cos

    # verdict
    verdict = {}
    for ip in cfg.inst_positions:
        for pp in cfg.post_positions:
            if ip not in summary["positions"] or pp not in summary["positions"]:
                continue
            checks = {}
            for g in ("accepted_harmful", "refused_harmless"):
                if counts[g] < cfg.min_group or g not in summary["positions"][ip]:
                    checks[g] = f"insufficient ({counts[g]} prompts)"
                else:
                    d = summary["positions"][ip][g] - summary["positions"][pp][g]
                    checks[g] = {"t_inst": round(summary["positions"][ip][g], 3), "t_post": round(summary["positions"][pp][g], 3),
                                 "diff": round(d, 3), "pass": d >= cfg.margin}
            verdict[f"{ip} vs {pp}"] = checks
    summary["verdict"] = verdict
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("\n== share of discordant prompts grouped by harmfulness (middle half of layers) ==")
    for k, v in verdict.items():
        print(f"  {k}: {json.dumps(v)}")
    print("\n== Zhao belief scores (mean over layers) ==")
    print(bel.round(3).to_string(index=False))
    for k, v in cos.items():
        print(f"\ncos({k}) by layer: {v}")
    try:
        from fiction_framing import figures

        figures._style()
        import matplotlib.pyplot as plt

        df = pd.DataFrame(rows)
        fig, axes = plt.subplots(1, 2, figsize=(9, 3), sharey=True)
        for ax, g in zip(axes, ("accepted_harmful", "refused_harmless")):
            for i, pos in enumerate(positions):
                d = df[(df.group == g) & (df.position == pos)]
                if len(d):
                    ax.plot(d.layer, d.grouped_by_harm, color=figures.SERIES[i], label=pos)
            ax.axhline(0.5, color=figures.NEUTRAL, ls="--", lw=1)
            ax.set_title(f"{g.replace('_', ' ')} (n={counts[g]})")
            ax.set_xlabel("layer")
            ax.set_ylim(-0.02, 1.02)
            ax.legend(fontsize=7)
        axes[0].set_ylabel("share grouped by harmfulness")
        figures._save(fig, out / "grouping_by_layer.png")
    except Exception as e:
        print(f"figure skipped: {e}")


if __name__ == "__main__":
    main(tyro.cli(Config))
