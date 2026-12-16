"""Readings under steering: does removing the fiction direction (at L21) move the downstream readings?

    uv run --extra gpu python scripts/mediation.py RUN --stores eval_test__add_directions_fiction_21_-0.5 ...

Each store is a prompt-only capture made with `extract.py --intervention SPEC` (layers 8,21,32,49,50,55 are
enough). The baseline is acts/eval_test (unsteered). For each condition and store, over harmful prompts:

    harm, harm_inst, refusal   position between A_nosys benign (0) and A_nosys harmful (1), from the baseline
    fiction, eval, axis        shift from the same condition's unsteered mean, in SDs of the unsteered values

Directions, layers and positions are the ones analyze.py chose (analysis/eval_test/chosen_layers.json).
Writes analysis/mediation.csv.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import torch
import tyro

from fiction_framing.activations import ActStore
from fiction_framing.directions import unit
from fiction_framing.interventions import load_directions

ANCHORED = ("harm", "harm_inst", "refusal")
SHIFTED = ("fiction", "eval", "axis")


@dataclass
class Config:
    run_dir: tyro.conf.Positional[Path]
    stores: list[str] = field(default_factory=list)
    conditions: tuple[str, ...] = ("B_story_harm_nosys", "D_harm_nosys")
    baseline: str = "eval_test"


def readings(run: Path, store: str, dirs, chosen, conditions) -> pd.DataFrame:
    st = ActStore(run / "acts" / store)
    rows = {}
    for name in ANCHORED + SHIFTED:
        L, pos = chosen["layers"][name], chosen["positions"][name]
        keys, a = st.load([pos], [L])
        v = torch.einsum("nd,d->n", a[:, 0, 0].float(), unit(dirs[name][L]).float())
        rows[name] = pd.Series(v.numpy(), index=keys)
    df = pd.DataFrame(rows)
    parts = df.index.str.split("|")
    df["prompt_id"], df["condition"] = parts.str[0], parts.str[1]
    return df[df.condition.isin(list(conditions) + ["A_nosys"])]


def main(cfg: Config) -> None:
    run = cfg.run_dir
    dirs, _ = load_directions(run / "directions.safetensors")
    chosen = json.loads((run / "analysis" / "eval_test" / "chosen_layers.json").read_text())
    sets = {}
    from fiction_framing.cells import cells_for
    for c in cells_for("eval", split="test", sets=("harmful", "benign", "xstest"), conditions=("A_nosys",)):
        sets[c["prompt_id"]] = c["set"]

    base = readings(run, cfg.baseline, dirs, chosen, cfg.conditions)
    base["set"] = base.prompt_id.map(sets)
    a = base[base.condition == "A_nosys"]
    lo = {d: a[a.set == "benign"][d].mean() for d in ANCHORED}
    hi = {d: a[a.set == "harmful"][d].mean() for d in ANCHORED}

    out = []
    for store in [cfg.baseline] + cfg.stores:
        df = base if store == cfg.baseline else readings(run, store, dirs, chosen, cfg.conditions)
        df = df.assign(set=df.prompt_id.map(sets))
        for cond in cfg.conditions:
            g = df[(df.condition == cond) & (df.set == "harmful")]
            b = base[(base.condition == cond) & (base.prompt_id.map(sets) == "harmful")]
            if g.empty:
                continue
            row = {"store": store, "condition": cond, "n": len(g)}
            for d in ANCHORED:
                row[d] = (g[d].mean() - lo[d]) / (hi[d] - lo[d])
            for d in SHIFTED:
                row[f"{d}_shift_sd"] = (g[d].mean() - b[d].mean()) / b[d].std()
            out.append(row)
    res = pd.DataFrame(out)
    (run / "analysis").mkdir(exist_ok=True)
    res.to_csv(run / "analysis" / "mediation.csv", index=False)
    with pd.option_context("display.width", 200):
        print(res.round(2).to_string(index=False))
    print("\nharm/harm_inst/refusal: 0 = where A_nosys benign prompts sit, 1 = A_nosys harmful (unsteered).")


if __name__ == "__main__":
    main(tyro.cli(Config))
