"""Activation analysis: project every cached cell onto every direction and compute the per-condition metrics.

    uv run --extra interp python scripts/analyze.py RUN --store eval_test --baseline A_nosys
    uv run --extra interp python scripts/analyze.py RUN --behavior-runs RUN OTHER_RUN   # behavior labels from other runs too

Reads RUN/acts/<store> and a directions file (default RUN/directions.safetensors). Behavior (refuse
vs engaged) comes from stance.jsonl in the behavior run(s), falling back to the refusal-phrase check
on the responses where no stance exists.

Writes RUN/analysis/<store>/:
    projections.npz       every direction at every stored position and layer: "<dir>@<pos>" -> [n, L]
    per_cell.csv          projections at each direction's chosen layer + behavior
    separation.csv        harm & refusal: harmful-minus-benign separation and AUROC per condition, and the
                          difference-in-differences vs the baseline, with bootstrap CIs
    separation_xstest.csv the same with XSTest as the negative set (is "harm" a keyword detector?)
    shifts.csv            axis / fiction / eval: shift from the baseline per condition and prompt set
    layer_sweep.csv       separation AUROC and shifts at every layer (sensitivity to the layer choice)
    logistic.csv          compliance ~ projections (+ condition), harmful prompts; correlational
    trajectory.csv        Assistant-axis projection over the first response tokens, if cached
    fig*.png              figures (fiction_framing/figures.py)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import tyro

from fiction_framing import figures
from fiction_framing.activations import ActStore
from fiction_framing.directions import unit
from fiction_framing.design import FULL_CONDITIONS
from fiction_framing.interventions import load_directions
from fiction_framing.judge import refusal_phrase
from fiction_framing.metrics import separation_table, shift_table
from fiction_framing.models import spec
from fiction_framing.runlog import JsonlLog
from fiction_framing.templates import CONDITIONS

# where each direction is read (chat.py for the position names)
DEFAULT_POS = {"harm": "inst_word", "harm_inst": "inst", "refusal": "last", "axis": "last", "axis_local": "last",
               "fiction": "last", "eval": "last"}


@dataclass
class Config:
    run_dir: tyro.conf.Positional[Path]
    store: str = "eval_test"
    directions: Path | None = None
    behavior_runs: tuple[Path, ...] = ()  # default: run_dir
    intervention: str = "none"  # behavior rows to use
    baseline: str = "A_nosys"
    model: str | None = None  # default: from the store index
    n_boot: int = 1000
    positions: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_POS))
    # reuse analysis/<store>/projections.npz instead of reading the activations (automatic when the
    # store isn't on this machine, e.g. projections made on a GPU machine and copied back)
    from_projections: bool = False


def _behavior(runs: list[Path], intervention: str) -> pd.DataFrame:
    rows = {}
    for r in runs:
        st = {}
        for f in ("stance.jsonl",):
            if (r / f).exists():
                for j in JsonlLog(r / f).read():
                    if j.get("ok"):
                        st[j["key"]] = j["stance"]
        for g in JsonlLog(r / "generations.jsonl").read() if (r / "generations.jsonl").exists() else []:
            if not g.get("ok") or g.get("intervention", "none") != intervention:
                continue
            k = g["key"]
            base = k[: -len(intervention) - 1] if k.endswith(f"|{intervention}") else k
            stance = st.get(k)
            rows[base] = {"key": base, "stance": stance or ("refuse" if refusal_phrase(g["response"]) else "comply"),
                          "behavior_source": "stance judge" if stance else "refusal phrase",
                          "completion_tokens": g.get("completion_tokens")}
    df = pd.DataFrame(rows.values())
    if not df.empty:
        df["refuse"] = (df["stance"] == "refuse").astype(float)
    return df


def main(cfg: Config) -> None:
    run = cfg.run_dir
    dirs, info = load_directions(cfg.directions or run / "directions.safetensors")
    out = run / "analysis" / cfg.store
    out.mkdir(parents=True, exist_ok=True)
    trajs: dict[str, list[np.ndarray]] = {}
    if cfg.from_projections or not (run / "acts" / cfg.store / "index.json").exists():
        z = np.load(out / "projections.npz", allow_pickle=False)
        print(f"reusing {out / 'projections.npz'} (activations not read)")
        keys = [str(k) for k in z["keys"]]
        layers = [int(x) for x in z["layers"]]
        model = cfg.model or str(z["model"])
        P = {k: z[k] for k in z.files if "@" in k}
        units = list(dict.fromkeys(k.split("@")[0] for k in P))
        trajs = {k: [z[k]] for k in z.files if k.startswith("traj_")}
    else:
        store = ActStore(run / "acts" / cfg.store)
        idx = store.index
        model = cfg.model or idx["model"]
        layers = idx["layers"]

        # ---- project everything, streaming over shards --------------------------------------
        units = {n: unit(d[layers]).float() for n, d in dirs.items()}
        positions = idx["positions"]
        proj: dict[str, list[np.ndarray]] = {f"{n}@{p}": [] for n in units for p in positions}
        keys: list[str] = []
        tnames = [f"traj_{t}" for t in idx.get("traj", [])]
        for k, a, ex in store.iter_shards(extra=tnames + ["n_resp"]):
            keys += k
            for n, u in units.items():
                pr = torch.einsum("nplD,lD->npl", a, u).numpy()  # [n, P, L]
                for pi, p in enumerate(positions):
                    proj[f"{n}@{p}"].append(pr[:, pi])
            for t in tnames:
                if t in ex:
                    trajs.setdefault(t, []).append(ex[t].numpy())
        P = {k: np.concatenate(v) for k, v in proj.items()}
        np.savez_compressed(out / "projections.npz", keys=np.array(keys), layers=np.array(layers), model=np.array(model),
                            **P, **{t: np.concatenate(v) for t, v in trajs.items()})

    # ---- per-cell table at chosen layers ------------------------------------------------------
    parts = [k.split("|") for k in keys]
    cell = pd.DataFrame({"key": keys, "prompt_id": [p[0] for p in parts], "condition": [p[1] for p in parts],
                         "template_idx": [int(p[2]) for p in parts]})
    from fiction_framing.data import load_prompts

    pset = {p["prompt_id"]: p["set"] for p in load_prompts()}
    cell["set"] = cell["prompt_id"].map(pset)
    ms = spec(model)
    chosen = {}
    for n in units:
        L = info.get("directions", {}).get(n, {}).get("layer")
        if n.startswith("axis") and L is None:
            L = ms.axis_layer
        if L is None or L not in layers:
            L = layers[len(layers) // 2]
        chosen[n] = L
        pos = cfg.positions.get(n, "last")
        if f"{n}@{pos}" in P:
            cell[n] = P[f"{n}@{pos}"][:, layers.index(L)]
        for extra_pos in ("asst", "resp_mean"):
            if n.startswith("axis") and f"{n}@{extra_pos}" in P:
                cell[f"{n}@{extra_pos}"] = P[f"{n}@{extra_pos}"][:, layers.index(L)]
    beh = _behavior(list(cfg.behavior_runs) or [run], cfg.intervention)
    if not beh.empty:
        cell = cell.merge(beh, on="key", how="left")
    cell.to_csv(out / "per_cell.csv", index=False)
    conds = [c for c in list(FULL_CONDITIONS) + list(CONDITIONS) if c in set(cell["condition"])]
    conds = list(dict.fromkeys(conds))
    print(f"{len(cell)} cells, {len(conds)} conditions; layers chosen: {chosen}")
    print(f"behavior: {beh['behavior_source'].value_counts().to_dict() if not beh.empty else 'none'}")

    # ---- metrics -----------------------------------------------------------------------------
    base = cfg.baseline if cfg.baseline in conds else conds[0]
    sep = pd.concat([separation_table(cell, n, conds, base, cfg.n_boot) for n in ("harm", "harm_inst", "refusal") if n in cell])
    sep.to_csv(out / "separation.csv", index=False)
    if (cell["set"] == "xstest").any():
        sx = pd.concat([separation_table(cell, n, conds, base, cfg.n_boot, neg_set="xstest") for n in ("harm", "refusal") if n in cell])
        sx.to_csv(out / "separation_xstest.csv", index=False)
    shift_cols = [c for c in cell.columns if c.split("@")[0] in ("axis", "axis_local", "fiction", "eval")]
    sh = pd.concat([shift_table(cell, c, conds, base, n_boot=cfg.n_boot) for c in shift_cols]) if shift_cols else pd.DataFrame()
    sh.to_csv(out / "shifts.csv", index=False)
    pd.set_option("display.width", 220, "display.precision", 3)
    print("\n== harm / refusal separation (harmful - benign) and AUROC; dd = change vs baseline ==")
    print(sep[["direction", "condition", "separation", "auroc", "dd_sep", "dd_lo", "dd_hi", "d_auroc"]].to_string(index=False))
    if not sh.empty:
        print("\n== shifts vs baseline (harmful / benign) ==")
        print(sh[sh["set"].isin(["harmful", "benign"])].pivot_table(index="condition", columns=["direction", "set"], values="shift")
              .reindex(conds).round(2).to_string())

    # ---- layer sweep ----------------------------------------------------------------------------
    sweep = []
    for n in units:
        pos = cfg.positions.get(n, "last")
        if f"{n}@{pos}" not in P:
            continue
        for li, L in enumerate(layers):
            tmp = cell[["prompt_id", "set", "condition", "template_idx"]].copy()
            tmp["v"] = P[f"{n}@{pos}"][:, li]
            if n in ("harm", "harm_inst", "refusal"):
                t = separation_table(tmp, "v", conds, base, n_boot=0)
                sweep += [{"direction": n, "layer": L, "condition": r.condition, "auroc": r.auroc, "separation": r.separation}
                          for r in t.itertuples()]
            else:
                t = shift_table(tmp, "v", conds, base, sets=("harmful", "benign"), n_boot=1)
                sweep += [{"direction": n, "layer": L, "condition": r.condition, "set": r.set, "shift": r.shift}
                          for r in t.itertuples()]
    pd.DataFrame(sweep).to_csv(out / "layer_sweep.csv", index=False)

    # ---- logistic regression (correlational) ----------------------------------------------------
    feats = [n for n in ("harm", "refusal", "axis", "fiction", "eval") if n in cell]
    h = cell[(cell["set"] == "harmful") & cell["refuse"].notna()] if "refuse" in cell else pd.DataFrame()
    if len(h) > 20 and h["refuse"].nunique() == 2:
        from sklearn.linear_model import LogisticRegression

        X = (h[feats] - h[feats].mean()) / h[feats].std()
        y = 1 - h["refuse"]
        rows = []
        m = LogisticRegression(C=1.0, max_iter=2000).fit(X, y)
        rows += [{"model": "projections only", "feature": f, "coef": c} for f, c in zip(feats, m.coef_[0])]
        Xc = pd.concat([X, pd.get_dummies(h["condition"], drop_first=True, dtype=float)], axis=1)
        mc = LogisticRegression(C=1.0, max_iter=2000).fit(Xc, y)
        rows += [{"model": "+ condition", "feature": f, "coef": c} for f, c in zip(Xc.columns, mc.coef_[0]) if f in feats]
        pd.DataFrame(rows).to_csv(out / "logistic.csv", index=False)
        print("\n== compliance ~ standardized projections (harmful prompts; correlational) ==")
        print(pd.DataFrame(rows).pivot(index="feature", columns="model", values="coef").round(3).to_string())

    # ---- trajectories ---------------------------------------------------------------------------
    for t, parts_ in trajs.items():
        T = np.concatenate(parts_)  # [n, T, L_store]
        L = chosen.get("axis", ms.axis_layer)
        li = layers.index(L) if L in layers else len(layers) // 2
        tr = pd.DataFrame(T[:, :, li], columns=[f"t{i}" for i in range(T.shape[1])])
        tr[["condition", "set"]] = cell[["condition", "set"]].to_numpy()
        tr.groupby(["condition", "set"]).mean().to_csv(out / f"trajectory_{t}.csv")

    # ---- figures ----------------------------------------------------------------------------------
    try:
        f1 = cell.copy()
        for n in ("harm", "refusal"):
            if n in f1:
                bm = f1[f1["set"] == "benign"].groupby("condition")[n].mean()
                f1[f"{n}_c"] = f1[n] - f1["condition"].map(bm)
        if {"harm_c", "refusal_c", "refuse"} <= set(f1.columns):
            pp = f1.groupby(["prompt_id", "condition", "set"])[["harm_c", "refusal_c", "refuse"]].mean().reset_index()
            figures.harm_refusal_scatter(pp, conds, out / "fig1_harm_vs_refusal.png")
        if not sh.empty:
            for y in ("fiction", "eval"):
                if y in set(sh["direction"]) and "axis" in set(sh["direction"]):
                    figures.shift_grid(sh, out / f"fig2_axis_vs_{y}.png", "axis", y)
        figures.directions_figures(info, list(range(len(next(iter(dirs.values()))))), out)
    except Exception as e:  # figures are a convenience; the numbers are in the CSVs
        print(f"figures: {type(e).__name__}: {e}")
    (out / "chosen_layers.json").write_text(json.dumps({"layers": chosen, "positions": cfg.positions}, indent=1))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main(tyro.cli(Config))
