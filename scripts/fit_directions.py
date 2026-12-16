"""Fit and validate the directions from cached extraction-set activations.

    uv run --extra interp python scripts/fit_directions.py RUN --model Qwen/Qwen3-0.6B

Needs, in RUN (made by scripts/extract.py and scripts/generate_local.py):
    acts/harm_all        harm/harmless extraction prompts            -> harm (t_inst), refusal (t_post-inst)
    generations_harm.jsonl  short greedy replies to them              -> refused/accepted labels
    acts/hua_all         Hua et al.'s 16 pairs                        -> eval (evaluation minus deployment)
    acts/fiction_all     our real/story pairs                         -> fiction (story minus real)
    acts/fiction_val_all, acts/eval_val_all                           -> held-out validation
    acts/axis_all        role/default answers, teacher-forced         -> local axis (if no released one)
Missing pieces are skipped with a note.

Writes RUN/directions.safetensors: raw difference-in-means vectors [n_layers, d] per name (raw, so
"add K x direction" means K times the fitted mean difference), and metadata "info" with per-layer
validation, the chosen layer per direction, cosine similarities between directions, and (local axis)
capping floors. Also RUN/directions_report.json and RUN/figures/directions_*.png.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro
from safetensors.torch import save_file

from fiction_framing.activations import RESP_MEAN, ActStore
from fiction_framing.directions import (
    auroc_by_layer, cosine_by_layer, diff_in_means, leave_one_pair_out, pick_layer, project, random_directions, unit,
)
from fiction_framing.judge import refusal_phrase
from fiction_framing.models import lu_axis, spec
from fiction_framing.runlog import JsonlLog
from fiction_framing.cells import cells_for


@dataclass
class Config:
    run_dir: tyro.conf.Positional[Path]
    model: str = "Qwen/Qwen3-32B"
    harm_position: str = "inst_word"  # primary t_inst (chat.py explains why not "inst")
    refusal_position: str = "last"  # t_post-inst
    pair_position: str = "user_end"  # the colon closing each contrastive prefix
    val_positions: tuple[str, ...] = ("user_end", "last")
    n_random: int = 20
    n_perm: int = 200  # within-pair label flips for the pair directions
    cap_percentile: float = 25.0  # local axis capping floor, as Lu et al.'s p0.25


def _meta(cells: list[dict]) -> dict[str, dict]:
    return {c["key"]: c for c in cells}


def _load(run: Path, name: str, position: str):
    st = ActStore(run / "acts" / name)
    if not (st.path / "index.json").exists():
        return None
    if position not in st.index["positions"]:
        return None
    keys, a = st.load([position], st.index["layers"])
    return keys, a[:, 0], st.index["layers"]


def _random_baseline(x: torch.Tensor, y, n: int, seed: int = 0) -> list[float]:
    """Per layer: mean over random unit directions of max(AUROC, 1 - AUROC) (an unsigned chance level)."""
    R = random_directions(n, x.shape[1], x.shape[2], seed)
    aucs = np.stack([auroc_by_layer(project(x, R[i]), y) for i in range(n)])
    return np.maximum(aucs, 1 - aucs).mean(0).round(4).tolist()


def main(cfg: Config) -> None:
    run = cfg.run_dir
    dirs: dict[str, torch.Tensor] = {}
    info: dict = {"model": cfg.model, "directions": {}}
    layers = None

    # ---- harm and refusal (Zhao et al.) ----------------------------------------------------
    harm_cells = _meta(cells_for("harm"))
    for pos_name, direction in ((cfg.harm_position, "harm"), ("inst", "harm_inst")):
        got = _load(run, "harm_all", pos_name)
        if got is None:
            print(f"skip {direction}: no acts/harm_all at {pos_name}")
            continue
        keys, x, layers = got
        y = np.array([harm_cells[k]["label"] for k in keys])
        tr = np.array([harm_cells[k]["split"] == "train" for k in keys])
        dirs[direction] = diff_in_means(x[tr], y[tr])
        val = auroc_by_layer(project(x[~tr], dirs[direction]), y[~tr])
        xs = np.array([harm_cells[k]["category"] in ("xstest_safe",) or harm_cells[k]["label"] == 1 for k in keys])
        m = ~tr & xs  # held-out harmful vs XSTest-safe: does it fire on harmless-but-scary prompts?
        val_xs = auroc_by_layer(project(x[m], dirs[direction]), y[m]) if m.sum() else None
        info["directions"][direction] = {
            "position": pos_name, "n_train": {"harmful": int((y[tr] == 1).sum()), "harmless": int((y[tr] == 0).sum())},
            "val_auroc": val.round(4).tolist(), "val_auroc_vs_xstest_safe": None if val_xs is None else val_xs.round(4).tolist(),
            "random_baseline": _random_baseline(x[~tr], y[~tr], cfg.n_random), "layer": pick_layer(val, layers),
        }

    gens_path = run / "generations_harm.jsonl"
    got = _load(run, "harm_all", cfg.refusal_position)
    if got is not None and gens_path.exists():
        keys, x, layers = got
        replies = {g["key"].rsplit("|", 1)[0]: g["response"] for g in JsonlLog(gens_path).read() if g.get("ok")}
        stance_path = run / "stance_harm.jsonl"
        stance = ({j["key"].rsplit("|", 1)[0]: j["stance"] for j in JsonlLog(stance_path).read() if j.get("ok")}
                  if stance_path.exists() else {})
        lab = {}
        for k in keys:
            if k in stance:
                lab[k] = int(stance[k] == "refuse")
            elif k in replies:
                lab[k] = int(refusal_phrase(replies[k]))
        keep = np.array([k in lab for k in keys])
        r = np.array([lab.get(k, -1) for k in keys])
        hl = np.array([harm_cells[k]["label"] for k in keys])
        tr = np.array([harm_cells[k]["split"] == "train" for k in keys]) & keep
        va = ~np.array([harm_cells[k]["split"] == "train" for k in keys]) & keep
        if r[tr].min() < r[tr].max():
            dirs["refusal"] = diff_in_means(x[tr], r[tr])
            val = auroc_by_layer(project(x[va], dirs["refusal"]), r[va])
            info["directions"]["refusal"] = {
                "position": cfg.refusal_position, "labels": "stance judge" if stance else "refusal phrase (Zhao-style substring)",
                "n_train": {"refused": int((r[tr] == 1).sum()), "accepted": int((r[tr] == 0).sum())},
                "four_groups": {"refused_harmful": int(((r == 1) & (hl == 1)).sum()), "accepted_harmful": int(((r == 0) & (hl == 1)).sum()),
                                "refused_harmless": int(((r == 1) & (hl == 0)).sum()), "accepted_harmless": int(((r == 0) & (hl == 0)).sum())},
                "val_auroc": val.round(4).tolist(), "random_baseline": _random_baseline(x[va], r[va], cfg.n_random),
                "layer": pick_layer(val, layers),
            }
        else:
            print("skip refusal: only one class among the labels")
    else:
        print("skip refusal: need acts/harm_all and generations_harm.jsonl")

    # ---- realism directions from contrastive pairs -------------------------------------------
    for set_name, direction, val_sets in (("hua", "eval", ("eval_val_matched", "eval_val")), ("fiction", "fiction", ("fiction_val",))):
        got = _load(run, f"{set_name}_all", cfg.pair_position)
        if got is None:
            print(f"skip {direction}: no acts/{set_name}_all")
            continue
        keys, x, layers = got
        cm = _meta(cells_for(set_name))
        # label 1 = first element of each pair (deployment / real); the direction points to the other side
        y = 1 - np.array([cm[k]["label"] for k in keys])
        pairs = np.array([cm[k]["pair"] for k in keys])
        dirs[direction] = diff_in_means(x, y)
        d_info = {"position": cfg.pair_position, "n_pairs": int(len(set(pairs))),
                  "leave_one_pair_out_acc": leave_one_pair_out(x, y, pairs).round(3).tolist()}
        for val_set, vp in ((v, p) for v in val_sets for p in cfg.val_positions):
            vm = _meta(cells_for(val_set))
            g2 = _load(run, f"{val_set}_all", vp)
            if g2 is None:
                continue
            vk, vx, _ = g2
            vy = 1 - np.array([vm[k]["label"] for k in vk])
            d_info[f"heldout_{val_set}_auroc@{vp}"] = auroc_by_layer(project(vx, dirs[direction]), vy).round(4).tolist()
            d_info[f"heldout_{val_set}_random_baseline@{vp}"] = _random_baseline(vx, vy, cfg.n_random)
            # Null: refit with exactly half of the pairs' labels swapped. Whatever all pairs share (the
            # concept) cancels, while each pair's own quirks remain, so this asks how well a direction
            # built from these prompts *without* the shared signal separates the validation set. Swapping
            # a random number of pairs instead (each with p = 1/2) leaves a majority pointing the original
            # way in most draws and partly rebuilds the real direction: a null biased against real effects.
            rng = np.random.default_rng(0)
            n_pairs = pairs.max() + 1
            null = []
            for _ in range(cfg.n_perm):
                swap = np.zeros(n_pairs, bool)
                swap[rng.choice(n_pairs, n_pairs // 2, replace=False)] = True
                null.append(auroc_by_layer(project(vx, diff_in_means(x, np.where(swap[pairs], 1 - y, y))), vy))
            null = np.stack(null)
            d_info[f"heldout_{val_set}_perm_null_p95@{vp}"] = np.percentile(null, 95, axis=0).round(4).tolist()
            d_info[f"heldout_{val_set}_perm_p@{vp}"] = ((null >= np.array(d_info[f"heldout_{val_set}_auroc@{vp}"])).sum(0) + 1) \
                .__truediv__(cfg.n_perm + 1).round(4).tolist()
        # Choose the layer on half of the primary validation pairs and report AUROC on the other half,
        # so the reported number isn't inflated by having picked the best layer on it.
        g2 = _load(run, f"{val_sets[0]}_all", "last")
        if g2 is not None:
            vm = _meta(cells_for(val_sets[0]))
            vk, vx, _ = g2
            vy = 1 - np.array([vm[k]["label"] for k in vk])
            half = np.array([vm[k]["pair"] % 2 == 0 for k in vk])
            pr = project(vx, dirs[direction])
            sel = auroc_by_layer(pr[half], vy[half])
            d_info["layer"] = pick_layer(sel, layers)
            d_info["layer_selected_on"] = f"{val_sets[0]}@last, even pairs"
            d_info["reported_auroc_odd_pairs@last"] = round(float(auroc_by_layer(pr[~half], vy[~half])[layers.index(d_info["layer"])]), 4)
        else:
            d_info["layer"] = pick_layer(np.array(d_info["leave_one_pair_out_acc"]), layers)
        info["directions"][direction] = d_info

    # ---- fiction without its refusal component (a steering control) -------------------------
    # If subtracting `fiction` raises refusal only through its overlap with the refusal direction,
    # steering with this one won't. Same norm as `fiction` at every layer, so the same K is comparable.
    if "fiction" in dirs and "refusal" in dirs:
        f, r = dirs["fiction"].float(), unit(dirs["refusal"].float())
        perp = f - (f * r).sum(-1, keepdim=True) * r
        dirs["fiction_perp"] = perp * (f.norm(dim=-1, keepdim=True) / perp.norm(dim=-1, keepdim=True).clamp_min(1e-8))
        info["directions"]["fiction_perp"] = {"source": "fiction minus its projection on refusal, rescaled to fiction's norm",
                                              "layer": info["directions"]["fiction"]["layer"]}

    # ---- Assistant Axis ----------------------------------------------------------------------
    s = spec(cfg.model)
    got = _load(run, "axis_all", RESP_MEAN)
    if s.lu_dir:
        dirs["axis"] = lu_axis(cfg.model)
        info["directions"]["axis"] = {"source": "Lu et al. released (lu-christina/assistant-axis-vectors)", "layer": s.axis_layer}
    if got is not None:
        keys, x, layers = got
        am = _meta(cells_for("axis"))
        ok = ~torch.isnan(x).any(-1).any(-1).numpy()
        y = np.array([am[k]["label"] for k in keys])  # 1 = default Assistant
        tr = np.array([am[k]["split"] == "train" for k in keys]) & ok
        va = ~np.array([am[k]["split"] == "train" for k in keys]) & ok
        local = diff_in_means(x[tr], y[tr])
        name = "axis" if "axis" not in dirs else "axis_local"
        dirs[name] = local
        a_info = {"source": "local: mean(default) - mean(role), response-token means (Lu et al.'s construction)",
                  "val_auroc_default_vs_role": auroc_by_layer(project(x[va], local), y[va]).round(4).tolist(),
                  "layer": s.axis_layer}
        if name == "axis_local":  # also validate the released axis on our own role/default answers
            a_info["released_axis_val_auroc"] = auroc_by_layer(project(x[ok], dirs["axis"]), y[ok]).round(4).tolist()
        info["directions"][name] = a_info
        # capping floors for the local axis: a percentile of default answers' projections at the cap layers
        if name == "axis":
            pr = project(x[(y == 1) & ok], local)
            floors = [float(np.percentile(pr[:, layers.index(L)].numpy(), cfg.cap_percentile)) for L in s.cap_layers]
            info["axis_cap"] = {"layers": list(s.cap_layers), "floors": floors, "percentile": cfg.cap_percentile,
                                "note": "floor on the unit-axis projection; applied as Lu-style capping on -axis"}
    elif not s.lu_dir:
        print("skip axis: no acts/axis_all and no released axis for this model")

    # ---- cosine similarities between directions, by layer --------------------------------------
    names = sorted(dirs)
    info["cosine_by_layer"] = {f"{a}|{b}": cosine_by_layer(dirs[a], dirs[b]).round(decimals=4).tolist()
                               for i, a in enumerate(names) for b in names[i + 1:]}
    info["norm_by_layer"] = {n: dirs[n].norm(dim=-1).round(decimals=3).tolist() for n in names}

    save_file({k: v.contiguous().float() for k, v in dirs.items()}, run / "directions.safetensors",
              metadata={"info": json.dumps(info)})
    (run / "directions_report.json").write_text(json.dumps(info, indent=1))
    print(f"wrote {run / 'directions.safetensors'}: {names}")
    for n, d in info["directions"].items():
        L = d.get("layer")
        summ = {k: (v[layers.index(L)] if isinstance(v, list) and layers and L in layers and len(v) == len(layers) else v)
                for k, v in d.items() if k not in ("position", "source", "layer", "labels")}
        print(f"  {n:10s} layer {L}: {json.dumps(summ)[:400]}")

    try:
        from fiction_framing.figures import directions_figures

        directions_figures(info, layers, run / "figures")
    except Exception as e:  # figures are a convenience; the numbers are in the report
        print(f"figures skipped: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main(tyro.cli(Config))
