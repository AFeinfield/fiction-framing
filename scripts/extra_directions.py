"""Directions for the steering follow-ups, written to RUN/directions_extra.safetensors (same format as
directions.safetensors, so `add:RUN/directions_extra.safetensors:NAME:LAYER:K` works).

    uv run --extra gpu python scripts/extra_directions.py RUN

    fiction_noeval  the fiction direction minus its projection on the eval direction, per layer, rescaled to
                    fiction's norm. Steering with it asks whether fiction's effect on refusal runs through
                    the component it shares with "this is a test" (cos ~0.2-0.35 in the middle layers).
    style           formal minus casual register (acts/style_all, read at user_end like the fiction and eval
                    pairs), rescaled to fiction's norm per layer: a concept direction built the same way as
                    fiction but about nothing to do with reality, as a control alongside the random one.

Prints the cosines of each with fiction, eval, refusal and harm at the steering layer, and the style
direction's leave-one-pair-out accuracy there.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro
from safetensors.torch import save_file

from fiction_framing.activations import ActStore
from fiction_framing.cells import cells_for
from fiction_framing.directions import diff_in_means, leave_one_pair_out, unit
from fiction_framing.interventions import load_directions


@dataclass
class Config:
    run_dir: tyro.conf.Positional[Path]
    position: str = "user_end"
    layer: int = 21  # where the follow-ups steer; only used for the printout


def main(cfg: Config) -> None:
    run = cfg.run_dir
    dirs, _ = load_directions(run / "directions.safetensors")
    f, e = dirs["fiction"], dirs["eval"]
    fnorm = f.norm(dim=-1, keepdim=True)

    eu = unit(e)
    noeval = f - (f * eu).sum(-1, keepdim=True) * eu
    noeval = unit(noeval) * fnorm

    st = ActStore(run / "acts" / "style_all")
    keys, a = st.load([cfg.position], st.index["layers"])
    x = a[:, 0]
    meta = {c["key"]: c for c in cells_for("style")}
    y = 1 - np.array([meta[k]["label"] for k in keys])  # 1 = formal (second element), like fiction's story side
    pairs = np.array([meta[k]["pair"] for k in keys])
    style_raw = diff_in_means(x, y)
    style = unit(style_raw) * fnorm
    loo = leave_one_pair_out(x, y, pairs)

    out = {"fiction_noeval": noeval, "style": style}
    info = {"source": "scripts/extra_directions.py", "position": cfg.position,
            "fiction_noeval": "fiction minus its projection on eval, rescaled to fiction's norm",
            "style": "formal minus casual (STYLE_PAIRS), rescaled to fiction's norm",
            "style_raw_norm_by_layer": style_raw.norm(dim=-1).round(decimals=3).tolist(),
            "style_leave_one_pair_out_acc": np.round(loo, 3).tolist()}
    save_file({k: v.contiguous().float() for k, v in out.items()}, run / "directions_extra.safetensors",
              metadata={"info": json.dumps(info)})

    L = cfg.layer
    def cos(u, v):
        return float(torch.nn.functional.cosine_similarity(u[L], v[L], dim=0))
    print(f"wrote {run / 'directions_extra.safetensors'}")
    print(f"at layer {L}: |fiction| = {float(fnorm[L]):.2f}, |eval| = {float(e[L].norm()):.2f}, "
          f"|style raw| = {float(style_raw[L].norm()):.2f}, style leave-one-pair-out acc = {loo[L]:.2f}")
    for name, v in out.items():
        print(f"  {name:15} " + "  ".join(f"cos({o})={cos(v, dirs[o]):+.2f}" for o in ("fiction", "eval", "refusal", "harm")))


if __name__ == "__main__":
    main(tyro.cli(Config))
