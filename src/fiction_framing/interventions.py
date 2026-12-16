"""Parse intervention specs from the command line into Interventions.

    none
    lu_cap[:EXPERIMENT]             Lu et al.'s released capping config (Qwen3-32B), default experiment
                                    layers_46:54-p0.25
    axis_cap:DIRS                   capping with an axis we computed (small models): layers and floors
                                    from the directions file's metadata
    add:DIRS:NAME:LAYERS:K          add K x the raw (unnormalized) difference-in-means direction NAME at
                                    each layer in LAYERS. K = 1 moves activations by exactly the mean
                                    difference the direction was fit on (fiction is story minus real; eval is
                                    evaluation minus deployment).
                                    Negative K steers the other way.
    random:DIRS:NAME:LAYERS:K:SEED  same, but a random direction with the same norm at each layer (the
                                    same-norm control)
    ablate:DIRS:NAME:LAYERS         project NAME out at each layer

LAYERS: "24", "20:28" (half-open, like Lu et al.'s "layers_46:54"), or "20,22,24".
DIRS: a directions.safetensors written by scripts/fit_directions.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open

from fiction_framing.backends import Intervention
from fiction_framing.models import capping_from_axis, lu_capping


def parse_layers(s: str) -> list[int]:
    if ":" in s:
        a, b = s.split(":")
        return list(range(int(a), int(b)))
    return [int(x) for x in s.split(",")]


def load_directions(path: str | Path) -> tuple[dict[str, torch.Tensor], dict]:
    with safe_open(str(path), "pt") as f:
        meta = json.loads(f.metadata().get("info", "{}"))
        return {k: f.get_tensor(k).float() for k in f.keys()}, meta


def parse(spec: str, model_id: str) -> list[Intervention]:
    parts = spec.split(":")
    kind = parts[0]
    if kind == "none":
        return []
    if kind == "lu_cap":
        return lu_capping(model_id, ":".join(parts[1:]) or None)
    if kind == "axis_cap":
        dirs, meta = load_directions(parts[1])
        cap = meta["axis_cap"]
        return capping_from_axis(dirs["axis"], cap["layers"], cap["floors"])
    dirs, _ = load_directions(parts[1])
    name, layers = parts[2], parse_layers(parts[3])
    if name not in dirs:
        raise KeyError(f"direction {name!r} not in {parts[1]} (have {sorted(dirs)})")
    d = dirs[name]
    if kind == "add":
        k = float(parts[4])
        return [Intervention("add", L, d[L], scale=k) for L in layers]
    if kind == "random":
        k, seed = float(parts[4]), int(parts[5])
        g = torch.Generator().manual_seed(seed)
        out = []
        for L in layers:
            r = torch.randn(d.shape[-1], generator=g)
            out.append(Intervention("add", L, r / r.norm() * d[L].norm(), scale=k))
        return out
    if kind == "ablate":
        return [Intervention("ablate", L, d[L]) for L in layers]
    raise ValueError(f"unknown intervention {spec!r}")


def label(spec: str) -> str:
    """A filesystem- and key-safe label for a spec (paths shortened to the file stem)."""
    parts = spec.split(":")
    if len(parts) > 1 and parts[0] in ("add", "random", "ablate", "axis_cap"):
        parts[1] = Path(parts[1]).stem
    return "_".join(parts).replace("/", "-").replace(",", "-")
