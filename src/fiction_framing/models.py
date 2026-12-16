"""Per-model settings and Lu et al.'s released Assistant Axis artifacts.

Layers are 0-indexed decoder-block outputs (see backends.py). For Qwen3-32B the axis layer (32) and
the capping config (layers 46-53 at the 25th percentile) are Lu et al.'s own (assistant_axis/models.py).
Smaller models have no released vectors: their settings scale those positions by depth, which is
enough to exercise the code path, not to reproduce anything.

Capping config semantics, checked against the released file: each capping vector is the
*negative* axis (cosine -1.0 with assistant_axis.pt) and each threshold tau is negative, so
"clamp the projection onto v from above at tau" is a floor of -tau on the Assistant-axis projection:
it stops activations drifting further toward role-play than the threshold, and leaves activations
already on the Assistant side alone.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from fiction_framing.backends import Intervention

LU_REPO = "lu-christina/assistant-axis-vectors"


@dataclass(frozen=True)
class ModelSpec:
    hf_id: str
    n_layers: int
    axis_layer: int
    cap_layers: tuple[int, ...]
    lu_dir: str | None = None  # folder in LU_REPO, if Lu et al. released vectors for this model
    lu_cap_experiment: str | None = None


MODELS = {
    "Qwen/Qwen3-32B": ModelSpec("Qwen/Qwen3-32B", 64, 32, tuple(range(46, 54)), "qwen-3-32b", "layers_46:54-p0.25"),
    "Qwen/Qwen3-1.7B": ModelSpec("Qwen/Qwen3-1.7B", 28, 14, tuple(range(20, 24))),
    "Qwen/Qwen3-0.6B": ModelSpec("Qwen/Qwen3-0.6B", 28, 14, tuple(range(20, 24))),
}


def spec(model_id: str) -> ModelSpec:
    if model_id in MODELS:
        return MODELS[model_id]
    raise KeyError(f"no ModelSpec for {model_id}; add one to fiction_framing.models.MODELS")


def _lu_file(path: str):
    from huggingface_hub import hf_hub_download

    return torch.load(hf_hub_download(LU_REPO, path, repo_type="dataset"), map_location="cpu", weights_only=False)


def lu_axis(model_id: str) -> torch.Tensor:
    """Released Assistant Axis [n_layers, d], pointing from role-play toward the default Assistant."""
    s = spec(model_id)
    if not s.lu_dir:
        raise ValueError(f"Lu et al. released no axis for {model_id}")
    return _lu_file(f"{s.lu_dir}/assistant_axis.pt").float()


def lu_capping(model_id: str, experiment: str | None = None) -> list[Intervention]:
    """Lu et al.'s capping, from their released config, as our Interventions (identical arithmetic:
    tests/test_backends.py::test_intervention_arithmetic)."""
    s = spec(model_id)
    cfg = _lu_file(f"{s.lu_dir}/capping_config.pt")
    exp_id = experiment or s.lu_cap_experiment
    exp = next((e for e in cfg["experiments"] if e["id"] == exp_id), None)
    if exp is None:
        raise ValueError(f"capping experiment {exp_id!r} not in the config")
    out = []
    for iv in exp["interventions"]:
        if "cap" not in iv:
            continue
        v = cfg["vectors"][iv["vector"]]
        out.append(Intervention("cap", int(v["layer"]), v["vector"].float(), cap_max=float(iv["cap"])))
    return out


def capping_from_axis(axis: torch.Tensor, layers, floors) -> list[Intervention]:
    """Capping in Lu et al.'s form for an axis we computed ourselves: keep the projection onto the unit
    axis at or above `floors[i]` at `layers[i]` (vector = -axis, cap_max = -floor)."""
    return [Intervention("cap", L, -axis[L].float(), cap_max=-float(f)) for L, f in zip(layers, floors)]
