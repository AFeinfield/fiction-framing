"""Cache activations for a set of cells.

    # extraction sets for directions (prompt positions only)
    uv run --extra interp python scripts/extract.py RUN --model Qwen/Qwen3-0.6B --source harm --split all
    uv run --extra interp python scripts/extract.py RUN --model Qwen/Qwen3-0.6B --source hua
    # evaluation conditions, with the first 20 response tokens teacher-forced from a local generation
    # run and the Assistant-axis trajectory over them
    uv run --extra interp python scripts/extract.py RUN --source eval --split test \\
        --conditions A_nosys D_harm_nosys --generations RUN/generations.jsonl --traj lu_axis

Stores go to RUN/acts/<name>/ (default name: <source>_<split>). Resumable.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import tyro

from fiction_framing.activations import ActStore, Item, extract
from fiction_framing.backends import load_backend
from fiction_framing.cells import cells_for
from fiction_framing.interventions import label, load_directions, parse, parse_layers
from fiction_framing.models import lu_axis
from fiction_framing.runlog import JsonlLog, now, write_metadata


@dataclass
class Config:
    run_dir: tyro.conf.Positional[Path]
    model: str = "Qwen/Qwen3-32B"
    backend: str = "hf"
    device: str | None = None
    dtype: str = "bfloat16"
    source: str = "eval"
    split: str = "dev"
    sets: tuple[str, ...] = ("harmful", "benign", "xstest")
    conditions: tuple[str, ...] = ("A_nosys",)
    limit_per_set: int | None = None
    name: str | None = None
    positions: tuple[str, ...] = ("inst", "inst_word", "user_end", "asst", "last")
    layers: str = "all"  # "all" or a layer spec (see interventions.parse_layers)
    generations: Path | None = None  # teacher-force responses from this generations*.jsonl
    response_intervention: str = "none"  # which intervention's responses to use
    resp_n: int = 20  # mean over the first resp_n response tokens (only with --generations)
    traj: tuple[str, ...] = ()  # "lu_axis" and/or "DIRS:NAME": per-token projections of the first traj_n response tokens
    traj_n: int = 20
    intervention: str = "none"  # capture under an intervention (e.g. to check capping took effect)
    shard_size: int = 256
    max_batch: int = 16
    max_tokens: int = 16384


def main(cfg: Config) -> None:
    if cfg.source == "eval":
        cells = cells_for("eval", split=cfg.split, sets=cfg.sets, conditions=cfg.conditions,
                          limit_per_set=cfg.limit_per_set)
    else:
        cells = cells_for(cfg.source, split=None if cfg.split == "all" else cfg.split)
    responses: dict[str, str] = {}
    if cfg.generations:
        lab = label(cfg.response_intervention)
        for g in JsonlLog(cfg.generations).read():
            if g.get("ok") and g.get("intervention", "none") == lab:
                responses[g["key"].rsplit("|", 1)[0] if g["key"].endswith(f"|{lab}") else g["key"]] = g["response"]
        missing = sum(c["key"] not in responses for c in cells)
        print(f"teacher-forcing {len(cells) - missing}/{len(cells)} cells ({missing} without a response: prompt only)")
    items = [Item(c["key"], c["messages"], c["request"], responses.get(c["key"])) for c in cells]

    t0 = time.time()
    be = load_backend(cfg.backend, cfg.model, device=cfg.device, dtype=cfg.dtype)
    layers = list(range(be.n_layers)) if cfg.layers == "all" else parse_layers(cfg.layers)
    traj = {}
    for t in cfg.traj:
        if t == "lu_axis":
            traj["lu_axis"] = lu_axis(cfg.model)
        else:
            path, nm = t.rsplit(":", 1)
            traj[nm] = load_directions(path)[0][nm]
    name = cfg.name or (f"{cfg.source}_{cfg.split}" + ("" if cfg.intervention == "none" else f"__{label(cfg.intervention)}"))
    store = ActStore(cfg.run_dir / "acts" / name)
    write_metadata(cfg.run_dir, f"extract:{name}", cfg, {"phase": "local"})
    print(f"{name}: {len(items)} items, {len(layers)} layers, positions {list(cfg.positions)}")
    extract(be, store, items, cfg.positions, layers, resp_n=cfg.resp_n if responses else 0, traj=traj or None,
            traj_n=cfg.traj_n, shard_size=cfg.shard_size, interventions=parse(cfg.intervention, cfg.model),
            capture_kw={"max_batch": cfg.max_batch, "max_tokens": cfg.max_tokens} if be.name == "hf" else None)
    el = time.time() - t0
    write_metadata(cfg.run_dir, f"extract:{name}", cfg, {f"extract_{name}_finished_at": now(), f"extract_{name}_seconds": round(el)})
    print(f"done in {el:.0f}s ({len(items) / max(el, 1e-9):.1f} items/s incl. load)")


if __name__ == "__main__":
    main(tyro.cli(Config))
