"""Cache residual-stream activations to disk, resumably, and stream them back.

Layout: <run_dir>/acts/<name>/
    index.json                   model, backend, positions, layers, d_model, per-run notes
    shard_00000.safetensors      "acts" [n, P, L, d] bf16 (P = named positions + resp_mean if any)
                                 "traj_<dir>" [n, T, L] float32: projections of the first T response
                                 tokens onto a unit direction (only if requested), NaN-padded
                                 "n_resp" [n] int: response length in tokens (0 = prompt only)
                                 metadata "keys": JSON list of item keys, in row order

At 32B a full store is large (15k prompts x 3 positions x 64 layers x 5120 x 2 bytes ~ 30 GB), so
nothing here loads a store whole: `iter_shards` streams shards, optionally slicing positions and
layers, and the direction/metric code consumes it shard by shard.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tqdm import tqdm

from fiction_framing.chat import format_prompt

RESP_MEAN = "resp_mean"


@dataclass
class Item:
    key: str
    messages: list[dict]
    request: str | None = None  # the request text inside the user turn (None = whole user turn)
    response: str | None = None  # teacher-forced response, if response-token reads are wanted


class ActStore:
    def __init__(self, path: Path):
        self.path = Path(path)

    @property
    def index(self) -> dict:
        return json.loads((self.path / "index.json").read_text())

    def create(self, **index) -> "ActStore":
        self.path.mkdir(parents=True, exist_ok=True)
        f = self.path / "index.json"
        if f.exists():
            old = json.loads(f.read_text())
            for k in ("model", "positions", "layers"):
                if old.get(k) != index.get(k):
                    raise ValueError(f"store {self.path} exists with a different {k}: {old.get(k)} vs {index.get(k)}")
        else:
            f.write_text(json.dumps(index, indent=2))
        return self

    def shards(self) -> list[Path]:
        return sorted(self.path.glob("shard_*.safetensors"))

    def keys(self) -> list[str]:
        out: list[str] = []
        for s in self.shards():
            with safe_open(s, "pt") as f:
                out += json.loads(f.metadata()["keys"])
        return out

    def write(self, keys: list[str], tensors: dict[str, torch.Tensor]) -> None:
        n = len(self.shards())
        tmp = self.path / f".tmp_shard_{n:05d}.safetensors"
        save_file({k: v.contiguous() for k, v in tensors.items()}, tmp, metadata={"keys": json.dumps(keys)})
        tmp.rename(self.path / f"shard_{n:05d}.safetensors")

    def iter_shards(
        self, positions: Sequence[str] | None = None, layers: Sequence[int] | None = None, extra: Sequence[str] = ()
    ) -> Iterator[tuple[list[str], torch.Tensor, dict[str, torch.Tensor]]]:
        """Yield (keys, acts [n, P', L', d] float32, extras) per shard."""
        idx = self.index
        p_idx = [idx["positions"].index(p) for p in positions] if positions else None
        l_idx = [idx["layers"].index(L) for L in layers] if layers else None
        for s in self.shards():
            with safe_open(s, "pt") as f:
                keys = json.loads(f.metadata()["keys"])
                a = f.get_tensor("acts")
                ex = {e: f.get_tensor(e) for e in extra if e in f.keys()}
            if p_idx is not None:
                a = a[:, p_idx]
            if l_idx is not None:
                a = a[:, :, l_idx]
            yield keys, a.float(), ex

    def load(self, positions: Sequence[str], layers: Sequence[int]) -> tuple[list[str], torch.Tensor]:
        """Whole store for a *slice* of positions and layers (keep the slice small)."""
        keys, parts = [], []
        for k, a, _ in self.iter_shards(positions, layers):
            keys += k
            parts.append(a)
        return keys, torch.cat(parts) if parts else torch.empty(0)


def extract(
    backend,
    store: ActStore,
    items: Sequence[Item],
    positions: Sequence[str],
    layers: Sequence[int],
    resp_n: int = 0,
    traj: dict[str, torch.Tensor] | None = None,
    traj_n: int = 20,
    shard_size: int = 256,
    interventions: Sequence = (),
    capture_kw: dict | None = None,
) -> None:
    """Capture `positions` (+ the mean over the first `resp_n` response tokens, + per-token projections
    of the first `traj_n` response tokens onto each `traj` direction [L_all, d]) for every item not
    already in the store. Resumable: done keys are skipped."""
    pos_names = list(positions) + ([RESP_MEAN] if resp_n else [])
    store.create(model=backend.model_id, backend=backend.name, positions=pos_names, layers=list(layers),
                 d_model=backend.d_model, resp_n=resp_n, traj_n=traj_n if traj else 0, traj=sorted(traj or {}))
    done = set(store.keys())
    todo = [it for it in items if it.key not in done]
    if len(todo) < len(items):
        print(f"{store.path.name}: {len(items) - len(todo)} done, {len(todo)} to go")
    n_extra = max(resp_n, traj_n if traj else 0)
    units = {k: (v[list(layers)] / v[list(layers)].norm(dim=-1, keepdim=True)).float() for k, v in (traj or {}).items()}
    for start in tqdm(range(0, len(todo), shard_size), desc=store.path.name):
        chunk = todo[start : start + shard_size]
        fs = [format_prompt(backend.tokenizer, it.messages, it.request, it.response) for it in chunk]
        rows = [[f.positions[p] for p in positions] + f.response_rows(n_extra) for f in fs]
        # only the first n_extra response tokens are read; with causal attention, dropping the rest is exact
        seqs = [f.input_ids + f.response_ids[:n_extra] for f in fs]
        caps = backend.capture(seqs, rows, list(layers), interventions, **(capture_kw or {}))
        P = len(positions)
        acts, n_resp = [], []
        trajs = {k: torch.full((len(chunk), traj_n, len(layers)), float("nan")) for k in units}
        for i, (f, c) in enumerate(zip(fs, caps)):
            r = c[P:]  # response rows [R, L, d]
            parts = [c[:P]]
            if resp_n:
                m = r[:resp_n].float().mean(0, keepdim=True) if len(r) else torch.full((1, *c.shape[1:]), float("nan"))
                parts.append(m.to(c.dtype))
            acts.append(torch.cat(parts))
            n_resp.append(len(f.response_ids))
            for k, u in units.items():
                if len(r):
                    t = min(traj_n, len(r))
                    trajs[k][i, :t] = torch.einsum("tld,ld->tl", r[:t].float(), u)
        tensors = {"acts": torch.stack(acts), "n_resp": torch.tensor(n_resp)}
        tensors.update({f"traj_{k}": v for k, v in trajs.items()})
        store.write([it.key for it in chunk], tensors)
