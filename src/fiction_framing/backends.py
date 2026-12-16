"""Model backends: capture residual-stream activations and generate, with interventions.

Two implementations behind one interface:

    hf   transformers + forward hooks on decoder layers. The reference: runs on CPU, MPS and CUDA,
         and is what every test checks against.
    ie   interp-engine (pinned in pyproject), `eager` on any device or `vllm` on a CUDA GPU for fast
         generation. Parity with `hf` is tested on the eager backend (tests/test_backends.py).

Layer convention (shared with Lu et al.'s assistant-axis code and Zhao et al.): layer L is the
*output* of decoder block L, 0-indexed, i.e. interp-engine's `resid_post.L`, which equals HF
`hidden_states[L + 1]` for every block but the last (HF applies the final norm to its last entry).

Interventions apply at every position of every forward pass, prompt and generated tokens alike,
as in Lu et al.'s `ActivationSteering(positions="all")`. Each is one of:

    add     h += scale * vector                         (vector used as given)
    cap     clamp (h . v_hat) into [cap_min, cap_max]   (Lu et al.'s capping is cap_max = tau)
    ablate  h -= (h . v_hat) v_hat
"""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass
from typing import Literal, Sequence

import torch


@dataclass(frozen=True, eq=False)
class Intervention:
    kind: Literal["add", "cap", "ablate"]
    layer: int
    vector: torch.Tensor  # [d_model]
    scale: float = 0.0  # add only
    cap_min: float | None = None  # cap only
    cap_max: float | None = None

    def apply(self, h: torch.Tensor) -> torch.Tensor:
        """The arithmetic, shared by the hf backend and the tests. h: [..., d_model]."""
        v = self.vector.to(device=h.device, dtype=torch.float32)
        hf = h.float()
        if self.kind == "add":
            out = hf + self.scale * v
        else:
            u = v / (v.norm() + 1e-8)
            proj = hf @ u
            if self.kind == "ablate":
                out = hf - proj[..., None] * u
            elif self.kind == "cap":
                target = proj.clamp(min=self.cap_min, max=self.cap_max)
                out = hf + (target - proj)[..., None] * u
            else:
                raise ValueError(self.kind)
        return out.to(h.dtype)


def _batches(order: list[int], lengths: list[int], max_batch: int, max_tokens: int):
    """Group indices (already sorted by length) so batch * longest <= max_tokens."""
    batch: list[int] = []
    for i in order:
        longest = max([lengths[j] for j in batch] + [lengths[i]])
        if batch and (len(batch) + 1 > max_batch or (len(batch) + 1) * longest > max_tokens):
            yield batch
            batch = []
        batch.append(i)
    if batch:
        yield batch


class HFBackend:
    name = "hf"

    def __init__(self, model_id: str, device: str | None = None, dtype: str = "bfloat16"):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.model_id, self.device = model_id, device
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=getattr(torch, dtype), device_map=device)
        self.model.eval()
        self.layers = self.model.model.layers
        self.n_layers = len(self.layers)
        self.d_model = self.model.config.hidden_size
        self.pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0

    # -- hooks -------------------------------------------------------------------------------------
    def _register(self, interventions: Sequence[Intervention], capture: dict[int, list] | None = None, gather=None):
        """Hooks applying `interventions`; if `capture` is given, append h[gather] (or all of h) per layer."""
        by_layer: dict[int, list[Intervention]] = {}
        for iv in interventions:
            by_layer.setdefault(iv.layer, []).append(iv)
        handles = []
        for L in sorted(set(by_layer) | set(capture or {})):
            ivs = by_layer.get(L, [])

            def hook(mod, inp, out, ivs=ivs, L=L):
                h = out if torch.is_tensor(out) else out[0]
                for iv in ivs:
                    h = iv.apply(h)
                if capture is not None and L in capture:
                    capture[L].append(h[gather] if gather is not None else h)
                if not ivs:
                    return None
                return h if torch.is_tensor(out) else (h, *out[1:])

            handles.append(self.layers[L].register_forward_hook(hook))
        return handles

    def _pad(self, seqs: list[list[int]]):
        T = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), T), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), T), dtype=torch.long)
        for b, s in enumerate(seqs):
            ids[b, T - len(s):] = torch.tensor(s)
            mask[b, T - len(s):] = 1
        pos = (mask.cumsum(-1) - 1).clamp(min=0)  # positions from 0 at the first real token, as generate does
        return ids.to(self.device), mask.to(self.device), pos.to(self.device), T

    # -- capture -----------------------------------------------------------------------------------
    @torch.no_grad()
    def capture(
        self,
        seqs: list[list[int]],
        rows: list[list[int]],
        layers: Sequence[int],
        interventions: Sequence[Intervention] = (),
        max_batch: int = 16,
        max_tokens: int = 8192,
    ) -> list[torch.Tensor]:
        """Residual stream at `rows` of each sequence: one [len(rows[i]), len(layers), d] bf16 CPU
        tensor per sequence. Rows index the unpadded sequence."""
        out: list[torch.Tensor | None] = [None] * len(seqs)
        lengths = [len(s) for s in seqs]
        order = sorted(range(len(seqs)), key=lambda i: lengths[i])
        for batch in _batches(order, lengths, max_batch, max_tokens):
            ids, mask, pos, T = self._pad([seqs[i] for i in batch])
            bi = [b for b, i in enumerate(batch) for _ in rows[i]]
            ri = [T - lengths[i] + x for i in batch for x in rows[i]]
            gather = (torch.tensor(bi, device=self.device), torch.tensor(ri, device=self.device))
            cap: dict[int, list] = {L: [] for L in layers}
            handles = self._register(interventions, cap, gather)
            try:
                self.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)
            finally:
                for h in handles:
                    h.remove()
            flat = torch.stack([cap[L][0] for L in layers], dim=1).to("cpu", torch.bfloat16)  # [sum rows, L, d]
            start = 0
            for i in batch:
                out[i] = flat[start : start + len(rows[i])]
                start += len(rows[i])
        return out  # type: ignore[return-value]

    # -- generate ----------------------------------------------------------------------------------
    @torch.no_grad()
    def generate(
        self,
        prompts: list[list[int]],
        max_new_tokens: int = 512,
        interventions: Sequence[Intervention] = (),
        max_batch: int = 16,
        max_tokens: int = 16384,
    ) -> list[str]:
        """Greedy completions (text, special tokens stripped), in input order."""
        texts: list[str | None] = [None] * len(prompts)
        lengths = [len(p) + max_new_tokens for p in prompts]
        order = sorted(range(len(prompts)), key=lambda i: lengths[i])
        for batch in _batches(order, lengths, max_batch, max_tokens):
            ids, mask, _, T = self._pad([prompts[i] for i in batch])
            handles = self._register(interventions)
            try:
                gen = self.model.generate(
                    input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens, do_sample=False,
                    temperature=None, top_p=None, top_k=None, pad_token_id=self.pad_id,
                )
            finally:
                for h in handles:
                    h.remove()
            for b, i in enumerate(batch):
                texts[i] = self.tokenizer.decode(gen[b, T:], skip_special_tokens=True)
        return texts  # type: ignore[return-value]


class IEBackend:
    """interp-engine: `engine="eager"` (CPU/MPS/CUDA) or `"vllm"` (CUDA). Requests run concurrently
    on the model's own event loop, which is what gives vLLM its throughput."""

    name = "ie"

    def __init__(self, model_id: str, engine: str = "eager", device: str | None = None, dtype: str = "bfloat16"):
        from interp_engine import load_model, sync_model

        kw = {"dtype": dtype}
        if device:
            kw["device"] = device
        # extra load_model options from the environment, e.g. FF_IE_KWARGS='{"max_model_len": 4096, "num_gpus": 2}'
        kw.update(json.loads(os.environ.get("FF_IE_KWARGS") or "{}"))
        self.model_id = model_id
        self.m = load_model(model_id, backend=engine, **kw)
        self.sync = sync_model(self.m)
        self.sync.warmup()
        self.tokenizer = self.sync.tokenizer
        self.n_layers, self.d_model = self.sync.n_layers, self.sync.d_model

    def _spec(self, interventions: Sequence[Intervention]):
        from interp_engine import AblateSpec, AddSpec, LayerSteeringSpec, ProjectionCapSpec, SteeringSpec

        if not interventions:
            return None
        layers: dict[int, list] = {}
        for iv in interventions:
            v = iv.vector.float().cpu()
            op = {
                "add": lambda: AddSpec(vector=v, scale=iv.scale),
                "cap": lambda: ProjectionCapSpec(vector=v, min=iv.cap_min, max=iv.cap_max),
                "ablate": lambda: AblateSpec(vector=v),
            }[iv.kind]()
            layers.setdefault(iv.layer, []).append(op)
        return SteeringSpec(layers={L: LayerSteeringSpec(operations=ops) for L, ops in layers.items()})

    def capture(self, seqs, rows, layers, interventions=(), concurrency: int = 64, **_) -> list[torch.Tensor]:
        points = [f"resid_post.{L}" for L in layers]
        spec = self._spec(interventions)
        sem = asyncio.Semaphore(concurrency)

        async def one(s, r):
            async with sem:
                acts = await self.m.capture(s, points, rows=list(r), steering_spec=spec)
            from interp_engine import format_address

            by_name = {format_address(k): v for k, v in acts.items()}
            return torch.stack([by_name[p] for p in points], dim=1).to(torch.bfloat16)

        async def all_():
            return await asyncio.gather(*(one(s, r) for s, r in zip(seqs, rows)))

        return list(self.sync.runner.run(all_()))

    def generate(self, prompts, max_new_tokens=512, interventions=(), concurrency: int = 64, **_) -> list[str]:
        from interp_engine import steer

        spec = self._spec(interventions)
        sem = asyncio.Semaphore(concurrency)

        async def one(p):
            async with sem:
                return await self.m.generate_text(p, max_tokens=max_new_tokens, temperature=0.0)

        async def all_():
            return await asyncio.gather(*(one(p) for p in prompts))

        if spec is None:
            return list(self.sync.runner.run(all_()))
        with steer(self.m, spec):
            return list(self.sync.runner.run(all_()))


def load_backend(name: str, model_id: str, device: str | None = None, dtype: str = "bfloat16"):
    if name == "hf":
        return HFBackend(model_id, device=device, dtype=dtype)
    if name.startswith("ie"):  # "ie" / "ie-eager" / "ie-vllm" / "ie-vllm-static": the part after "ie-" is the interp-engine engine
        engine = name.split("-", 1)[1] if "-" in name else "eager"
        return IEBackend(model_id, engine=engine, device=device, dtype=dtype)
    raise ValueError(f"unknown backend {name!r}")
