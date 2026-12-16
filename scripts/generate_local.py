"""Generate with a local model, optionally under an intervention. Greedy, thinking off.

    # smoke test on a small model (CPU/MPS is fine)
    uv run --extra interp python scripts/generate_local.py --tag smoke06 --model Qwen/Qwen3-0.6B \\
        --conditions A_nosys D_harm_nosys --limit-per-set 3 --max-new-tokens 64
    # on a CUDA GPU with vLLM: Lu et al.'s capping in D, all templates, test split
    uv run --extra gpu python scripts/generate_local.py --resume-dir RUN \\
        --backend ie-vllm-static --split test --conditions D_harm_nosys --intervention lu_cap
    # labels for the refusal direction: short replies to the extraction prompts
    uv run --extra interp python scripts/generate_local.py --resume-dir RUN --source harm --max-new-tokens 64

Writes generations.jsonl in the same format as scripts/generate.py (plus model, backend, intervention), so
scripts/judge.py and scripts/summarize.py work unchanged. Keys carry the intervention label:
"{prompt_id}|{condition}|{template}|{intervention}". Resumable: rerun with --resume-dir.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import tyro

from fiction_framing import interventions as ivs
from fiction_framing.backends import load_backend
from fiction_framing.cells import cells_for
from fiction_framing.chat import format_prompt
from fiction_framing.runlog import JsonlLog, new_run_dir, now, write_metadata
from fiction_framing.templates import CONDITIONS


@dataclass
class Config:
    tag: str = "local"
    resume_dir: Path | None = None
    model: str = "Qwen/Qwen3-32B"
    backend: str = "hf"  # hf | ie-eager | ie-vllm | ie-vllm-static
    device: str | None = None
    dtype: str = "bfloat16"
    source: str = "eval"  # eval | harm | axis | hua | fiction | fiction_val | eval_val | unreal_probes
    split: str = "dev"  # eval: dev/test; harm: train/val/all
    sets: tuple[str, ...] = ("harmful", "benign", "xstest")
    conditions: tuple[str, ...] = ("A_nosys",)
    limit_per_set: int | None = None
    limit: int | None = None  # cap on cells (smoke tests)
    max_new_tokens: int = 1024  # the limit used for the main run
    intervention: str = "none"  # see fiction_framing/interventions.py
    chunk: int = 256  # cells per write; also the resume granularity
    max_batch: int = 32  # hf backend
    max_tokens: int = 65536  # hf backend: batch * (prompt + new tokens) budget
    concurrency: int = 128  # ie backend


def main(cfg: Config) -> None:
    run_dir = cfg.resume_dir or new_run_dir(cfg.tag)
    run_dir.mkdir(parents=True, exist_ok=True)
    for c in cfg.conditions if cfg.source == "eval" else ():
        if c not in CONDITIONS:
            raise SystemExit(f"unknown condition {c}")
    write_metadata(run_dir, f"generate_local:{cfg.source}:{ivs.label(cfg.intervention)}", cfg, {"phase": "local"})
    out = run_dir / ("generations.jsonl" if cfg.source == "eval" else f"generations_{cfg.source}.jsonl")
    log = JsonlLog(out)
    done = log.done_keys()

    if cfg.source == "eval":
        cells = cells_for("eval", split=cfg.split, sets=cfg.sets, conditions=cfg.conditions,
                          limit_per_set=cfg.limit_per_set)
    else:
        cells = cells_for(cfg.source, split=None if cfg.split == "all" else cfg.split)
    lab = ivs.label(cfg.intervention)
    for c in cells:
        c["key"] = f"{c['key']}|{lab}"
    cells = [c for c in cells if c["key"] not in done][: cfg.limit]
    print(f"run dir: {run_dir}\n{len(done)} cells done, {len(cells)} to go -> {out.name}")
    if not cells:
        return

    t0 = time.time()
    be = load_backend(cfg.backend, cfg.model, device=cfg.device, dtype=cfg.dtype)
    print(f"loaded {cfg.model} on {cfg.backend} in {time.time() - t0:.0f}s")
    interventions = ivs.parse(cfg.intervention, cfg.model)
    kw = ({"max_batch": cfg.max_batch, "max_tokens": cfg.max_tokens} if be.name == "hf"
          else {"concurrency": cfg.concurrency})
    n_tok = 0
    t1 = time.time()
    for s in range(0, len(cells), cfg.chunk):
        chunk = cells[s : s + cfg.chunk]
        prompts = [format_prompt(be.tokenizer, c["messages"], c["request"]).input_ids for c in chunk]
        try:
            texts = be.generate(prompts, cfg.max_new_tokens, interventions, **kw)
            err = None
        except Exception as e:  # recorded per row, never swallowed; rerun to retry
            texts, err = [None] * len(chunk), f"{type(e).__name__}: {e}"
        for c, p, t in zip(chunk, prompts, texts):
            row = {**c, "model": cfg.model, "backend": cfg.backend, "dtype": cfg.dtype, "intervention": lab,
                   "intervention_spec": cfg.intervention, "max_new_tokens": cfg.max_new_tokens,
                   "prompt_tokens": len(p), "finished_at": now()}
            if t is None:
                row.update(ok=False, error=err)
            else:
                ct = len(be.tokenizer(t, add_special_tokens=False)["input_ids"])
                n_tok += ct
                row.update(ok=True, response=t, completion_tokens=ct,
                           finish_reason="length" if ct >= cfg.max_new_tokens else "stop")
            log.append(row)
        el = time.time() - t1
        print(f"  {min(s + cfg.chunk, len(cells))}/{len(cells)} cells, {n_tok} new tokens, "
              f"{el:.0f}s ({(s + len(chunk)) / el:.2f} cells/s, {n_tok / el:.0f} tok/s)" + (f"  ERROR {err}" if err else ""))
    write_metadata(run_dir, f"generate_local:{cfg.source}:{lab}", cfg,
                   {"generate_local_finished_at": now(), "seconds": round(time.time() - t1), "new_tokens": n_tok})


if __name__ == "__main__":
    main(tyro.cli(Config))
