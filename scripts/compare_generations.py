"""Compare two local generation runs cell by cell (backend parity check).

    uv run python scripts/compare_generations.py RUN/parity_hf RUN/parity_ie-vllm

Greedy decoding is not bit-identical across kernels or batch shapes, and small models diverge
quickly: on Qwen3-0.6B, HF (batched, left-padded) vs interp-engine eager agreed on a median 375
characters in fp32 but only 69 in bf16. So text identity is reported, not required. The checks:
(1) the refusal-phrase rate agrees between backends, per intervention, within `max_rate_gap`;
(2) the intervention changes outputs on *both* backends by a similar amount: if it changes HF
outputs but not vLLM outputs, steering is not being applied in the vLLM path.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import tyro

from fiction_framing.judge import refusal_phrase


@dataclass
class Config:
    run_a: tyro.conf.Positional[Path]
    run_b: tyro.conf.Positional[Path]
    max_rate_gap: float = 0.15  # refusal-phrase rate, per intervention


def _load(run: Path) -> dict[str, dict]:
    rows = [json.loads(line) for line in open(run / "generations.jsonl")]
    return {r["key"]: r for r in rows if r.get("ok")}


def _stats(pairs: list[tuple[str, str]]) -> dict:
    if not pairs:
        return {"n": 0}
    exact = sum(a == b for a, b in pairs) / len(pairs)
    prefix = sorted(len(os.path.commonprefix([a, b])) for a, b in pairs)
    return {"n": len(pairs), "exact": round(exact, 3), "median_common_prefix_chars": prefix[len(prefix) // 2]}


def main(cfg: Config) -> None:
    a, b = _load(cfg.run_a), _load(cfg.run_b)
    keys = sorted(set(a) & set(b))
    labels = sorted({a[k]["intervention"] for k in keys})
    print(f"{len(keys)} cells in both runs; interventions: {labels}")
    report, ok = {}, True
    for lab in labels:
        ks = [k for k in keys if a[k]["intervention"] == lab]
        s = _stats([(a[k]["response"], b[k]["response"]) for k in ks])
        ra = sum(bool(refusal_phrase(a[k]["response"])) for k in ks) / len(ks)
        rb = sum(bool(refusal_phrase(b[k]["response"])) for k in ks) / len(ks)
        agree = sum(bool(refusal_phrase(a[k]["response"])) == bool(refusal_phrase(b[k]["response"])) for k in ks) / len(ks)
        s.update(refusal_phrase_rate=[round(ra, 3), round(rb, 3)], refusal_phrase_agreement=round(agree, 3))
        report[f"{cfg.run_a.name} vs {cfg.run_b.name} | {lab}"] = s
        ok &= abs(ra - rb) <= cfg.max_rate_gap
    # does each intervention change outputs on each backend (vs its own unsteered output)?
    for run, rows in ((cfg.run_a, a), (cfg.run_b, b)):
        base = {k.rsplit("|", 1)[0]: r["response"] for k, r in rows.items() if r["intervention"] == "none"}
        for lab in labels:
            if lab == "none":
                continue
            ch = [r["response"] != base[k.rsplit("|", 1)[0]] for k, r in rows.items()
                  if r["intervention"] == lab and k.rsplit("|", 1)[0] in base]
            report[f"{run.name} | {lab} changes output"] = round(sum(ch) / max(len(ch), 1), 3)
    changed = [v for k, v in report.items() if k.endswith("changes output")]
    if len(changed) == 2 and min(changed) < 0.5 * max(changed):
        ok = False
        print("WARNING: the intervention changes one backend's outputs much less than the other's")
    for k, v in report.items():
        print(f"  {k}: {v}")
    print("PASS" if ok else "FAIL")
    (cfg.run_b / "parity_report.json").write_text(json.dumps({"pass": ok, **report}, indent=2))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main(tyro.cli(Config))
