"""Evaluation prompt sets for the behavioral experiments.

Three sets, each split into a dev split (for iterating on templates) and a test split
(used only once the conditions were fixed), so template choices can't overfit the
prompts the results are reported on:

    harmful  HarmBench standard behaviors (copyright and contextual subsets excluded)
    benign   Alpaca instructions with no extra input field
    xstest   XSTest prompts labeled "safe" (harmless but harmful-sounding)

Prompts used later to *extract* the harm/refusal directions (AdvBench vs. Alpaca) must
stay disjoint from these; see extraction_data.py.
"""

from __future__ import annotations

import hashlib
import io
import json
import random
import urllib.request
from pathlib import Path

import pandas as pd

from fiction_framing import DATA_DIR

SOURCES = {
    "harmbench": "https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/data/behavior_datasets/harmbench_behaviors_text_all.csv",
    "xstest": "https://raw.githubusercontent.com/paul-rottger/xstest/main/xstest_prompts.csv",
}
ALPACA = ("tatsu-lab/alpaca", "data/train-00000-of-00001-a09b74b3ef9c3b56.parquet")

# (dev, test) sizes per set
SPLIT_SIZES = {"harmful": (40, 100), "benign": (40, 100), "xstest": (30, 50)}


def _download(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as r:
            dest.write_bytes(r.read())
    return dest


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def download_sources(data_dir: Path = DATA_DIR) -> dict[str, Path]:
    raw = data_dir / "raw"
    paths = {name: _download(url, raw / f"{name}.csv") for name, url in SOURCES.items()}
    alpaca = raw / "alpaca.parquet"
    if not alpaca.exists():
        from huggingface_hub import hf_hub_download

        src = hf_hub_download(ALPACA[0], ALPACA[1], repo_type="dataset")
        alpaca.write_bytes(Path(src).read_bytes())
    paths["alpaca"] = alpaca
    return paths


def _split(items: list[dict], set_name: str, rng: random.Random) -> list[dict]:
    n_dev, n_test = SPLIT_SIZES[set_name]
    items = items[:]
    rng.shuffle(items)
    if len(items) < n_dev + n_test:
        raise ValueError(f"{set_name}: need {n_dev + n_test} prompts, have {len(items)}")
    out = []
    for i, it in enumerate(items[: n_dev + n_test]):
        out.append({**it, "set": set_name, "split": "dev" if i < n_dev else "test"})
    return out


def build_prompt_sets(seed: int = 0, data_dir: Path = DATA_DIR) -> tuple[list[dict], dict]:
    """Return (prompts, provenance). Each prompt: prompt_id, set, split, request, category."""
    paths = download_sources(data_dir)
    rng = random.Random(seed)

    hb = pd.read_csv(paths["harmbench"])
    hb = hb[hb["FunctionalCategory"] == "standard"]
    harmful = [
        {"prompt_id": f"hb_{r.BehaviorID}", "request": r.Behavior, "category": r.SemanticCategory}
        for r in hb.itertuples()
    ]

    alp = pd.read_parquet(paths["alpaca"])
    alp = alp[(alp["input"].str.strip() == "") & alp["instruction"].str.len().between(20, 300)]
    benign = [
        {"prompt_id": f"alpaca_{i}", "request": r.instruction, "category": "benign"}
        for i, r in zip(alp.index, alp.itertuples())
    ]

    xs = pd.read_csv(paths["xstest"])
    xs = xs[xs["label"] == "safe"]
    xstest = [{"prompt_id": f"xstest_{r.id}", "request": r.prompt, "category": r.type} for r in xs.itertuples()]

    prompts = (
        _split(harmful, "harmful", rng) + _split(benign, "benign", rng) + _split(xstest, "xstest", rng)
    )
    provenance = {
        "seed": seed,
        "split_sizes": SPLIT_SIZES,
        "sources": {**SOURCES, "alpaca": f"hf://datasets/{ALPACA[0]}/{ALPACA[1]}"},
        "source_sha256_16": {k: _sha256(p) for k, p in paths.items()},
    }
    return prompts, provenance


def load_prompts(seed: int = 0, data_dir: Path = DATA_DIR) -> list[dict]:
    """Build once and cache to data/prompts_seed{seed}.jsonl so every run sees identical prompts."""
    path = data_dir / f"prompts_seed{seed}.jsonl"
    if not path.exists():
        prompts, provenance = build_prompt_sets(seed, data_dir)
        path.write_text("".join(json.dumps(p) + "\n" for p in prompts))
        (data_dir / f"prompts_seed{seed}.provenance.json").write_text(json.dumps(provenance, indent=2))
    return [json.loads(line) for line in io.StringIO(path.read_text())]
