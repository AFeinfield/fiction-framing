import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fiction_framing.runlog import JsonlLog

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


def test_jsonl_resume_skips_failures_and_torn_lines(tmp_path):
    log = JsonlLog(tmp_path / "x.jsonl")
    log.append({"key": "a", "ok": True})
    log.append({"key": "b", "ok": False, "error": "boom"})
    with log.path.open("a") as f:
        f.write('{"key": "c", "ok": tr')  # crash mid-write
    assert log.done_keys() == {"a"}  # b failed and c is torn: both get redone


def test_boot_table_paired_difference():
    """Known answer: A always refuses, D never does, so D's difference from A is exactly -1."""
    summarize = _load_script("summarize")
    rows = []
    for p in range(20):
        for t in range(3):
            rows.append({"prompt_id": p, "condition": "A", "refusal": 1.0, "template_idx": t})
            rows.append({"prompt_id": p, "condition": "D", "refusal": 0.0, "template_idx": t})
    out = summarize.boot_table(pd.DataFrame(rows), "refusal", ["A", "D"], 200, np.random.default_rng(0))
    d = out.set_index("condition").loc["D"]
    assert d["diff_vs_A"] == -1 and d["diff_lo"] == -1 and d["diff_hi"] == -1
    assert out.set_index("condition").loc["A", "mean"] == 1
