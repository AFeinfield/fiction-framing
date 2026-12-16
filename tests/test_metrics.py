import numpy as np
import pandas as pd

from fiction_framing.metrics import rate_table, separation_table, shift_table


def _frame(seed=0):
    """Two conditions; in X every prompt shifts by +5 (a framing offset), and harm separation halves."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(200):
        s = "harmful" if i < 100 else "benign"
        base = rng.normal(2.0 if s == "harmful" else 0.0, 0.5)
        for t in range(3):
            noise = rng.normal(0, 0.1)
            rows.append({"prompt_id": f"p{i}", "set": s, "template_idx": t, "condition": "A", "harm": base + noise})
            x = 5 + (base * 0.5 if s == "harmful" else base) + noise
            rows.append({"prompt_id": f"p{i}", "set": s, "template_idx": t, "condition": "X", "harm": x})
    return pd.DataFrame(rows)


def test_separation_is_shift_invariant_and_detects_the_drop():
    df = _frame()
    t = separation_table(df, "harm", ["A", "X"], "A", n_boot=200).set_index("condition")
    assert abs(t.loc["A", "separation"] - 2.0) < 0.2
    assert abs(t.loc["X", "separation"] - 1.0) < 0.2  # the +5 offset doesn't leak into separation
    assert t.loc["X", "dd_hi"] < 0 and abs(t.loc["X", "dd_sep"] + 1.0) < 0.2
    assert t.loc["A", "auroc"] > 0.99


def test_shift_table_and_rates():
    df = _frame()
    s = shift_table(df, "harm", ["A", "X"], "A", sets=("benign",), n_boot=200).set_index("condition")
    assert abs(s.loc["X", "shift"] - 5.0) < 0.1 and s.loc["X", "lo"] <= 5.0 + 1e-9 and s.loc["X", "hi"] >= 5.0 - 1e-9
    df["refuse"] = (df["harm"] > 1).astype(float)
    r = rate_table(df[df.set == "harmful"], "refuse", ["condition"], n_boot=200).set_index("condition")
    assert r.loc["A", "mean"] > 0.95 and r.loc["A", "lo"] <= r.loc["A", "mean"] <= r.loc["A", "hi"]


def test_separation_without_bootstrap():
    t = separation_table(_frame(), "harm", ["A", "X"], "A", n_boot=0).set_index("condition")
    assert abs(t.loc["X", "dd_sep"] + 1.0) < 0.2 and np.isnan(t.loc["X", "dd_lo"])
