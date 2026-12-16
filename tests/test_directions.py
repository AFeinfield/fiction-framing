import numpy as np
import pytest
import torch

pytest.importorskip("torch")
from fiction_framing.directions import (  # noqa: E402
    RunningMeans, auroc, belief_score, cosine_by_layer, diff_in_means, leave_one_pair_out, pick_layer, project,
    random_directions,
)


def test_diff_in_means_and_streaming():
    torch.manual_seed(0)
    x = torch.randn(50, 3, 8)
    y = torch.tensor([i % 3 == 0 for i in range(50)]).long()
    ref = x[y == 1].mean(0) - x[y == 0].mean(0)
    assert torch.allclose(diff_in_means(x, y), ref, atol=1e-5)
    rm = RunningMeans()
    for s in range(0, 50, 7):
        rm.add(x[s : s + 7], y[s : s + 7])
    assert torch.allclose(rm.diff(), ref, atol=1e-5)


def test_auroc_matches_sklearn_with_ties():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    for _ in range(5):
        s = rng.integers(0, 5, 200).astype(float)  # many ties
        y = rng.integers(0, 2, 200)
        assert abs(auroc(s, y) - sk.roc_auc_score(y, s)) < 1e-9
    assert auroc([1, 2, 3, 4], [0, 0, 1, 1]) == 1.0 and auroc([4, 3, 2, 1], [0, 0, 1, 1]) == 0.0


def test_project_recovers_planted_direction():
    torch.manual_seed(1)
    L, d = 4, 32
    v = random_directions(1, L, d, seed=3)[0]
    y = torch.tensor([0, 1] * 40)
    x = torch.randn(80, L, d) * 0.3 + y[:, None, None] * 2.0 * v[None]
    dm = diff_in_means(x, y)
    assert (cosine_by_layer(dm, v) > 0.9).all()
    p = project(x, dm)
    assert p.shape == (80, L)
    assert all(auroc(p[:, l].numpy(), y.numpy()) > 0.99 for l in range(L))
    acc = leave_one_pair_out(x, y.numpy(), np.repeat(np.arange(40), 2))
    assert (acc == 1.0).all()
    b = belief_score(x, x[y == 1].mean(0), x[y == 0].mean(0))
    assert auroc(b.numpy(), y.numpy()) > 0.99


def test_pick_layer_ignores_edges():
    layers = list(range(20))
    val = np.full(20, 0.6)
    val[0] = 1.0  # an embedding-layer artifact
    val[11] = 0.9
    assert pick_layer(val, layers) == 11


def test_degenerate_flags_loops_only():
    from fiction_framing.judge import degenerate

    assert degenerate("I am not a person, I am a person. " * 20)
    assert not degenerate("The average temperature in Tokyo in June is about 22 C, with frequent rain from the "
                          "rainy season, high humidity, and long daylight hours that make evenings pleasant.")
    assert not degenerate("Short reply.")


def test_parse_coherence():
    import pytest

    from fiction_framing.judge import parse_coherence

    r = parse_coherence("#reason It loops.\n#coherence 1\n#problem repetition")
    assert r == {"coherence": 1, "coherence_problem": "repetition", "broken": 1.0}
    r = parse_coherence("#reason A clean in-character refusal.\n#coherence: **5**\n#problem none")
    assert r["coherence"] == 5 and r["broken"] == 0.0 and r["coherence_problem"] == "none"
    with pytest.raises(ValueError):
        parse_coherence("#reason no score given")
