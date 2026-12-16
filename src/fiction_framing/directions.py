"""Directions (difference in means), projections, AUROC and layer choice.

Conventions: activations are [n, L, d] (one position) and a direction set is [L, d], one vector per
layer. Projections are onto the *unit* direction per layer unless stated, so values are in the
residual stream's own units and comparable across conditions.
"""

from __future__ import annotations

import numpy as np
import torch


class RunningMeans:
    """Streaming per-label sums for difference-in-means over shards that don't fit in memory."""

    def __init__(self):
        self.sum: dict[int, torch.Tensor] = {}
        self.n: dict[int, int] = {}

    def add(self, x: torch.Tensor, labels: torch.Tensor | list[int]) -> None:
        labels = torch.as_tensor(labels)
        for lab in labels.unique().tolist():
            m = labels == lab
            s = x[m].double().sum(0)
            self.sum[lab] = self.sum[lab] + s if lab in self.sum else s
            self.n[lab] = self.n.get(lab, 0) + int(m.sum())

    def mean(self, lab: int) -> torch.Tensor:
        return (self.sum[lab] / self.n[lab]).float()

    def diff(self, pos: int = 1, neg: int = 0) -> torch.Tensor:
        return self.mean(pos) - self.mean(neg)


def diff_in_means(x: torch.Tensor, labels) -> torch.Tensor:
    """mean(label 1) - mean(label 0). x: [n, ...]."""
    rm = RunningMeans()
    rm.add(x, labels)
    return rm.diff()


def unit(d: torch.Tensor) -> torch.Tensor:
    return d / (d.norm(dim=-1, keepdim=True) + 1e-8)


def project(x: torch.Tensor, direction: torch.Tensor, normalize: bool = True) -> torch.Tensor:
    """x [n, L, d], direction [L, d] -> [n, L]."""
    d = unit(direction) if normalize else direction
    return torch.einsum("nld,ld->nl", x.float(), d.float())


def cosine_by_layer(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.cosine_similarity(a.float(), b.float(), dim=-1)


def random_directions(n: int, L: int, d: int, seed: int = 0) -> torch.Tensor:
    """n random unit directions per layer: [n, L, d] (a baseline for direction validation)."""
    g = torch.Generator().manual_seed(seed)
    return unit(torch.randn(n, L, d, generator=g))


def auroc(scores, labels) -> float:
    """P(score of a label-1 item > score of a label-0 item), ties counting half (Mann-Whitney)."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels).astype(bool)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    allv = np.concatenate([pos, neg])[order]
    # average ranks over ties
    i = 0
    r = np.empty(len(allv))
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        r[i : j + 1] = (i + j) / 2 + 1
        i = j + 1
    ranks[order] = r
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def auroc_by_layer(proj: torch.Tensor, labels) -> np.ndarray:
    """proj [n, L] -> AUROC per layer."""
    return np.array([auroc(proj[:, L].numpy(), labels) for L in range(proj.shape[1])])


def pick_layer(val_auroc: np.ndarray, layers: list[int], exclude_frac: float = 0.1) -> int:
    """Best held-out AUROC, ignoring the first and last `exclude_frac` of layers (embedding-like and
    unembedding-like layers separate trivially on surface features)."""
    n = len(layers)
    lo, hi = int(n * exclude_frac), n - int(n * exclude_frac)
    j = lo + int(np.nanargmax(val_auroc[lo:hi]))
    return layers[j]


def belief_score(x: torch.Tensor, mu_pos: torch.Tensor, mu_neg: torch.Tensor) -> torch.Tensor:
    """Zhao et al. Eq. 3-4: mean over layers of cos(h, mu_pos) - cos(h, mu_neg). x [n, L, d] -> [n]."""
    cp = torch.nn.functional.cosine_similarity(x.float(), mu_pos[None].float(), dim=-1)
    cn = torch.nn.functional.cosine_similarity(x.float(), mu_neg[None].float(), dim=-1)
    return (cp - cn).mean(-1)


def leave_one_pair_out(x: torch.Tensor, labels, pairs) -> np.ndarray:
    """For contrastive pairs: fit on all other pairs, check the held-out pair is ordered correctly.
    Returns per-layer accuracy over pairs. x [2k, L, d]."""
    labels, pairs = np.asarray(labels), np.asarray(pairs)
    acc = []
    for p in np.unique(pairs):
        tr = pairs != p
        d = diff_in_means(x[tr], labels[tr])
        pr = project(x[~tr], d)
        y = labels[~tr]
        acc.append((pr[y == 1].mean(0) > pr[y == 0].mean(0)).float().numpy())
    return np.mean(acc, axis=0)
