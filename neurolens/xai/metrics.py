"""Quantifying explanations: do methods agree, are they faithful, are they stable?"""

from __future__ import annotations

import itertools

import numpy as np
import torch
from scipy.stats import spearmanr


def _flat(a) -> np.ndarray:
    a = a.detach().cpu().numpy() if isinstance(a, torch.Tensor) else np.asarray(a)
    return a.reshape(len(a), -1)


def rank_correlation(a, b) -> float:
    """Spearman correlation of |attribution| magnitudes for one sample (constant vectors -> 0)."""
    a, b = np.abs(np.ravel(a)), np.abs(np.ravel(b))
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(spearmanr(a, b)[0])


def topk_overlap(a, b, k: int = 5) -> float:
    ta = set(np.argsort(-np.abs(np.ravel(a)))[:k])
    tb = set(np.argsort(-np.abs(np.ravel(b)))[:k])
    return len(ta & tb) / k


def agreement_matrix(attrs: dict[str, object], k: int = 5) -> dict[str, dict[str, dict[str, float]]]:
    """Mean pairwise Spearman and top-k overlap across samples for every pair of methods."""
    flat = {m: _flat(a) for m, a in attrs.items()}
    out: dict[str, dict[str, dict[str, float]]] = {m: {} for m in flat}
    for m1, m2 in itertools.product(flat, flat):
        n = len(flat[m1])
        sp = np.mean([rank_correlation(flat[m1][i], flat[m2][i]) for i in range(n)])
        ov = np.mean([topk_overlap(flat[m1][i], flat[m2][i], k) for i in range(n)])
        out[m1][m2] = {"spearman": float(sp), "topk_overlap": float(ov)}
    return out


@torch.no_grad()
def _prob(model, x, target):
    return model(x).softmax(-1).gather(1, target.view(-1, 1)).squeeze(1)


def deletion_insertion(model, x, target, attr, baseline=0.0, steps: int = 10) -> dict[str, float]:
    """Faithfulness curves (Petsiuk et al., RISE).

    deletion: remove features most-important-first; a faithful method makes the probability fall fast  -> LOW AUC.
    insertion: add features most-important-first starting from the baseline; faithful -> HIGH AUC.
    """
    n = len(x)
    xf, af = x.reshape(n, -1), np.abs(_flat(attr))
    d = xf.shape[1]
    order = torch.as_tensor(np.argsort(-af, axis=1))
    base = torch.full_like(xf, baseline) if not isinstance(baseline, torch.Tensor) else baseline.reshape(1, -1).expand_as(xf)
    ks = np.linspace(0, d, steps + 1).astype(int)
    del_c, ins_c = [], []
    for k in ks:
        mask = torch.zeros_like(xf, dtype=torch.bool)
        if k:
            mask.scatter_(1, order[:, :k], True)
        del_c.append(_prob(model, torch.where(mask, base, xf).reshape(x.shape), target).mean().item())
        ins_c.append(_prob(model, torch.where(mask, xf, base).reshape(x.shape), target).mean().item())
    grid = ks / d
    return {"deletion_auc": float(np.trapezoid(del_c, grid)), "insertion_auc": float(np.trapezoid(ins_c, grid)),
            "deletion_curve": del_c, "insertion_curve": ins_c}


def stability(model, x, target, method_fn, noise: float = 0.05, n_noise: int = 3, seed: int = 0) -> dict[str, float]:
    """How much does an explanation change when the input is nudged? Only counts perturbations that keep the prediction."""
    g = torch.Generator().manual_seed(seed)
    base_attr = _flat(method_fn(model, x, target))
    pred = model(x).argmax(-1)
    sims, kept = [], 0
    for _ in range(n_noise):
        xp = x + noise * torch.randn(x.shape, generator=g)
        same = (model(xp).argmax(-1) == pred).numpy()
        pa = _flat(method_fn(model, xp, target))
        for i in range(len(x)):
            if same[i]:
                sims.append(rank_correlation(base_attr[i], pa[i]))
                kept += 1
    return {"mean_spearman": float(np.mean(sims)) if sims else float("nan"), "pairs": kept}
