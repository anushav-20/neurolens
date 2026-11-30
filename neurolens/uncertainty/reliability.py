"""Calibration, OOD detection and selective prediction."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score


def ece(probs: torch.Tensor, y: torch.Tensor, bins: int = 15) -> float:
    """Expected Calibration Error with equal-width confidence bins."""
    conf, pred = probs.max(-1)
    correct = (pred == y).float()
    edges = torch.linspace(0, 1, bins + 1)
    total = torch.zeros(())
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.float().mean() * (correct[m].mean() - conf[m].mean()).abs()
    return float(total)


def reliability_bins(probs: torch.Tensor, y: torch.Tensor, bins: int = 10) -> dict[str, list[float]]:
    conf, pred = probs.max(-1)
    correct = (pred == y).float()
    edges = np.linspace(0, 1, bins + 1)
    out = {"confidence": [], "accuracy": [], "count": []}
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = ((conf > lo) & (conf <= hi)).numpy()
        out["count"].append(int(m.sum()))
        out["confidence"].append(float(conf[m].mean()) if m.any() else float("nan"))
        out["accuracy"].append(float(correct[m].mean()) if m.any() else float("nan"))
    return out


def nll(probs: torch.Tensor, y: torch.Tensor) -> float:
    return float(-(probs[torch.arange(len(y)), y].detach() + 1e-12).log().mean())


def brier(probs: torch.Tensor, y: torch.Tensor) -> float:
    onehot = torch.nn.functional.one_hot(y, probs.shape[-1]).float()
    return float(((probs - onehot) ** 2).sum(-1).mean())


class TemperatureScaler(nn.Module):
    """Post-hoc calibration (Guo et al., 2017): divide logits by a scalar T fit on a validation set."""

    def __init__(self):
        super().__init__()
        self.log_t = nn.Parameter(torch.zeros(()))

    @property
    def temperature(self) -> float:
        return float(self.log_t.detach().exp())

    def fit(self, logits: torch.Tensor, y: torch.Tensor) -> TemperatureScaler:
        opt = torch.optim.LBFGS([self.log_t], lr=0.1, max_iter=100)

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(logits / self.log_t.exp(), y)
            loss.backward()
            return loss

        opt.step(closure)
        return self

    def forward(self, logits):
        return logits / self.log_t.exp()


# ----------------------------------------------------------------- OOD
def ood_scores(probs: torch.Tensor, logits: torch.Tensor | None = None, mutual_info: torch.Tensor | None = None) -> dict[str, np.ndarray]:
    """Higher = more likely out-of-distribution."""
    s = {"msp": (1 - probs.max(-1).values).numpy(), "entropy": (-(probs * (probs + 1e-12).log()).sum(-1)).numpy()}
    if logits is not None:
        s["energy"] = (-torch.logsumexp(logits, -1)).numpy()
    if mutual_info is not None:
        s["mutual_info"] = mutual_info.numpy()
    return s


def ood_auroc(in_scores: np.ndarray, out_scores: np.ndarray) -> float:
    y = np.r_[np.zeros(len(in_scores)), np.ones(len(out_scores))]
    return float(roc_auc_score(y, np.r_[in_scores, out_scores]))


# ----------------------------------------------------- selective prediction
def risk_coverage(uncertainty: np.ndarray, correct: np.ndarray) -> dict[str, np.ndarray | float]:
    """Sort by confidence and report error among the most-confident fraction. AURC: lower is better."""
    order = np.argsort(uncertainty)
    err = 1 - correct[order].astype(float)
    cum_risk = np.cumsum(err) / np.arange(1, len(err) + 1)
    coverage = np.arange(1, len(err) + 1) / len(err)
    return {"coverage": coverage, "risk": cum_risk, "aurc": float(cum_risk.mean())}


def flag_for_review(uncertainty: np.ndarray, budget: float = 0.1) -> np.ndarray:
    """Boolean mask of the ``budget`` fraction of predictions with the highest uncertainty."""
    k = int(np.ceil(budget * len(uncertainty)))
    mask = np.zeros(len(uncertainty), dtype=bool)
    if k:
        mask[np.argsort(-uncertainty)[:k]] = True
    return mask


def review_yield(uncertainty: np.ndarray, correct: np.ndarray, budget: float) -> dict[str, float]:
    """Of the errors, what fraction land in the flagged set, and what accuracy remains on the rest?"""
    flagged = flag_for_review(uncertainty, budget)
    errors = ~correct.astype(bool)
    caught = float((errors & flagged).sum() / max(errors.sum(), 1))
    rest = correct[~flagged]
    return {"budget": budget, "errors_caught": caught, "accuracy_unflagged": float(rest.mean()) if len(rest) else float("nan"),
            "accuracy_overall": float(correct.mean())}
