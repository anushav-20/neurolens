"""Predictive-uncertainty estimators: MC dropout, deep ensembles, Bayes-by-backprop."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-12


def decompose(probs: torch.Tensor) -> dict[str, torch.Tensor]:
    """probs: (S, N, C) samples of the predictive distribution.

    total entropy = aleatoric (expected entropy) + epistemic (mutual information).
    """
    mean = probs.mean(0)
    total = -(mean * (mean + EPS).log()).sum(-1)
    aleatoric = -(probs * (probs + EPS).log()).sum(-1).mean(0)
    return {"mean": mean, "entropy": total, "aleatoric": aleatoric, "mutual_info": (total - aleatoric).clamp(min=0),
            "confidence": mean.max(-1).values}


@torch.no_grad()
def mc_dropout(model: nn.Module, x: torch.Tensor, samples: int = 30) -> dict[str, torch.Tensor]:
    """Keep dropout active at test time (Gal & Ghahramani, 2016); everything else stays in eval mode."""
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()
    try:
        probs = torch.stack([model(x).softmax(-1) for _ in range(samples)])
    finally:
        model.eval()
    return decompose(probs)


class DeepEnsemble:
    """N independently-initialised models (Lakshminarayanan et al., 2017)."""

    def __init__(self, factory: Callable[[], nn.Module], n: int = 5):
        self.factory, self.n, self.members = factory, n, []

    def fit(self, train_fn: Callable[[nn.Module, int], None]) -> DeepEnsemble:
        self.members = []
        for i in range(self.n):
            torch.manual_seed(1000 + i)
            m = self.factory()
            train_fn(m, i)
            m.eval()
            self.members.append(m)
        return self

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return decompose(torch.stack([m(x).softmax(-1) for m in self.members]))


# ------------------------------------------------------- Bayes by backprop
class BayesLinear(nn.Module):
    """Mean-field Gaussian weights with a N(0, prior_std^2) prior; trained by maximising the ELBO."""

    def __init__(self, n_in: int, n_out: int, prior_std: float = 1.0):
        super().__init__()
        self.w_mu = nn.Parameter(torch.empty(n_out, n_in).normal_(0, 1 / math.sqrt(n_in)))
        self.w_rho = nn.Parameter(torch.full((n_out, n_in), -5.0))
        self.b_mu = nn.Parameter(torch.zeros(n_out))
        self.b_rho = nn.Parameter(torch.full((n_out,), -5.0))
        self.prior_std = prior_std

    def forward(self, x):
        w = self.w_mu + F.softplus(self.w_rho) * torch.randn_like(self.w_mu)
        b = self.b_mu + F.softplus(self.b_rho) * torch.randn_like(self.b_mu)
        return F.linear(x, w, b)

    def kl(self) -> torch.Tensor:
        def term(mu, rho):
            sigma = F.softplus(rho)
            return (math.log(self.prior_std) - sigma.log() + (sigma**2 + mu**2) / (2 * self.prior_std**2) - 0.5).sum()

        return term(self.w_mu, self.w_rho) + term(self.b_mu, self.b_rho)


class BayesMLP(nn.Module):
    def __init__(self, in_dim: int, num_classes: int = 2, hidden: int = 32):
        super().__init__()
        self.l1, self.l2 = BayesLinear(in_dim, hidden), BayesLinear(hidden, num_classes)

    def forward(self, x):
        return self.l2(F.relu(self.l1(x)))

    def kl(self):
        return self.l1.kl() + self.l2.kl()


def fit_bayes(model: BayesMLP, x, y, epochs: int = 150, lr: float = 5e-3, kl_weight: float | None = None, seed: int = 0):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    kl_w = kl_weight if kl_weight is not None else 1.0 / len(x)
    for _ in range(epochs):
        opt.zero_grad()
        loss = F.cross_entropy(model(x), y) + kl_w * model.kl()
        loss.backward()
        opt.step()
    return model


@torch.no_grad()
def bayes_predict(model: BayesMLP, x, samples: int = 50) -> dict[str, torch.Tensor]:
    return decompose(torch.stack([model(x).softmax(-1) for _ in range(samples)]))


def deterministic(model: nn.Module, x: torch.Tensor) -> dict[str, torch.Tensor]:
    with torch.no_grad():
        return decompose(model(x).softmax(-1).unsqueeze(0))


def clone(model: nn.Module) -> nn.Module:
    return copy.deepcopy(model)
