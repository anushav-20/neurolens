"""Reference architectures + a tiny training loop.

The transformer is written by hand (rather than imported) so that individual
attention heads can be read, ablated and *patched* - the operations at the core of
mechanistic interpretability.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------- CNN
class SmallCNN(nn.Module):
    """A deliberately small CNN for 8x8 images. ``net`` is a plain ``nn.Sequential`` so LRP can walk it."""

    def __init__(self, num_classes: int = 10, width: int = 8, p: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, width, 3, padding=1),  # 0
            nn.ReLU(),  # 1
            nn.Conv2d(width, 2 * width, 3, padding=1),  # 2
            nn.ReLU(),  # 3
            nn.MaxPool2d(2),  # 4
            nn.Flatten(),  # 5
            nn.Linear(2 * width * 16, 64),  # 6
            nn.ReLU(),  # 7
            nn.Dropout(p),  # 8
            nn.Linear(64, num_classes),  # 9
        )
        self.target_layer = self.net[3]  # last conv activation, used by Grad-CAM

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TabularMLP(nn.Module):
    def __init__(self, in_dim: int, num_classes: int = 2, hidden: int = 64, p: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(p),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(p),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ------------------------------------------------------------- Transformer
class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.h, self.dh = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x, key_padding_mask=None, patch: dict[int, torch.Tensor] | None = None, ablate: set[int] | None = None):
        b, t, _ = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.dh)
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))
        attn = scores.softmax(-1)
        heads = attn @ v  # (b, h, t, dh): per-head outputs, the unit we patch / ablate
        if patch:
            heads = heads.clone()
            for h_idx, src in patch.items():
                heads[:, h_idx] = src
        if ablate:
            heads = heads.clone()
            for h_idx in ablate:
                heads[:, h_idx] = 0.0
        merged = heads.transpose(1, 2).reshape(b, t, -1)
        return self.out(merged), attn, heads


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, p: float):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_heads)
        self.mlp = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))
        self.drop = nn.Dropout(p)

    def forward(self, x, mask=None, patch=None, ablate=None):
        a, attn, heads = self.attn(self.ln1(x), mask, patch, ablate)
        x = x + self.drop(a)
        x = x + self.drop(self.mlp(self.ln2(x)))
        return x, attn, heads


@dataclass
class TransformerCache:
    attn: list[torch.Tensor] = field(default_factory=list)  # per layer (b, h, t, t)
    heads: list[torch.Tensor] = field(default_factory=list)  # per layer (b, h, t, dh)
    resid: list[torch.Tensor] = field(default_factory=list)  # per layer (b, t, d)


class TinyTransformerClassifier(nn.Module):
    def __init__(self, vocab_size: int, num_classes: int = 2, d_model: int = 32, n_heads: int = 4, n_layers: int = 2,
                 max_len: int = 12, pad_id: int = 0, p: float = 0.1):
        super().__init__()
        self.pad_id, self.d_model, self.n_heads, self.n_layers = pad_id, d_model, n_heads, n_layers
        self.tok = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList(Block(d_model, n_heads, p) for _ in range(n_layers))
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward_embeds(self, emb, ids, patch=None, ablate=None, cache: TransformerCache | None = None):
        """Run from (already looked-up) token embeddings. ``patch``/``ablate`` map layer -> {head: tensor} / {head}."""
        mask = ids == self.pad_id
        x = emb + self.pos(torch.arange(ids.shape[1], device=ids.device))[None]
        for i, blk in enumerate(self.blocks):
            x, attn, heads = blk(x, mask, (patch or {}).get(i), (ablate or {}).get(i))
            if cache is not None:
                cache.attn.append(attn.detach())
                cache.heads.append(heads.detach())
                cache.resid.append(x.detach())
        keep = (~mask).unsqueeze(-1).float()
        pooled = (self.ln(x) * keep).sum(1) / keep.sum(1).clamp(min=1)
        return self.head(pooled)

    def forward(self, ids, patch=None, ablate=None, cache: TransformerCache | None = None):
        return self.forward_embeds(self.tok(ids), ids, patch, ablate, cache)


# ------------------------------------------------------------- Train / predict
def fit(model: nn.Module, x: torch.Tensor, y: torch.Tensor, epochs: int = 30, lr: float = 3e-3, batch_size: int = 64,
        weight_decay: float = 1e-4, seed: int = 0, loss_fn=None) -> list[float]:
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    losses = []
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(x))
        total = 0.0
        for i in range(0, len(x), batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            logits = model(x[idx])
            loss = (loss_fn or F.cross_entropy)(logits, y[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        losses.append(total / len(x))
    model.eval()
    return losses


@torch.no_grad()
def predict_proba(model: nn.Module, x: torch.Tensor, batch_size: int = 512) -> torch.Tensor:
    model.eval()
    return torch.cat([model(x[i : i + batch_size]).softmax(-1) for i in range(0, len(x), batch_size)])


def accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    return (predict_proba(model, x).argmax(-1) == y).float().mean().item()
