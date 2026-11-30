"""Mechanistic interpretability: activation patching, ablation and error-feature analysis.

Convention for patching: take a *corrupted* run (here: the model's wrong or low-quality prediction), and for each
component copy in its activation from a *clean* run. If the output recovers, that component carries the
information that distinguishes the two runs. ``recovery`` is normalised so 0 = no help, 1 = fully restores clean.
"""

from __future__ import annotations

import numpy as np
import torch

from neurolens.mech.hooks import get_activations, replace_output
from neurolens.models import TransformerCache


def _logit_diff(logits: torch.Tensor, correct: int, wrong: int) -> torch.Tensor:
    return logits[:, correct] - logits[:, wrong]


# ------------------------------------------------------------------- CNN
@torch.no_grad()
def patch_cnn_channels(model, clean_x, corrupt_x, layer_idx: int, correct: int, wrong: int) -> np.ndarray:
    """Per-channel recovery when patching one conv layer's activation from ``clean_x`` into ``corrupt_x`` (single samples)."""
    layer = model.net[layer_idx]
    clean_act = get_activations(model, clean_x, [f"net.{layer_idx}"])[f"net.{layer_idx}"]
    clean_logits = model(clean_x)
    corrupt_logits = model(corrupt_x)
    d_clean, d_corrupt = _logit_diff(clean_logits, correct, wrong).item(), _logit_diff(corrupt_logits, correct, wrong).item()
    denom = d_clean - d_corrupt
    if abs(denom) < 1e-8:
        return np.zeros(clean_act.shape[1])
    rec = []
    for c in range(clean_act.shape[1]):
        def patch(o, c=c):
            o = o.clone()
            o[:, c] = clean_act[:, c]
            return o

        with replace_output(layer, patch):
            d = _logit_diff(model(corrupt_x), correct, wrong).item()
        rec.append((d - d_corrupt) / denom)
    return np.array(rec)


@torch.no_grad()
def ablate_cnn_channels(model, x, y, layer_idx: int, mode: str = "zero") -> np.ndarray:
    """Accuracy drop when each channel of a conv layer is zeroed (or set to its batch mean)."""
    layer = model.net[layer_idx]
    base = (model(x).argmax(-1) == y).float().mean().item()
    acts = {"a": get_activations(model, x, [f"net.{layer_idx}"])[f"net.{layer_idx}"]}
    n_ch = acts["a"].shape[1]
    drops = []
    for c in range(n_ch):
        def fn(o, c=c):
            o = o.clone()
            o[:, c] = 0.0 if mode == "zero" else acts["a"][:, c].mean(0, keepdim=True)
            return o

        with replace_output(layer, fn):
            drops.append(base - (model(x).argmax(-1) == y).float().mean().item())
    return np.array(drops)


# ------------------------------------------------------------ Transformer
@torch.no_grad()
def patch_transformer_heads(model, clean_ids, corrupt_ids, correct: int, wrong: int) -> np.ndarray:
    """Recovery matrix (layers x heads): patch one head's output from the clean run into the corrupted run.

    Both inputs must have the same length (patching is position-aligned). Single-sample tensors of shape (1, T).
    """
    cache = TransformerCache()
    clean_logits = model(clean_ids, cache=cache)
    corrupt_logits = model(corrupt_ids)
    d_clean, d_corrupt = _logit_diff(clean_logits, correct, wrong).item(), _logit_diff(corrupt_logits, correct, wrong).item()
    denom = d_clean - d_corrupt
    out = np.zeros((model.n_layers, model.n_heads))
    if abs(denom) < 1e-8:
        return out
    for layer in range(model.n_layers):
        for h in range(model.n_heads):
            patch = {layer: {h: cache.heads[layer][:, h]}}
            d = _logit_diff(model(corrupt_ids, patch=patch), correct, wrong).item()
            out[layer, h] = (d - d_corrupt) / denom
    return out


@torch.no_grad()
def ablate_transformer_heads(model, ids, y) -> np.ndarray:
    """Accuracy drop (layers x heads) from zero-ablating each attention head."""
    base = (model(ids).argmax(-1) == y).float().mean().item()
    out = np.zeros((model.n_layers, model.n_heads))
    for layer in range(model.n_layers):
        for h in range(model.n_heads):
            out[layer, h] = base - (model(ids, ablate={layer: {h}}).argmax(-1) == y).float().mean().item()
    return out


@torch.no_grad()
def attention_maps(model, ids) -> list[np.ndarray]:
    """Per-layer attention patterns (batch, heads, T, T)."""
    cache = TransformerCache()
    model(ids, cache=cache)
    return [a.numpy() for a in cache.attn]


# ---------------------------------------------------------- error analysis
@torch.no_grad()
def error_associated_units(model, x, y, layer_name: str, top: int = 5) -> list[dict]:
    """Which hidden units fire differently on wrongly-classified samples? Welch t-statistic per unit (spatially pooled for convs)."""
    pred = model(x).argmax(-1)
    wrong = pred != y
    if wrong.sum() < 2 or (~wrong).sum() < 2:
        return []
    a = get_activations(model, x, [layer_name])[layer_name]
    if a.dim() == 4:
        a = a.mean((2, 3))
    a = a.numpy()
    w, r = a[wrong.numpy()], a[~wrong.numpy()]
    t = (w.mean(0) - r.mean(0)) / np.sqrt(w.var(0, ddof=1) / len(w) + r.var(0, ddof=1) / len(r) + 1e-12)
    idx = np.argsort(-np.abs(t))[:top]
    return [{"unit": int(i), "t_stat": float(t[i]), "mean_wrong": float(w[:, i].mean()), "mean_right": float(r[:, i].mean())} for i in idx]
