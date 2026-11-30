"""Attribution methods that share one interface: ``f(model, x, target) -> array shaped like x``.

Implemented from scratch (so each step is inspectable) and cross-checked against Captum in the tests:
saliency, gradient x input, Integrated Gradients, occlusion, Grad-CAM, and epsilon-LRP.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _target_logit(model, x, target):
    out = model(x)
    return out.gather(1, target.view(-1, 1)).sum()


def saliency(model, x, target):
    x = x.clone().requires_grad_(True)
    _target_logit(model, x, target).backward()
    return x.grad.abs().detach()


def grad_x_input(model, x, target):
    x = x.clone().requires_grad_(True)
    _target_logit(model, x, target).backward()
    return (x.grad * x).detach()


def integrated_gradients(model, x, target, baseline=None, steps: int = 64, forward=None):
    """Trapezoidal-rule Integrated Gradients. ``forward`` lets callers swap the model call (e.g. embeddings)."""
    baseline = torch.zeros_like(x) if baseline is None else baseline
    fwd = forward or model
    alphas = torch.linspace(0, 1, steps + 1).view(-1, *([1] * x.dim()))
    grads = []
    for a in alphas:
        xi = (baseline + a * (x - baseline)).requires_grad_(True)
        out = fwd(xi).gather(1, target.view(-1, 1)).sum()
        (g,) = torch.autograd.grad(out, xi)
        grads.append(g)
    g = torch.stack(grads)
    total = ((g[:-1] + g[1:]) / 2).mean(0)
    return ((x - baseline) * total).detach()


def ig_completeness_gap(model, x, target, attr, baseline=None):
    """|sum(attr) - (f(x) - f(baseline))|: should be ~0 for a good integration."""
    baseline = torch.zeros_like(x) if baseline is None else baseline
    with torch.no_grad():
        fx = model(x).gather(1, target.view(-1, 1)).squeeze(1)
        fb = model(baseline).gather(1, target.view(-1, 1)).squeeze(1)
    return (attr.flatten(1).sum(1) - (fx - fb)).abs()


@torch.no_grad()
def occlusion(model, x, target, patch: int = 1, baseline: float = 0.0):
    """Drop in target probability when each (patch x patch) region is replaced by ``baseline``."""
    base = model(x).softmax(-1).gather(1, target.view(-1, 1)).squeeze(1)
    out = torch.zeros_like(x)
    _, _, h, w = x.shape
    for i in range(0, h, patch):
        for j in range(0, w, patch):
            xo = x.clone()
            xo[:, :, i : i + patch, j : j + patch] = baseline
            p = model(xo).softmax(-1).gather(1, target.view(-1, 1)).squeeze(1)
            out[:, :, i : i + patch, j : j + patch] = (base - p).view(-1, 1, 1, 1)
    return out


def grad_cam(model, x, target, layer: nn.Module | None = None):
    """Grad-CAM (Selvaraju et al.): ReLU(sum_k alpha_k A^k), alpha_k = spatial mean of dY/dA^k, upsampled to the input."""
    layer = layer or model.target_layer
    store = {}
    h1 = layer.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    try:
        with torch.enable_grad():
            x = x.clone().requires_grad_(True)
            out = model(x)
            score = out.gather(1, target.view(-1, 1)).sum()
            (grad,) = torch.autograd.grad(score, store["a"])
    finally:
        h1.remove()
    a = store["a"].detach()
    alpha = grad.mean((2, 3), keepdim=True)
    cam = F.relu((alpha * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
    mx = cam.flatten(1).max(1).values.clamp(min=1e-12).view(-1, 1, 1, 1)
    return (cam / mx).detach()


def lrp_epsilon(model, x, target, eps: float = 1e-6):
    """Layer-wise Relevance Propagation (epsilon rule) over an ``nn.Sequential`` of Linear/Conv/ReLU/Pool/Flatten/Dropout.

    Uses the standard "gradient trick": R_in = a * grad_a( sum_j z_j * (R_j / (z_j + eps*sign z_j)) ).
    """
    net = model.net if hasattr(model, "net") else model
    layers = list(net)
    with torch.no_grad():
        a, acts = x.detach(), []
        for layer in layers:
            acts.append(a)
            a = layer(a)
    rel = torch.zeros_like(a)
    idx = torch.arange(len(a))
    rel[idx, target] = a[idx, target]
    for layer, a_in in zip(reversed(layers), reversed(acts)):
        if isinstance(layer, (nn.Linear, nn.Conv2d, nn.MaxPool2d, nn.AvgPool2d)):
            with torch.enable_grad():
                a_in = a_in.clone().requires_grad_(True)
                z = layer(a_in)
                sign = torch.where(z >= 0, 1.0, -1.0)
                s = (rel / (z + eps * sign)).detach()
                (z * s).sum().backward()
                rel = (a_in * a_in.grad).detach()
        elif isinstance(layer, nn.Flatten):
            rel = rel.reshape(a_in.shape)
        # ReLU / Dropout(eval): relevance passes through unchanged
    return rel


# ---------------------------------------------------------------- text helpers
def token_ig(model, ids, target, steps: int = 64):
    """Per-token IG for the text transformer: integrate over embeddings, then sum the embedding dimension."""
    emb = model.tok(ids).detach()
    base = torch.zeros_like(emb)
    attr = integrated_gradients(model, emb, target, baseline=base, steps=steps, forward=lambda e: model.forward_embeds(e, ids))
    return attr.sum(-1)


def token_occlusion(model, ids, target, pad_id: int = 0):
    with torch.no_grad():
        base = model(ids).softmax(-1).gather(1, target.view(-1, 1)).squeeze(1)
        out = torch.zeros(ids.shape, dtype=torch.float32)
        for t in range(ids.shape[1]):
            o = ids.clone()
            o[:, t] = pad_id
            p = model(o).softmax(-1).gather(1, target.view(-1, 1)).squeeze(1)
            out[:, t] = base - p
    return out * (ids != pad_id)


IMAGE_METHODS = {
    "saliency": saliency,
    "gradxinput": grad_x_input,
    "integrated_gradients": integrated_gradients,
    "occlusion": occlusion,
    "gradcam": grad_cam,
    "lrp": lrp_epsilon,
}
TABULAR_METHODS = {
    "saliency": saliency,
    "gradxinput": grad_x_input,
    "integrated_gradients": integrated_gradients,
    "lrp": lrp_epsilon,
}


def attribute(model, x, target, method: str, modality: str = "image", **kw):
    table = IMAGE_METHODS if modality == "image" else TABULAR_METHODS
    if method not in table:
        raise ValueError(f"unknown method {method!r}; choose from {sorted(table)}")
    model.eval()
    return table[method](model, x, target, **kw)
