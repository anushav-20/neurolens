"""Model-agnostic explainers (SHAP, LIME) wrapped so they return plain numpy attributions."""

from __future__ import annotations

import numpy as np
import torch


def _predict_fn(model):
    def f(a: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return model(torch.as_tensor(a, dtype=torch.float32)).softmax(-1).numpy()

    return f


def shap_tabular(model, background: np.ndarray, x: np.ndarray, target: int | np.ndarray, nsamples: int = 200, seed: int = 0):
    """KernelSHAP attributions for rows of ``x`` w.r.t. the ``target`` class probability. Returns (n, d)."""
    import shap

    f = _predict_fn(model)
    bg = shap.kmeans(background, 10) if len(background) > 10 else background
    exp = shap.KernelExplainer(f, bg, seed=seed)
    sv = exp.shap_values(x, nsamples=nsamples, silent=True)
    targets = np.broadcast_to(np.asarray(target), (len(x),))
    sv = np.asarray(sv)
    if sv.ndim == 3 and sv.shape[0] == len(x):  # (n, d, classes) in recent shap
        return np.stack([sv[i, :, targets[i]] for i in range(len(x))])
    return np.stack([sv[targets[i]][i] for i in range(len(x))])  # list-of-classes layout


def lime_tabular(model, background: np.ndarray, x: np.ndarray, target: int | np.ndarray, num_samples: int = 500, seed: int = 0):
    """LIME tabular attributions in feature order. Returns (n, d)."""
    from lime.lime_tabular import LimeTabularExplainer

    f = _predict_fn(model)
    d = background.shape[1]
    exp = LimeTabularExplainer(background, mode="classification", discretize_continuous=False, random_state=seed)
    targets = np.broadcast_to(np.asarray(target), (len(x),))
    out = np.zeros((len(x), d))
    for i in range(len(x)):
        e = exp.explain_instance(x[i], f, labels=[int(targets[i])], num_features=d, num_samples=num_samples)
        for j, w in e.as_map()[int(targets[i])]:
            out[i, j] = w
    return out


def lime_text(predict_proba_text, text: str, target: int, num_samples: int = 300, seed: int = 0) -> dict[str, float]:
    """LIME for text. ``predict_proba_text`` maps list[str] -> (n, classes) array."""
    from lime.lime_text import LimeTextExplainer

    exp = LimeTextExplainer(class_names=["neg", "pos"], random_state=seed, bow=False)
    e = exp.explain_instance(text, predict_proba_text, labels=[target], num_features=len(text.split()), num_samples=num_samples)
    return dict(e.as_list(label=target))
