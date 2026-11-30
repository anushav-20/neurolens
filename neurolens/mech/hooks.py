"""Activation extraction with forward hooks."""

from __future__ import annotations

from contextlib import contextmanager

import torch
import torch.nn as nn


class ActivationRecorder:
    """Record (detached) outputs of named sub-modules during a forward pass."""

    def __init__(self, model: nn.Module, names: list[str] | None = None):
        self.model, self.acts, self._handles = model, {}, []
        modules = dict(model.named_modules())
        for name in names if names is not None else [n for n, m in modules.items() if n and not list(m.children())]:
            self._handles.append(modules[name].register_forward_hook(self._hook(name)))

    def _hook(self, name):
        def fn(_m, _i, out):
            self.acts[name] = out.detach() if isinstance(out, torch.Tensor) else out

        return fn

    def close(self):
        for h in self._handles:
            h.remove()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


@contextmanager
def replace_output(module: nn.Module, fn):
    """Temporarily replace ``module``'s output with ``fn(output)`` (the primitive behind patching and ablation)."""
    handle = module.register_forward_hook(lambda m, i, o: fn(o))
    try:
        yield
    finally:
        handle.remove()


def get_activations(model: nn.Module, x: torch.Tensor, names: list[str]) -> dict[str, torch.Tensor]:
    with ActivationRecorder(model, names) as rec, torch.no_grad():
        model(x)
        return dict(rec.acts)
