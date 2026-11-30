"""Controlled architecture comparison: same data, same seeds, only the model changes."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from neurolens import data
from neurolens.experiments.tracker import Tracker
from neurolens.models import SmallCNN, TabularMLP, TinyTransformerClassifier, accuracy, fit, predict_proba
from neurolens.uncertainty.reliability import ece, nll


@dataclass
class ExperimentConfig:
    modality: str = "image"  # image | tabular | text
    architectures: list[str] = field(default_factory=lambda: ["small", "wide"])
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    epochs: int = 25


def build(modality: str, arch: str, split: data.Split):
    if modality == "image":
        return SmallCNN(10, width={"small": 4, "wide": 12}[arch])
    if modality == "tabular":
        return TabularMLP(split.x_train.shape[1], 2, hidden={"small": 16, "wide": 128}[arch])
    if modality == "text":
        d, h, n = {"small": (16, 2, 1), "wide": (32, 4, 2)}[arch]
        return TinyTransformerClassifier(len(split.vocab), 2, d_model=d, n_heads=h, n_layers=n, max_len=data.MAX_LEN)
    raise ValueError(modality)


def load(modality: str, seed: int = 0) -> data.Split:
    loaders = {"image": data.load_images, "tabular": data.load_tabular, "text": lambda sd: data.load_text(seed=sd)}
    return loaders[modality](seed)


def run_experiment(cfg: ExperimentConfig, tracker: Tracker | None = None) -> list[dict]:
    """Returns one summary row per architecture (mean +- std over seeds)."""
    tracker = tracker or Tracker()
    rows = []
    for arch in cfg.architectures:
        accs, eces, nlls, secs = [], [], [], []
        n_params = 0
        for seed in cfg.seeds:
            split = load(cfg.modality, seed)
            torch.manual_seed(seed)
            model = build(cfg.modality, arch, split)
            n_params = sum(p.numel() for p in model.parameters())
            t0 = time.perf_counter()
            fit(model, split.x_train, split.y_train, epochs=cfg.epochs, seed=seed)
            secs.append(time.perf_counter() - t0)
            p = predict_proba(model, split.x_test)
            accs.append(accuracy(model, split.x_test, split.y_test))
            eces.append(ece(p, split.y_test))
            nlls.append(nll(p, split.y_test))
        row = {"modality": cfg.modality, "architecture": arch, "params": n_params, "accuracy": float(np.mean(accs)),
               "accuracy_std": float(np.std(accs)), "ece": float(np.mean(eces)), "nll": float(np.mean(nlls)),
               "train_seconds": float(np.mean(secs))}
        tracker.log_run(f"{cfg.modality}/{arch}", {**asdict(cfg), "architecture": arch}, row)
        rows.append(row)
    return rows
