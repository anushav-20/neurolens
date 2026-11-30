"""FastAPI service + static research dashboard.

Models are tiny and train on first use (a few seconds, CPU), then stay cached in process memory.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from neurolens import __version__, data, research
from neurolens.experiments.report import build_report
from neurolens.experiments.runner import ExperimentConfig, run_experiment
from neurolens.experiments.tracker import Tracker
from neurolens.models import accuracy, predict_proba
from neurolens.uncertainty import estimators as est
from neurolens.xai import attributions as A
from neurolens.xai import metrics as M

STATIC = Path(__file__).parent / "static"
RESULTS = Path(os.getenv("NEUROLENS_RESULTS_DIR", Path(__file__).resolve().parents[2] / "docs" / "results"))
tracker = Tracker("api", root=os.getenv("NEUROLENS_RUNS_DIR", "runs"))

app = FastAPI(title="NeuroLens API", version=__version__, description="Interpretability and reliability analysis for small multimodal models.")


@functools.lru_cache(maxsize=1)
def image_bundle():
    return research.trained_cnn(0)


@functools.lru_cache(maxsize=1)
def tabular_bundle():
    return research.trained_mlp(0)


@functools.lru_cache(maxsize=1)
def text_bundle():
    return research.trained_text(0)


class Sample(BaseModel):
    index: int = Field(0, ge=0, description="Index into the test split")
    noise: float = Field(0.0, ge=0.0, le=1.0, description="Gaussian noise added to an image before analysis")


class ExplainRequest(Sample):
    methods: list[str] = Field(default_factory=lambda: ["saliency", "integrated_gradients", "gradcam", "lrp", "occlusion"])


class ExperimentRequest(BaseModel):
    modality: str = Field("tabular", pattern="^(image|tabular|text)$")
    architectures: list[str] = Field(default_factory=lambda: ["small", "wide"])
    seeds: list[int] = Field(default_factory=lambda: [0, 1], max_length=5)
    epochs: int = Field(15, ge=1, le=60)


def _image(index: int, noise: float):
    model, split = image_bundle()
    if index >= len(split.x_test):
        raise HTTPException(404, f"index must be < {len(split.x_test)}")
    x = split.x_test[index : index + 1]
    if noise:
        x = data.shift_images(x, noise, seed=index)
    return model, x, int(split.y_test[index])


@app.get("/api/health")
def health():
    return {"status": "ok", "version": __version__}


@app.get("/api/models")
def models():
    out = {}
    for name, bundle in (("image", image_bundle), ("tabular", tabular_bundle), ("text", text_bundle)):
        m, s = bundle()
        out[name] = {"test_accuracy": accuracy(m, s.x_test, s.y_test), "test_size": len(s.x_test), "parameters": sum(p.numel() for p in m.parameters())}
    return out


@app.post("/api/image/predict")
def image_predict(req: Sample):
    model, x, label = _image(req.index, req.noise)
    p = predict_proba(model, x)[0]
    return {"label": label, "prediction": int(p.argmax()), "probabilities": p.tolist(), "image": x[0, 0].tolist()}


@app.post("/api/image/explain")
def image_explain(req: ExplainRequest):
    model, x, label = _image(req.index, req.noise)
    target = predict_proba(model, x).argmax(-1)
    maps, faith = {}, {}
    for name in req.methods:
        if name not in A.IMAGE_METHODS:
            raise HTTPException(422, f"unknown method {name!r}; choose from {sorted(A.IMAGE_METHODS)}")
        a = A.attribute(model, x, target, name)
        maps[name] = a[0, 0].tolist()
        f = M.deletion_insertion(model, x, target, a, steps=8)
        faith[name] = {"deletion_auc": f["deletion_auc"], "insertion_auc": f["insertion_auc"]}
    agreement = M.agreement_matrix({k: torch.tensor(v)[None] for k, v in maps.items()}, k=8) if len(maps) > 1 else {}
    return {"label": label, "prediction": int(target), "maps": maps, "faithfulness": faith, "agreement": agreement}


@app.post("/api/image/uncertainty")
def image_uncertainty(req: Sample):
    model, x, label = _image(req.index, req.noise)
    mc = est.mc_dropout(model, x, 50)
    return {"label": label, "prediction": int(mc["mean"].argmax()), "confidence": float(mc["confidence"]), "entropy": float(mc["entropy"]),
            "aleatoric": float(mc["aleatoric"]), "epistemic_mutual_info": float(mc["mutual_info"]), "mean_probabilities": mc["mean"][0].tolist(),
            "flag_for_review": bool(mc["entropy"] > 0.5)}


@app.get("/api/text/patching")
def text_patching():
    """Head-level activation patching on the sentiment transformer (see RQ2)."""
    m, s = text_bundle()
    from neurolens.mech import circuits

    pairs = research._same_len_flip_pairs(s, m, n=40)
    rec = np.mean([circuits.patch_transformer_heads(m, c, k, cp, kp) for c, k, cp, kp, _ in pairs], axis=0)
    abl = circuits.ablate_transformer_heads(m, s.x_test, s.y_test)
    return {"pairs": len(pairs), "patch_recovery": rec.tolist(), "ablation_drop": abl.tolist()}


class TextRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=200)


@app.post("/api/text/explain")
def text_explain(req: TextRequest):
    m, s = text_bundle()
    ids = torch.tensor([data.encode(req.text, s.vocab)])
    p = predict_proba(m, ids)[0]
    target = p.argmax().view(1)
    ig = A.token_ig(m, ids, target)[0]
    occ = A.token_occlusion(m, ids, target)[0]
    n = min(len(req.text.split()), data.MAX_LEN)
    tokens = req.text.lower().split()[:n]
    return {"prediction": "positive" if int(target) == 1 else "negative", "probabilities": p.tolist(), "tokens": tokens,
            "integrated_gradients": ig[:n].tolist(), "occlusion": occ[:n].tolist()}


@app.post("/api/experiments/run")
def run(req: ExperimentRequest):
    bad = [a for a in req.architectures if a not in ("small", "wide")]
    if bad:
        raise HTTPException(422, f"architectures must be 'small' or 'wide', got {bad}")
    return run_experiment(ExperimentConfig(req.modality, req.architectures, req.seeds, req.epochs), tracker)


@app.get("/api/experiments")
def experiments():
    return tracker.load()


@app.get("/api/report", response_class=PlainTextResponse)
def report():
    f = RESULTS / "RESULTS.md"
    if f.exists():
        return f.read_text()
    return build_report("NeuroLens", [("No results yet", "Run `python scripts/run_research.py` to generate them.")])


if RESULTS.exists():
    app.mount("/results", StaticFiles(directory=RESULTS), name="results")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")
