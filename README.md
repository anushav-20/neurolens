# NeuroLens — Multimodal AI Interpretability and Reliability Platform

[![CI](https://github.com/anushav-20/neurolens/actions/workflows/ci.yml/badge.svg)](https://github.com/anushav-20/neurolens/actions/workflows/ci.yml)
![Tests](https://img.shields.io/badge/tests-42%20passing-brightgreen)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-dashboard-009688?logo=fastapi&logoColor=white)

NeuroLens answers three questions about a neural network, for **images, text and tabular data**: *why did it predict that*, *which internal components are responsible*, and *should you trust the prediction*. It is a research toolkit plus an interactive dashboard, and every claim in this README comes from a script you can re-run.

It has three parts:

1. **Explainable-AI engine (`neurolens/xai`):** saliency, gradient×input, Integrated Gradients, occlusion, Grad-CAM and epsilon-LRP written from scratch (and cross-checked against Captum), plus SHAP and LIME wrappers, and metrics for **agreement, faithfulness and stability**.
2. **Mechanistic-interpretability lab (`neurolens/mech`):** activation recording, **activation patching**, ablation, attention analysis and error-associated unit detection, on a CNN and on a hand-written transformer whose individual attention heads can be patched.
3. **Reliability analysis (`neurolens/uncertainty`) + dashboard (`neurolens/api`):** MC dropout, deep ensembles, Bayes-by-backprop, ECE / temperature scaling, OOD detection, and review triage; a FastAPI service with a research dashboard and an experiment tracker (JSONL or MLflow).

> **Stack:** Python · PyTorch · NumPy / pandas / scikit-learn · SHAP · LIME · Captum · FastAPI · Plotly · MLflow (optional) · pytest · ruff · GitHub Actions · Docker

---

**▶ Run it:** `pip install -e ".[all]" && neurolens-api`, then open http://127.0.0.1:8000 — no data download or GPU needed.

---

## Contents

- [Why I built this](#why-i-built-this)
- [Results](#results)
- [Screenshots](#screenshots)
- [Features](#features)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Scripts](#scripts)
- [Project structure](#project-structure)
- [Architecture](#architecture)
- [Testing](#testing)
- [Security](#security)
- [Deployment](#deployment)
- [Configuration](#configuration)
- [Limitations](#limitations)
- [Extending the project](#extending-the-project)
- [Future improvements](#future-improvements)
- [Further documentation](#further-documentation)

---

## Why I built this

A prediction on its own is not evidence that a model is right, or right for the right reason. I wanted a single place to ask the awkward questions: do different explanation methods even *agree*; can I *causally* locate the part of a network that produces an output; does the confidence number mean anything; which predictions should go to a human? The five research questions below are answered by [`scripts/run_research.py`](scripts/run_research.py); outputs are in [`docs/results/`](docs/results/RESULTS.md).

## Results

All on CPU, offline data (scikit-learn digits 8×8 images, breast-cancer tabular, a synthetic negation-sentiment text task), single trained model per question unless stated.

**RQ1 — Do explanation methods identify the same features?** Mostly no, and which ones agree is informative.

| Image (CNN) | Spearman with Integrated Gradients | Deletion AUC ↓ | Insertion AUC ↑ |
| --- | --- | --- | --- |
| Integrated Gradients | 1.00 | 0.163 | 0.822 |
| Occlusion | 0.90 | 0.160 | 0.819 |
| Grad × Input | 0.96 | 0.204 | 0.781 |
| LRP-ε | 0.96 | 0.204 | 0.781 |
| Saliency (|grad|) | 0.11 | 0.407 | 0.452 |
| Grad-CAM | 0.20 | 0.412 | 0.507 |
| *random control* | — | 0.502 | 0.491 |

Saliency and Grad-CAM are barely better than random on this (8×8) task. **Grad×Input and LRP-ε are numerically identical** for ReLU networks (a known equivalence, asserted in the tests). On tabular data, SHAP and LIME agree with the gradient methods only moderately (Spearman 0.55–0.56) but SHAP is the most faithful (deletion AUC 0.669 vs 0.758–0.780).

**RQ2 — Can activation patching find the components responsible?** Yes. On the transformer, patching a single head from a "clean" run into a minimally-different "corrupted" run identified layer 1 / head 1; ablating it drops accuracy by **0.365** vs **0.053** for a random head. Across all heads, patching recovery and ablation damage correlate at **r = 0.991** (necessary ≈ sufficient). On a lightly-trained CNN, patching clean same-class activations into 16 misclassified digits ranks last-conv channels by how much they repair the error.

**RQ3 — Does confidence track accuracy?** In-distribution yes (accuracy 0.975, mean confidence 0.991, ECE 0.021); under noise **no**: at noise σ = 0.6 accuracy is 0.514 while mean confidence is still **0.890** (ECE 0.378). Temperature scaling (T = 1.04) did **not** help — the miscalibration is a distribution-shift problem, not a global-scale problem.

**RQ4 — How do explanations change under small input noise?** They drift fast. Mean Spearman with the original explanation (prediction unchanged): σ = 0.02 → 0.90–0.98; σ = 0.2 → 0.57–0.72. Grad-CAM is the most stable, Grad×Input/LRP the least.

**RQ5 — Can uncertainty flag unreliable predictions?** A 5-member deep ensemble is the best signal. Under noise σ = 0.4 (accuracy 0.82), flagging the 20% most-uncertain predictions catches **56%** of errors with the ensemble vs 41% (max softmax) and 38% (MC dropout); ensemble mutual information detects uniform-noise OOD inputs with AUROC **0.994**. Bayes-by-backprop on tabular data is accurate and calibrated (0.982 / ECE 0.020) but a **poor OOD detector** (AUROC 0.565) — ReLU networks extrapolate confidently.

Also in [RESULTS.md](docs/results/RESULTS.md): a controlled small-vs-wide architecture comparison for each modality (3 seeds). Notable finding while building the text explainer: occlusion yields exactly zero for saturated predictions (p ≈ 1), while Integrated Gradients still assigns the sentiment word large attribution — a concrete reason not to rely on one method.

## Screenshots

### Dashboard

| | |
| --- | --- |
| ![Image explanations](docs/screenshots/image-explanations.webp) **Image explanations:** six attribution methods side by side with faithfulness scores, uncertainty and a review flag | ![Text explanations](docs/screenshots/text-explanations.webp) **Text explanations:** Integrated Gradients and occlusion per token |
| ![Mechanistic lab](docs/screenshots/mechanistic-lab.webp) **Mechanistic lab:** head-level activation patching vs. ablation | ![Experiments](docs/screenshots/experiments.webp) **Experiments:** controlled small-vs-wide comparison |
| ![Report](docs/screenshots/report.webp) **Research report** generated from the experiment results | ![Mobile](docs/screenshots/mobile.webp) **Mobile layout** (390 px) |

### Research figures

| | |
| --- | --- |
| ![RQ1](docs/screenshots/rq1-agreement.webp) RQ1: agreement between explanation methods | ![RQ2](docs/screenshots/rq2-patching.webp) RQ2: patching recovery vs. ablation damage |
| ![RQ3](docs/screenshots/rq3-reliability.webp) RQ3: reliability diagram under noise | ![RQ4](docs/screenshots/rq4-stability.webp) RQ4: explanation stability under noise |

---

## Features

| Area | What is implemented |
| ---- | ------------------- |
| Multimodal models | CNN (images), MLP (tabular), hand-written transformer (text); small-vs-wide comparison with identical data/seeds |
| Explanations | saliency, grad×input, Integrated Gradients (own implementation, completeness check, Captum cross-check), occlusion, Grad-CAM, LRP-ε, SHAP (Kernel), LIME (tabular + text), token-level IG/occlusion |
| Explanation quality | method agreement (Spearman, top-k overlap), faithfulness (deletion/insertion AUC with random control), stability under perturbation |
| Mechanistic lab | forward-hook recorder, activation patching (CNN channels, transformer heads), head/channel ablation, attention maps, error-associated unit analysis (Welch t) |
| Uncertainty | MC dropout, deep ensembles, Bayes-by-backprop, aleatoric/epistemic decomposition, ECE, NLL, Brier, temperature scaling, reliability diagram |
| Reliability | OOD scores (MSP, entropy, energy, mutual information), risk–coverage / AURC, human-review triage |
| Experiments | controlled runner, tracker (JSONL by default, MLflow with `NEUROLENS_MLFLOW=1`), auto-generated Markdown report |
| Dashboard / API | image / text explanation, uncertainty and review flag, head-patching heatmaps, experiment runner, report viewer |

## How it works

### 1. One interface for every attribution method

```
attribute(model, x, target, method) ──▶ array shaped like x
   saliency · gradxinput · integrated_gradients · occlusion · gradcam · lrp
```

LRP uses the "gradient trick" (`R_in = a · ∂(Σ z·s)/∂a`, `s = R/(z+ε·sign z)`) so it works for any `nn.Sequential` of Linear/Conv/Pool layers. Tests assert it is bounded by the output logit and equals Grad×Input for ReLU networks.

### 2. Activation patching

```
clean run  ─▶ cache activation of component c ──┐
corrupted run ─▶ replace c with the cached one ─▶ logit difference moves back toward clean?
recovery(c) = (patched − corrupted) / (clean − corrupted)      0 = irrelevant, 1 = fully explains the difference
```

The transformer exposes per-head outputs as a patchable tensor (`patch={layer: {head: tensor}}`), so a head can be restored, zeroed or swapped in one forward pass.

### 3. From uncertainty to a human

```
model/ensemble ─▶ probabilities ─▶ entropy, mutual information ─▶ rank ─▶ flag top-k% ─▶ review queue
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[all]"

neurolens-api                      # dashboard → http://127.0.0.1:8000
python scripts/run_research.py     # regenerates docs/results/ (~1 min)
docker compose up --build          # same, in Docker (add --profile tracking for MLflow)
```

```python
from neurolens import research
from neurolens.xai import attributions as A, metrics as M

model, split = research.trained_cnn()
x = split.x_test[:8]; target = model(x).argmax(-1)
ig   = A.attribute(model, x, target, "integrated_gradients")
cam  = A.attribute(model, x, target, "gradcam")
print(M.deletion_insertion(model, x, target, ig))     # is the explanation faithful?
```

## Scripts

| Command | What it does |
| ------- | ------------ |
| `make check` | ruff + pytest (same as CI) |
| `make coverage` | tests with coverage report |
| `make research` | the five experiments → `docs/results/` |
| `make serve` | API + dashboard |

## Project structure

```
neurolens/
├── neurolens/
│   ├── data.py, models.py           offline datasets; CNN / MLP / patchable transformer; fit()
│   ├── xai/    attributions.py  blackbox.py  metrics.py
│   ├── mech/   hooks.py  circuits.py
│   ├── uncertainty/  estimators.py  reliability.py
│   ├── experiments/  runner.py  tracker.py  report.py
│   ├── research.py                  the five research questions
│   └── api/    app.py  run.py  static/index.html
├── scripts/run_research.py          writes docs/results/{RESULTS.md,*.png,results.json}
├── tests/                           42 tests
├── docs/                            ARCHITECTURE.md, DECISIONS.md, results/
└── .github/workflows/               ci.yml, publish.yml
```

## Architecture

```
┌────────────────────────────────────────────────────────────────────────┐
│ api/            FastAPI + static dashboard                              │
├────────────────────────────────────────────────────────────────────────┤
│ research.py     The five research questions                             │
│ experiments/    runner · tracker (JSONL/MLflow) · report                │
├────────────────────────────────────────────────────────────────────────┤
│ xai/            attributions · blackbox (SHAP, LIME) · metrics          │
│ mech/           hooks · circuits (patching, ablation, error units)      │
│ uncertainty/    estimators · reliability (ECE, OOD, selective)          │
├────────────────────────────────────────────────────────────────────────┤
│ models.py       SmallCNN · TabularMLP · TinyTransformerClassifier       │
│ data.py         offline image / tabular / text datasets, OOD generators │
└────────────────────────────────────────────────────────────────────────┘
```

Dependencies point **downwards only**; `xai`, `mech` and `uncertainty` are independent of each other.

More detail, including the reasoning behind the main choices, is in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`docs/DECISIONS.md`](docs/DECISIONS.md).

## Testing

42 tests. Highlights: Integrated Gradients matches Captum and satisfies completeness; saliency matches Captum exactly; LRP is bounded by the output and equals Grad×Input on ReLU nets; deletion/insertion beats a random control; attention rows sum to 1; patching a head with its own activations is the identity; patching *finds* causal heads (high-recovery heads are also necessary); `decompose` satisfies total = aleatoric + epistemic; ECE is exactly 0 for perfect and 0.5 for always-wrong-confident predictions; temperature scaling lowers NLL on overconfident logits; the API rejects bad indices, unknown methods and empty text.

## Security

- Every API field is validated with pydantic (ranges, regex, length limits); unknown methods and out-of-range indices return 4xx.
- The dashboard builds DOM from API data with `textContent` / numeric formatting only for user-controlled strings.
- Docker image runs as a non-root user. No secrets are used; MLflow is opt-in.

## Deployment

`docker compose up --build` serves the API and dashboard on port 8000. The `Publish image` workflow (manual) pushes to GitHub Container Registry. Models are tiny and train on first request (a few seconds) — for large models, load checkpoints instead.

## Configuration

| Variable | Meaning |
| -------- | ------- |
| `NEUROLENS_MLFLOW=1` | log experiments to MLflow in addition to JSONL |
| `NEUROLENS_RUNS_DIR` | where run logs go (default `runs/`) |
| `NEUROLENS_RESULTS_DIR` | where the report is read from |
| `HOST`, `PORT` | for `neurolens-api` |

## Limitations

- **Small models, small data.** Digits (8×8), breast-cancer and a synthetic text task keep every experiment reproducible in a minute on a CPU, but conclusions (e.g. "Grad-CAM is nearly random") are for *these* models; Grad-CAM in particular is designed for deep CNNs with coarse feature maps, and this CNN has two conv layers on 8×8 inputs.
- **No pretrained ImageNet/BERT models.** The sandbox could not download weights. The toolkit takes any `nn.Module` for the gradient methods, but pretrained-model results are **not** reported here.
- **Dashboard is vanilla JS + Plotly, not React.** It is served by FastAPI with no build step (ADR-004).
- **Single seed** for the interpretability questions (RQ1–RQ5); only the architecture comparison uses three seeds. Differences of a few points are within noise.
- **LRP** implements the ε-rule only; **Bayesian** coverage is mean-field Gaussian (Bayes-by-backprop) and MC dropout, not full posteriors.
- Weights & Biases is not integrated (MLflow is, optionally).

## Extending the project

- **New attribution method:** add `f(model, x, target) -> tensor` to `xai/attributions.py` and register it in `IMAGE_METHODS` / `TABULAR_METHODS`; it appears in the agreement and faithfulness tables automatically.
- **New model:** pass any `nn.Module` to the same functions; for patching, expose hook points like `models.TinyTransformerClassifier`.
- **New experiment:** add a function to `research.py`, register it in `ALL`, and a section to `scripts/run_research.py`.

## Future improvements

- Pretrained CNN/ViT/BERT (Hugging Face) with the same pipelines; TransformerLens integration.
- Multiple seeds with confidence intervals for every question; sanity checks for saliency (Adebayo et al.).
- Conformal prediction; React front-end; W&B logging.

## Further documentation

- [Architecture](docs/ARCHITECTURE.md) · [Decisions (ADRs)](docs/DECISIONS.md) · [Results](docs/results/RESULTS.md)
- [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)
