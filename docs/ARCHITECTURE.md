# Architecture

How NeuroLens is put together and why. The [README](../README.md) gives the overview; this is the reference for someone about to change the code.

## 1. Goals

1. **One question, many methods:** every explanation method shares a signature so they can be compared directly.
2. **Causal, not just correlational:** interpretability claims are backed by interventions (patching, ablation), not only visualisations.
3. **Reliability is measurable:** calibration, OOD detection and review triage have exact definitions and tests.
4. **Reproducible:** offline data, explicit seeds, every reported number produced by a script.

## 2. Layers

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

## 3. Models

- `SmallCNN`: `net` is a plain `nn.Sequential` (needed by LRP); `target_layer` marks the Grad-CAM layer.
- `TinyTransformerClassifier`: hand-written attention returns the attention matrix **and** per-head outputs `(b, h, t, dh)`. `forward(ids, patch={layer: {head: tensor}}, ablate={layer: {heads}}, cache=...)` makes heads first-class, and `forward_embeds` allows Integrated Gradients over embeddings.

## 4. Explanation metrics

| Metric | Definition | Reading |
| ------ | ---------- | ------- |
| Agreement | mean per-sample Spearman of `|attribution|`, top-k overlap | do methods rank features alike? |
| Deletion AUC | remove features most-important-first, AUC of target probability | lower = more faithful |
| Insertion AUC | add features most-important-first from a baseline | higher = more faithful |
| Stability | Spearman between explanations of `x` and `x+noise` (prediction unchanged only) | robustness of the explanation |

A random-attribution control is always computed; a method no better than random is not explaining the model.

## 5. Patching

`mech/circuits.py` implements "restore" patching: the corrupted run receives a clean activation for one component. Normalised recovery `(patched − corrupted)/(clean − corrupted)` is averaged over pairs. For CNNs the component is a channel of a chosen conv layer (via `replace_output` hooks); for the transformer, an `(layer, head)`. Ablation uses zeroing (or batch-mean for channels). Pairs must be position-aligned (same length).

## 6. Uncertainty

`decompose` takes `(S, N, C)` probability samples and returns mean, total entropy, expected entropy (aleatoric) and mutual information (epistemic). Sources: MC dropout (only `nn.Dropout` modules are switched to train), `DeepEnsemble` (independent seeds), `BayesMLP` (mean-field Gaussian, KL-weighted ELBO). `reliability.py` holds ECE, NLL, Brier, temperature scaling, OOD scores/AUROC, risk–coverage and `review_yield`.

## 7. API

`/api/image/{predict,explain,uncertainty}`, `/api/text/{explain,patching}`, `/api/experiments[/run]`, `/api/report`. Bundles of trained models are `lru_cache`d, so the first request trains (seconds) and later ones are instant. Requests are validated by pydantic models.

## 8. Testing strategy

Cross-checks against reference implementations (Captum), known mathematical identities (LRP = Grad×Input for ReLU nets; entropy = aleatoric + epistemic), and behaviours (patching identifies necessary heads). See `tests/`.
