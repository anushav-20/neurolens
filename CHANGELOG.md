# Changelog

## 0.1.0

### Added
- Attribution engine: saliency, grad×input, Integrated Gradients, occlusion, Grad-CAM, LRP-ε, SHAP, LIME; agreement / faithfulness / stability metrics.
- Mechanistic lab: hook recorder, activation patching (CNN channels, transformer heads), ablation, attention maps, error-unit analysis.
- Uncertainty: MC dropout, deep ensembles, Bayes-by-backprop, calibration, OOD scores, risk–coverage, review triage.
- Experiment runner, tracker (JSONL / MLflow), report generator.
- FastAPI service and research dashboard.
- CI (lint + tests + coverage gate + Docker build), manual image publish.

### Notes
- Found while building the text explainer: occlusion returns exactly 0 for saturated predictions; documented in the README.
- Fixed: the architecture-comparison loader passed the seed as the sample count for the text dataset.
