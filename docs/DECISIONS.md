# Architecture Decision Records

Short records of significant technical choices: context, decision, consequences. New decisions are appended; old ones are superseded, never rewritten.

---

## ADR-001: Small offline datasets and from-scratch models

**Context.** The environment cannot download pretrained weights or datasets, and results should be reproducible by anyone in minutes.

**Decision.** Use scikit-learn's digits and breast-cancer plus a synthetic text task with a *known* ground truth (negation flips polarity); train small models in seconds.

**Consequences.** + Fully reproducible; token-level explanations can be checked against ground truth. − Findings are about these models; pretrained-model results are explicitly out of scope until weights are reachable.

---

## ADR-002: Implement the attribution methods rather than only wrapping libraries

**Context.** Wrapping Captum would be shorter but hides the mechanics, and the project is about understanding them.

**Decision.** Write saliency, IG, Grad-CAM, occlusion and LRP directly, and **cross-check against Captum in tests**; use SHAP/LIME as libraries (their algorithms are not the point).

**Consequences.** + Inspectable and verified. − More code to maintain.

---

## ADR-003: Hand-written transformer with explicit head tensors

**Context.** Patching heads in `nn.TransformerEncoder` or HF models needs fragile hook gymnastics.

**Decision.** A 60-line attention module that returns per-head outputs and accepts `patch` / `ablate` arguments.

**Consequences.** + Head-level interventions are one argument. − Not a pretrained model; the same hook pattern would need adapting for HF models.

---

## ADR-004: Vanilla JS dashboard served by FastAPI instead of React

**Context.** The brief lists React; a React build adds a Node toolchain, a second CI job and a second deployable for a dashboard whose job is to call 6 endpoints.

**Decision.** One static HTML file (Plotly from CDN) served by the API.

**Consequences.** + `pip install` is the only step; one container. − Not a React app; a React front-end is listed under future work and would talk to the same API.

---

## ADR-005: Report the controls and the negative results

**Context.** Explanation methods are easy to over-trust.

**Decision.** Every faithfulness table includes a random control; findings such as "Grad-CAM ≈ random here", "temperature scaling did not help", and "Bayes-by-backprop is a poor OOD detector" stay in the README.

**Consequences.** + Claims are calibrated. − Less flattering headline numbers.

---

## ADR-006: JSONL tracker by default, MLflow opt-in

**Context.** MLflow is heavy, needs a server for team use, and many runs are throw-away.

**Decision.** `Tracker` appends JSON lines; `NEUROLENS_MLFLOW=1` mirrors to MLflow when installed.

**Consequences.** + Zero setup, diffable logs. − No UI unless MLflow is enabled; W&B is not integrated.
