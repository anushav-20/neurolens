"""Run all five research questions and write docs/results/{results.json,RESULTS.md,*.png}.

    python scripts/run_research.py            # ~1 minute on a laptop CPU
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurolens import research as R  # noqa: E402
from neurolens.experiments.report import build_report, table  # noqa: E402
from neurolens.experiments.runner import ExperimentConfig, run_experiment  # noqa: E402
from neurolens.experiments.tracker import Tracker  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "results"
OUT.mkdir(parents=True, exist_ok=True)


def heat(ax, mat, labels, title, vmin=None, vmax=None, fmt="{:.2f}"):
    im = ax.imshow(mat, cmap="viridis", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, fmt.format(mat[i][j]), ha="center", va="center", color="w", fontsize=7)
    ax.set_title(title)
    return im


def main():
    res = {name: fn() for name, fn in R.ALL.items()}
    arch = {m: run_experiment(ExperimentConfig(modality=m, epochs=25 if m != "text" else 30), Tracker("architectures", OUT / "runs")) for m in ("image", "tabular", "text")}
    res["architectures"] = arch
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    sections = []

    # ---- RQ1
    rq1 = res["rq1_explanation_agreement"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, mod in zip(axes, ("image", "tabular")):
        names = list(rq1[mod]["agreement"])
        mat = [[rq1[mod]["agreement"][a][b]["spearman"] for b in names] for a in names]
        heat(ax, mat, names, f"{mod}: mean Spearman between methods", -0.2, 1)
    fig.tight_layout(); fig.savefig(OUT / "rq1_agreement.png", dpi=140); plt.close(fig)
    rows = [{"modality": m, "method": k, **v} for m in ("image", "tabular") for k, v in rq1[m]["faithfulness"].items()]
    sections.append(("RQ1 - Do explanation methods identify the same features?",
                     "![agreement](rq1_agreement.png)\n\nFaithfulness (lower deletion AUC and higher insertion AUC = more faithful; `random` is the control):\n\n"
                     + table(rows, ["modality", "method", "deletion_auc", "insertion_auc"])))

    # ---- RQ2
    rq2 = res["rq2_activation_patching"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, key, title in zip(axes, ("patch_recovery", "ablation_drop"), ("Patching recovery", "Ablation accuracy drop")):
        im = ax.imshow(np.array(rq2["transformer"][key]), cmap="magma"); ax.set_title(title + " (layer x head)")
        ax.set_xlabel("head"); ax.set_ylabel("layer"); fig.colorbar(im, ax=ax)
    fig.tight_layout(); fig.savefig(OUT / "rq2_patching.png", dpi=140); plt.close(fig)
    t = rq2["transformer"]
    body = (f"![patching](rq2_patching.png)\n\n- Text transformer test accuracy: **{t['test_accuracy']:.3f}**; {t['pairs']} minimal pairs (same sentence, sentiment word swapped).\n"
            f"- Top head by patching: layer {t['top_head'][0]}, head {t['top_head'][1]}. Ablating it drops accuracy by **{t['top_head_ablation_drop']:.3f}** vs **{t['mean_random_head_ablation_drop']:.3f}** for a random head.\n"
            f"- Correlation between patching recovery and ablation drop across all heads: **{t['corr_patching_vs_ablation']:.3f}**.\n")
    if "cnn" in rq2:
        c = rq2["cnn"]
        body += (f"- CNN (lightly trained, accuracy {c['test_accuracy']:.3f}): patched {c['errors_studied']} misclassified digits with a clean same-class image; top channel at the last conv layer = {c['top_channel']}.\n")
    sections.append(("RQ2 - Can activation patching find components behind incorrect predictions?", body))

    # ---- RQ3
    rq3 = res["rq3_confidence_vs_accuracy"]
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    for name in ("in_distribution", "noise_0.3", "noise_0.6"):
        b = rq3[name]["bins"]; ax.plot(b["confidence"], b["accuracy"], "o-", label=name)
    ax.set_xlabel("confidence"); ax.set_ylabel("accuracy"); ax.legend(); ax.set_title("Reliability diagram")
    fig.tight_layout(); fig.savefig(OUT / "rq3_reliability.png", dpi=140); plt.close(fig)
    rows = [{"split": k, **{m: v for m, v in rq3[k].items() if m != "bins"}} for k in ("in_distribution", "noise_0.3", "noise_0.6")]
    sections.append(("RQ3 - Does higher confidence mean higher accuracy?",
                     "![reliability](rq3_reliability.png)\n\n" + table(rows, ["split", "accuracy", "mean_confidence", "ece", "nll", "brier", "ece_after_temperature_scaling"])
                     + f"\n\nFitted temperature: {rq3['temperature']:.3f}."))

    # ---- RQ4
    rq4 = res["rq4_explanation_stability"]
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    for method in next(iter(rq4.values())):
        ax.plot([float(n) for n in rq4], [rq4[n][method]["mean_spearman"] for n in rq4], "o-", label=method)
    ax.set_xlabel("input noise std"); ax.set_ylabel("mean Spearman vs. original explanation"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "rq4_stability.png", dpi=140); plt.close(fig)
    rows = [{"noise": n, **{k: v["mean_spearman"] for k, v in d.items()}} for n, d in rq4.items()]
    sections.append(("RQ4 - How do explanations change when the input is slightly modified?",
                     "![stability](rq4_stability.png)\n\nOnly perturbations that leave the predicted class unchanged are counted.\n\n" + table(rows, ["noise", *next(iter(rq4.values())).keys()])))

    # ---- RQ5
    rq5 = res["rq5_uncertainty_for_review"]
    rows = [{"score": k, **v} for k, v in rq5["ood_auroc"].items()]
    sel = [{"split": s, "method": m, "accuracy": v["accuracy"], "aurc": v["aurc"], "errors_caught@10%": v["review@10%"]["errors_caught"],
            "errors_caught@20%": v["review@20%"]["errors_caught"], "acc_unflagged@20%": v["review@20%"]["accuracy_unflagged"]}
           for s, d in rq5["selective"].items() for m, v in d.items()]
    b = rq5["bayes_by_backprop_tabular"]
    sections.append(("RQ5 - Can uncertainty estimation flag unreliable predictions?",
                     "OOD detection AUROC (in-distribution test set vs. shifted / noise inputs):\n\n" + table(rows, ["score", "shifted_noise_0.4", "ood_uniform_noise"])
                     + "\n\nHuman-review triage (flag the most uncertain 10% / 20% of predictions):\n\n"
                     + table(sel, ["split", "method", "accuracy", "aurc", "errors_caught@10%", "errors_caught@20%", "acc_unflagged@20%"])
                     + f"\n\nBayes-by-backprop MLP on tabular data: accuracy {b['accuracy']:.3f}, ECE {b['ece']:.3f}; OOD AUROC {b['ood_auroc_mutual_info']:.3f} (mutual information) / "
                       f"{b['ood_auroc_entropy']:.3f} (entropy)."))

    # ---- architectures
    rows = [r for m in arch.values() for r in m]
    sections.append(("Controlled architecture comparison (3 seeds each)",
                     table(rows, ["modality", "architecture", "params", "accuracy", "accuracy_std", "ece", "nll", "train_seconds"])))
    (OUT / "RESULTS.md").write_text(build_report("NeuroLens research results", sections))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
