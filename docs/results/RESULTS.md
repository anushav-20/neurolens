# NeuroLens research results
_Generated 2026-11-30 15:58 UTC_

## RQ1 - Do explanation methods identify the same features?

![agreement](rq1_agreement.png)

Faithfulness (lower deletion AUC and higher insertion AUC = more faithful; `random` is the control):

| modality | method | deletion_auc | insertion_auc |
|---|---|---|---|
| image | saliency | 0.4069 | 0.4519 |
| image | gradxinput | 0.2039 | 0.7808 |
| image | integrated_gradients | 0.1626 | 0.8216 |
| image | occlusion | 0.1597 | 0.8191 |
| image | gradcam | 0.4116 | 0.5074 |
| image | lrp | 0.2039 | 0.7808 |
| image | random | 0.5017 | 0.4905 |
| tabular | gradxinput | 0.7596 | 0.9510 |
| tabular | integrated_gradients | 0.7579 | 0.9504 |
| tabular | lrp | 0.7596 | 0.9510 |
| tabular | shap | 0.6685 | 0.9728 |
| tabular | lime | 0.7799 | 0.9560 |

## RQ2 - Can activation patching find components behind incorrect predictions?

![patching](rq2_patching.png)

- Text transformer test accuracy: **1.000**; 60 minimal pairs (same sentence, sentiment word swapped).
- Top head by patching: layer 1, head 1. Ablating it drops accuracy by **0.365** vs **0.053** for a random head.
- Correlation between patching recovery and ablation drop across all heads: **0.991**.
- CNN (lightly trained, accuracy 0.956): patched 16 misclassified digits with a clean same-class image; top channel at the last conv layer = 5.

## RQ3 - Does higher confidence mean higher accuracy?

![reliability](rq3_reliability.png)

| split | accuracy | mean_confidence | ece | nll | brier | ece_after_temperature_scaling |
|---|---|---|---|---|---|---|
| in_distribution | 0.9750 | 0.9910 | 0.0207 | 0.1085 | 0.0426 | 0.0244 |
| noise_0.3 | 0.8694 | 0.9477 | 0.0845 | 0.6673 | 0.2234 | 0.0817 |
| noise_0.6 | 0.5139 | 0.8901 | 0.3778 | 3.7002 | 0.8361 |  |

Fitted temperature: 1.042.

## RQ4 - How do explanations change when the input is slightly modified?

![stability](rq4_stability.png)

Only perturbations that leave the predicted class unchanged are counted.

| noise | saliency | gradxinput | integrated_gradients | gradcam | lrp |
|---|---|---|---|---|---|
| 0.02 | 0.9452 | 0.8965 | 0.9107 | 0.9823 | 0.8966 |
| 0.05 | 0.8805 | 0.8277 | 0.8583 | 0.9390 | 0.8276 |
| 0.1 | 0.7916 | 0.7302 | 0.7809 | 0.8712 | 0.7302 |
| 0.2 | 0.6541 | 0.5680 | 0.6331 | 0.7208 | 0.5680 |

## RQ5 - Can uncertainty estimation flag unreliable predictions?

OOD detection AUROC (in-distribution test set vs. shifted / noise inputs):

| score | shifted_noise_0.4 | ood_uniform_noise |
|---|---|---|
| msp | 0.8373 | 0.9468 |
| mc_dropout | 0.8390 | 0.9625 |
| ensemble | 0.8902 | 0.9899 |
| ensemble_mi | 0.8996 | 0.9940 |
| energy | 0.8273 | 0.9714 |

Human-review triage (flag the most uncertain 10% / 20% of predictions):

| split | method | accuracy | aurc | errors_caught@10% | errors_caught@20% | acc_unflagged@20% |
|---|---|---|---|---|---|---|
| in_distribution | msp | 0.9750 | 0.0014 | 0.8889 | 0.8889 | 0.9965 |
| in_distribution | mc_dropout | 0.9750 | 0.0012 | 0.8889 | 1.0000 | 1.0000 |
| in_distribution | ensemble | 0.9861 | 0.0005 | 1.0000 | 1.0000 | 1.0000 |
| shifted_noise_0.4 | msp | 0.7389 | 0.1110 | 0.2234 | 0.4149 | 0.8090 |
| shifted_noise_0.4 | mc_dropout | 0.7361 | 0.1197 | 0.2211 | 0.3789 | 0.7951 |
| shifted_noise_0.4 | ensemble | 0.8167 | 0.0607 | 0.3333 | 0.5606 | 0.8993 |

Bayes-by-backprop MLP on tabular data: accuracy 0.982, ECE 0.020; OOD AUROC 0.565 (mutual information) / 0.462 (entropy).

## Controlled architecture comparison (3 seeds each)

| modality | architecture | params | accuracy | accuracy_std | ece | nll | train_seconds |
|---|---|---|---|---|---|---|---|
| image | small | 9242 | 0.9778 | 0.0039 | 0.0147 | 0.0797 | 1.2420 |
| image | wide | 28026 | 0.9787 | 0.0026 | 0.0164 | 0.0599 | 1.5473 |
| tabular | small | 802 | 0.9795 | 0.0041 | 0.0158 | 0.0583 | 0.1249 |
| tabular | wide | 20738 | 0.9825 | 0.0072 | 0.0207 | 0.0874 | 0.2094 |
| text | small | 3986 | 0.9989 | 0.0008 | 0.0012 | 0.0054 | 3.0782 |
| text | wide | 26818 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 6.8011 |
