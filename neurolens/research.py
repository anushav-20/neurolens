"""The five research questions, each as a function that returns plain, JSON-serialisable results."""

from __future__ import annotations

import numpy as np
import torch

from neurolens import data
from neurolens.mech import circuits
from neurolens.models import SmallCNN, TabularMLP, TinyTransformerClassifier, accuracy, fit, predict_proba
from neurolens.uncertainty import estimators as est
from neurolens.uncertainty import reliability as rel
from neurolens.xai import attributions as A
from neurolens.xai import blackbox
from neurolens.xai import metrics as M


# ------------------------------------------------------------------ shared
def trained_cnn(seed: int = 0, epochs: int = 30):
    s = data.load_images(seed)
    torch.manual_seed(seed)
    m = SmallCNN()
    fit(m, s.x_train, s.y_train, epochs=epochs, seed=seed)
    return m, s


def trained_mlp(seed: int = 0, epochs: int = 40):
    s = data.load_tabular(seed)
    torch.manual_seed(seed)
    m = TabularMLP(s.x_train.shape[1])
    fit(m, s.x_train, s.y_train, epochs=epochs, seed=seed)
    return m, s


def trained_text(seed: int = 0, epochs: int = 40):
    s = data.load_text(seed=seed)
    torch.manual_seed(seed)
    m = TinyTransformerClassifier(len(s.vocab), 2, d_model=32, n_heads=4, n_layers=2, max_len=data.MAX_LEN)
    fit(m, s.x_train, s.y_train, epochs=epochs, lr=3e-3, seed=seed)
    return m, s


# ------------------------------------------------------------------- RQ1
def rq1_explanation_agreement(n_img: int = 60, n_tab: int = 20, seed: int = 0) -> dict:
    """Do different explanation methods identify the same important features?"""
    out = {}
    m, s = trained_cnn(seed)
    x = s.x_test[:n_img]
    t = predict_proba(m, x).argmax(-1)
    attrs = {k: A.attribute(m, x, t, k) for k in ["saliency", "gradxinput", "integrated_gradients", "occlusion", "gradcam", "lrp"]}
    faith = {k: M.deletion_insertion(m, x, t, v, baseline=0.0) for k, v in attrs.items()}
    rng = np.random.default_rng(seed)
    rand = torch.as_tensor(rng.random(attrs["saliency"].shape), dtype=torch.float32)
    faith["random"] = M.deletion_insertion(m, x, t, rand, baseline=0.0)
    out["image"] = {"agreement": M.agreement_matrix(attrs, k=8),
                    "faithfulness": {k: {"deletion_auc": v["deletion_auc"], "insertion_auc": v["insertion_auc"]} for k, v in faith.items()},
                    "n": n_img}

    mt, st = trained_mlp(seed)
    xt = st.x_test[:n_tab]
    tt = predict_proba(mt, xt).argmax(-1)
    bg = st.x_train.numpy()[:100]
    attrs_t = {
        "gradxinput": A.attribute(mt, xt, tt, "gradxinput", "tabular"),
        "integrated_gradients": A.attribute(mt, xt, tt, "integrated_gradients", "tabular"),
        "lrp": A.attribute(mt, xt, tt, "lrp", "tabular"),
        "shap": torch.as_tensor(blackbox.shap_tabular(mt, bg, xt.numpy(), tt.numpy(), nsamples=300)),
        "lime": torch.as_tensor(blackbox.lime_tabular(mt, bg, xt.numpy(), tt.numpy(), num_samples=1000)),
    }
    faith_t = {k: M.deletion_insertion(mt, xt, tt, v, baseline=0.0) for k, v in attrs_t.items()}
    out["tabular"] = {"agreement": M.agreement_matrix(attrs_t, k=5),
                      "faithfulness": {k: {"deletion_auc": v["deletion_auc"], "insertion_auc": v["insertion_auc"]} for k, v in faith_t.items()},
                      "n": n_tab}
    return out


# ------------------------------------------------------------------- RQ2
def _same_len_flip_pairs(s: data.Split, model, n: int = 60):
    """(clean, corrupt) pairs: the same sentence with its sentiment word swapped for one of opposite polarity."""
    v = s.vocab
    pos, neg = [v[w] for w in data.POSITIVE], [v[w] for w in data.NEGATIVE]
    pairs = []
    for ids in s.x_test:
        sent = [i for i, tok in enumerate(ids.tolist()) if tok in pos or tok in neg]
        if not sent:
            continue
        j = sent[0]
        corrupt = ids.clone()
        corrupt[j] = neg[0] if ids[j].item() in pos else pos[0]
        clean_pred = model(ids[None]).argmax(-1).item()
        corrupt_pred = model(corrupt[None]).argmax(-1).item()
        if clean_pred != corrupt_pred:
            pairs.append((ids[None], corrupt[None], clean_pred, corrupt_pred, j))
        if len(pairs) >= n:
            break
    return pairs


def rq2_activation_patching(seed: int = 0) -> dict:
    """Can activation patching identify internal components responsible for a (wrong) prediction?"""
    out = {}
    # --- transformer: ground truth is that heads must route the sentiment word to the readout
    m, s = trained_text(seed)
    pairs = _same_len_flip_pairs(s, m)
    rec = np.mean([circuits.patch_transformer_heads(m, c, k, cp, kp) for c, k, cp, kp, _ in pairs], axis=0)
    abl = circuits.ablate_transformer_heads(m, s.x_test, s.y_test)
    top = np.unravel_index(np.argsort(-rec.ravel()), rec.shape)
    top_idx = (int(top[0][0]), int(top[1][0]))
    rng = np.random.default_rng(seed)
    rand_drops = [abl[rng.integers(0, rec.shape[0]), rng.integers(0, rec.shape[1])] for _ in range(50)]
    out["transformer"] = {
        "test_accuracy": accuracy(m, s.x_test, s.y_test), "pairs": len(pairs),
        "patch_recovery": rec.tolist(), "ablation_drop": abl.tolist(), "top_head": list(top_idx),
        "top_head_ablation_drop": float(abl[top_idx]), "mean_random_head_ablation_drop": float(np.mean(rand_drops)),
        "corr_patching_vs_ablation": float(np.corrcoef(rec.ravel(), abl.ravel())[0, 1]) if rec.std() and abl.std() else float("nan"),
    }
    # --- CNN: patch channels from a clean same-class image into a misclassified one
    c, si = trained_cnn(seed, epochs=8)  # lightly trained => has errors to study
    pred = predict_proba(c, si.x_test).argmax(-1)
    wrong = (pred != si.y_test).nonzero().flatten().tolist()
    rec_all = []
    for i in wrong[:25]:
        true_y, bad_y = int(si.y_test[i]), int(pred[i])
        clean_idx = ((si.y_test == true_y) & (pred == true_y)).nonzero().flatten()
        if len(clean_idx) == 0:
            continue
        rec_all.append(circuits.patch_cnn_channels(c, si.x_test[clean_idx[0]][None], si.x_test[i][None], 3, true_y, bad_y))
    if rec_all:
        rec_c = np.mean(rec_all, axis=0)
        drops = circuits.ablate_cnn_channels(c, si.x_test, si.y_test, 3)
        out["cnn"] = {"test_accuracy": accuracy(c, si.x_test, si.y_test), "errors_studied": len(rec_all),
                      "channel_recovery": rec_c.tolist(), "channel_ablation_drop": drops.tolist(),
                      "top_channel": int(np.argmax(rec_c)), "error_units": circuits.error_associated_units(c, si.x_test, si.y_test, "net.7")}
    return out


# ------------------------------------------------------------------- RQ3
def _fit_cnn_overconfident(seed: int):
    s = data.load_images(seed)
    torch.manual_seed(seed)
    m = SmallCNN(p=0.0)
    fit(m, s.x_train, s.y_train, epochs=60, lr=5e-3, weight_decay=0.0, seed=seed)
    return m, s


def rq3_confidence_vs_accuracy(seed: int = 0) -> dict:
    """Does higher confidence correspond to higher accuracy?"""
    m, s = _fit_cnn_overconfident(seed)
    out = {}
    for name, x, y in [("in_distribution", s.x_test, s.y_test), ("noise_0.3", data.shift_images(s.x_test, 0.3), s.y_test),
                       ("noise_0.6", data.shift_images(s.x_test, 0.6), s.y_test)]:
        with torch.no_grad():
            logits = m(x)
        p = logits.softmax(-1)
        out[name] = {"accuracy": (p.argmax(-1) == y).float().mean().item(), "mean_confidence": p.max(-1).values.mean().item(),
                     "ece": rel.ece(p, y), "nll": rel.nll(p, y), "brier": rel.brier(p, y), "bins": rel.reliability_bins(p, y)}
    with torch.no_grad():
        val_logits = m(s.x_val)
    ts = rel.TemperatureScaler().fit(val_logits, s.y_val)
    for name, x, y in [("in_distribution", s.x_test, s.y_test), ("noise_0.3", data.shift_images(s.x_test, 0.3), s.y_test)]:
        with torch.no_grad():
            p = ts(m(x)).softmax(-1)
        out[name]["ece_after_temperature_scaling"] = rel.ece(p, y)
    out["temperature"] = ts.temperature
    return out


# ------------------------------------------------------------------- RQ4
def rq4_explanation_stability(seed: int = 0, n: int = 40) -> dict:
    """How do explanations change when inputs are slightly modified?"""
    m, s = trained_cnn(seed)
    x = s.x_test[:n]
    t = predict_proba(m, x).argmax(-1)
    methods = {"saliency": A.saliency, "gradxinput": A.grad_x_input,
               "integrated_gradients": lambda mm, xx, tt: A.integrated_gradients(mm, xx, tt, steps=32),
               "gradcam": A.grad_cam, "lrp": A.lrp_epsilon}
    out = {}
    for noise in (0.02, 0.05, 0.1, 0.2):
        out[str(noise)] = {k: M.stability(m, x, t, fn, noise=noise, n_noise=3, seed=seed) for k, fn in methods.items()}
    return out


# ------------------------------------------------------------------- RQ5
def rq5_uncertainty_for_review(seed: int = 0, n_ens: int = 5) -> dict:
    """Can uncertainty estimation flag unreliable predictions before deployment?"""
    s = data.load_images(seed)

    def factory():
        return SmallCNN(p=0.3)

    def train(m, i):
        fit(m, s.x_train, s.y_train, epochs=30, seed=seed * 100 + i)

    ens = est.DeepEnsemble(factory, n_ens).fit(train)
    single = ens.members[0]
    sets = {"in_distribution": s.x_test, "shifted_noise_0.4": data.shift_images(s.x_test, 0.4),
            "ood_uniform_noise": data.ood_images(len(s.x_test))}
    out = {"ood_auroc": {}, "selective": {}, "calibration": {}}
    preds = {}
    for name, x in sets.items():
        with torch.no_grad():
            logits = single(x)
        det = est.decompose(logits.softmax(-1).unsqueeze(0))
        mc = est.mc_dropout(single, x, 30)
        de = ens.predict(x)
        preds[name] = {"msp": (1 - det["confidence"], det, logits), "mc_dropout": (mc["entropy"], mc, None), "ensemble": (de["entropy"], de, None),
                       "ensemble_mi": (de["mutual_info"], de, None), "energy": (-torch.logsumexp(logits, -1), det, logits)}
    for method in preds["in_distribution"]:
        in_s = preds["in_distribution"][method][0].numpy()
        for ood in ("shifted_noise_0.4", "ood_uniform_noise"):
            out["ood_auroc"].setdefault(method, {})[ood] = rel.ood_auroc(in_s, preds[ood][method][0].numpy())
    y = s.y_test
    for name in ("in_distribution", "shifted_noise_0.4"):
        for method in ("msp", "mc_dropout", "ensemble"):
            u, d, _ = preds[name][method]
            correct = (d["mean"].argmax(-1) == y).numpy()
            rc = rel.risk_coverage(u.numpy(), correct)
            out["selective"].setdefault(name, {})[method] = {
                "accuracy": float(correct.mean()), "aurc": rc["aurc"], "review@10%": rel.review_yield(u.numpy(), correct, 0.10),
                "review@20%": rel.review_yield(u.numpy(), correct, 0.20)}
            out["calibration"].setdefault(name, {})[method] = {"ece": rel.ece(d["mean"], y), "nll": rel.nll(d["mean"], y)}
    # Bayes-by-backprop on tabular data
    st = data.load_tabular(seed)
    bm = est.fit_bayes(est.BayesMLP(st.x_train.shape[1]), st.x_train, st.y_train, epochs=300)
    b_in = est.bayes_predict(bm, st.x_test)
    b_ood = est.bayes_predict(bm, data.ood_tabular(len(st.x_test), st.x_train.shape[1]))
    out["bayes_by_backprop_tabular"] = {"accuracy": (b_in["mean"].argmax(-1) == st.y_test).float().mean().item(),
                                        "ece": rel.ece(b_in["mean"], st.y_test),
                                        "ood_auroc_mutual_info": rel.ood_auroc(b_in["mutual_info"].numpy(), b_ood["mutual_info"].numpy()),
                                        "ood_auroc_entropy": rel.ood_auroc(b_in["entropy"].numpy(), b_ood["entropy"].numpy())}
    return out


ALL = {"rq1_explanation_agreement": rq1_explanation_agreement, "rq2_activation_patching": rq2_activation_patching,
       "rq3_confidence_vs_accuracy": rq3_confidence_vs_accuracy, "rq4_explanation_stability": rq4_explanation_stability,
       "rq5_uncertainty_for_review": rq5_uncertainty_for_review}
