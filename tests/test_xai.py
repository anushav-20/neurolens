import numpy as np
import pytest
import torch
from captum.attr import IntegratedGradients, Saliency

from neurolens.models import predict_proba
from neurolens.xai import attributions as A
from neurolens.xai import blackbox
from neurolens.xai import metrics as M


@pytest.fixture
def batch(cnn, images):
    x = images.x_test[:6]
    return x, predict_proba(cnn, x).argmax(-1)


def test_ig_matches_captum(cnn, batch):
    x, t = batch
    ours = A.integrated_gradients(cnn, x, t, steps=200)
    ref = IntegratedGradients(cnn).attribute(x, target=t, n_steps=200, internal_batch_size=201)
    assert (ours - ref).abs().max() < 0.05


def test_ig_completeness(cnn, batch):
    x, t = batch
    a = A.integrated_gradients(cnn, x, t, steps=200)
    assert A.ig_completeness_gap(cnn, x, t, a).max() < 0.05


def test_saliency_matches_captum(cnn, batch):
    x, t = batch
    ref = Saliency(cnn).attribute(x, target=t, abs=True)
    assert torch.allclose(A.saliency(cnn, x, t), ref, atol=1e-6)


def test_gradcam_in_unit_range_and_input_sized(cnn, batch):
    x, t = batch
    cam = A.grad_cam(cnn, x, t)
    assert cam.shape == (6, 1, 8, 8) and cam.min() >= 0 and cam.max() <= 1 + 1e-6


def test_lrp_bounded_by_output_and_dominates_for_target(cnn, batch):
    x, t = batch
    r = A.lrp_epsilon(cnn, x, t)
    out = cnn(x).gather(1, t.view(-1, 1)).squeeze(1).detach()
    total = r.flatten(1).sum(1)
    assert (total <= out + 1e-4).all() and (total > 0).all()  # bias terms absorb part of the relevance


def test_lrp_equals_gradxinput_for_relu_nets(mlp, tab):
    """Known result: epsilon-LRP == Gradient x Input for piecewise-linear nets as eps -> 0."""
    x = tab.x_test[:5]
    t = predict_proba(mlp, x).argmax(-1)
    assert torch.allclose(A.lrp_epsilon(mlp, x, t, eps=1e-9), A.grad_x_input(mlp, x, t), atol=1e-3)


def test_unknown_method_rejected(cnn, batch):
    with pytest.raises(ValueError):
        A.attribute(cnn, *batch, "magic")


def test_deletion_insertion_beats_random(cnn, batch):
    x, t = batch
    good = M.deletion_insertion(cnn, x, t, A.integrated_gradients(cnn, x, t, steps=32))
    rnd = M.deletion_insertion(cnn, x, t, torch.rand_like(x))
    assert good["deletion_auc"] < rnd["deletion_auc"] and good["insertion_auc"] > rnd["insertion_auc"]


def test_agreement_matrix_is_symmetric_with_unit_diagonal(cnn, batch):
    x, t = batch
    attrs = {"a": A.saliency(cnn, x, t), "b": A.grad_x_input(cnn, x, t)}
    m = M.agreement_matrix(attrs, k=5)
    assert m["a"]["a"]["spearman"] == pytest.approx(1.0)
    assert m["a"]["b"]["spearman"] == pytest.approx(m["b"]["a"]["spearman"])


def test_rank_correlation_edge_cases():
    assert M.rank_correlation([1, 1, 1], [1, 2, 3]) == 0.0
    assert M.rank_correlation([1, 2, 3], [3, 6, 9]) == pytest.approx(1.0)
    assert M.topk_overlap([5, 4, 0, 0], [0, 0, 4, 5], k=2) == 0.0


def test_stability_decreases_with_noise(cnn, batch):
    x, t = batch
    small = M.stability(cnn, x, t, A.saliency, noise=0.01)["mean_spearman"]
    large = M.stability(cnn, x, t, A.saliency, noise=0.3)["mean_spearman"]
    assert small > large


def test_shap_and_lime_shapes(mlp, tab):
    x = tab.x_test[:2].numpy()
    bg = tab.x_train.numpy()[:50]
    t = np.array([0, 1])
    assert blackbox.shap_tabular(mlp, bg, x, t, nsamples=60).shape == (2, 30)
    assert blackbox.lime_tabular(mlp, bg, x, t, num_samples=200).shape == (2, 30)


def test_text_ig_highlights_sentiment_word(tfm, text):
    from neurolens import data

    ids = torch.tensor([data.encode("the movie was really good", text.vocab)])
    t = predict_proba(tfm, ids).argmax(-1)
    attr = A.token_ig(tfm, ids, t)[0, :5]
    assert int(attr.abs().argmax()) == 4  # "good"
