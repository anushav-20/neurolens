import numpy as np
import pytest
import torch

from neurolens import data
from neurolens.models import SmallCNN, fit
from neurolens.uncertainty import estimators as est
from neurolens.uncertainty import reliability as rel


def test_decompose_identities():
    probs = torch.softmax(torch.randn(8, 5, 3), -1)
    d = est.decompose(probs)
    assert torch.allclose(d["entropy"], d["aleatoric"] + d["mutual_info"], atol=1e-5)
    assert (d["mutual_info"] >= 0).all()


def test_identical_members_have_zero_epistemic():
    p = torch.softmax(torch.randn(1, 4, 3), -1).repeat(5, 1, 1)
    assert est.decompose(p)["mutual_info"].max() < 1e-6


def test_mc_dropout_is_stochastic_and_restores_eval(cnn, images):
    out = est.mc_dropout(cnn, images.x_test[:5], 10)
    assert out["mutual_info"].max() > 0
    assert not cnn.net[8].training


def test_ensemble_beats_or_matches_single(images):
    ens = est.DeepEnsemble(lambda: SmallCNN(), 3).fit(lambda m, i: fit(m, images.x_train, images.y_train, epochs=10, seed=i))
    acc_e = (ens.predict(images.x_test)["mean"].argmax(-1) == images.y_test).float().mean()
    acc_1 = (ens.members[0](images.x_test).argmax(-1) == images.y_test).float().mean()
    assert acc_e >= acc_1 - 0.02


def test_ece_perfect_and_overconfident():
    y = torch.tensor([0, 1, 0, 1])
    perfect = torch.tensor([[1.0, 0], [0, 1.0], [1.0, 0], [0, 1.0]])
    assert rel.ece(perfect, y) == pytest.approx(0, abs=1e-6)
    wrong = torch.tensor([[0.0, 1.0]] * 4)
    assert rel.ece(wrong, y) == pytest.approx(0.5, abs=1e-6)


def test_temperature_scaling_reduces_nll_on_overconfident_logits():
    torch.manual_seed(0)
    y = torch.randint(0, 3, (500,))
    logits = torch.nn.functional.one_hot(y, 3).float() * 4 + torch.randn(500, 3) * 3  # noisy yet large -> overconfident
    ts = rel.TemperatureScaler().fit(logits, y)
    assert ts.temperature > 1
    assert rel.nll(ts(logits).softmax(-1), y) < rel.nll(logits.softmax(-1), y)


def test_ood_auroc_extremes():
    assert rel.ood_auroc(np.zeros(10), np.ones(10)) == 1.0
    assert rel.ood_auroc(np.ones(10), np.zeros(10)) == 0.0


def test_risk_coverage_and_review_flagging():
    u = np.array([0.1, 0.2, 0.9, 0.8])
    correct = np.array([1, 1, 0, 0])
    assert rel.risk_coverage(u, correct)["risk"][1] == 0.0
    mask = rel.flag_for_review(u, 0.5)
    assert mask.tolist() == [False, False, True, True]
    assert rel.review_yield(u, correct, 0.5)["errors_caught"] == 1.0


def test_bayes_mlp_trains_and_kl_is_positive(tab):
    m = est.fit_bayes(est.BayesMLP(30), tab.x_train, tab.y_train, epochs=100)
    out = est.bayes_predict(m, tab.x_test, 20)
    assert (out["mean"].argmax(-1) == tab.y_test).float().mean() > 0.9
    assert m.kl() > 0


def test_uncertainty_higher_on_noise_images(cnn, images):
    ens_in = est.mc_dropout(cnn, images.x_test, 20)["entropy"].mean()
    ens_out = est.mc_dropout(cnn, data.ood_images(len(images.x_test)), 20)["entropy"].mean()
    assert ens_out > ens_in
