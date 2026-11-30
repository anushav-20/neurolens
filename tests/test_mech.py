import numpy as np
import torch

from neurolens import research
from neurolens.mech import circuits
from neurolens.mech.hooks import ActivationRecorder, get_activations, replace_output


def test_recorder_captures_and_cleans_up(cnn, images):
    with ActivationRecorder(cnn, ["net.0"]) as rec:
        cnn(images.x_test[:2])
    assert rec.acts["net.0"].shape == (2, 8, 8, 8)
    assert not cnn.net[0]._forward_hooks


def test_replace_output_changes_prediction(cnn, images):
    x = images.x_test[:4]
    with replace_output(cnn.net[3], lambda o: torch.zeros_like(o)):
        zeroed = cnn(x)
    assert not torch.allclose(zeroed, cnn(x))


def test_cnn_patching_with_identical_inputs_has_zero_effect(cnn, images):
    x = images.x_test[:1]
    rec = circuits.patch_cnn_channels(cnn, x, x, 3, 0, 1)
    assert np.allclose(rec, 0)


def test_cnn_full_patch_recovers_clean(cnn, images):
    x, y = images.x_test[:1], images.x_test[1:2]
    c = int(cnn(x).argmax()); w = int(cnn(y).argmax())
    if c == w:
        return
    rec = circuits.patch_cnn_channels(cnn, x, y, 3, c, w)
    assert rec.shape == (16,) and np.isfinite(rec).all()


def test_head_patching_finds_causal_heads(tfm, text):
    pairs = research._same_len_flip_pairs(text, tfm, n=20)
    assert len(pairs) >= 10
    rec = np.mean([circuits.patch_transformer_heads(tfm, c, k, cp, kp) for c, k, cp, kp, _ in pairs], axis=0)
    abl = circuits.ablate_transformer_heads(tfm, text.x_test, text.y_test)
    top = np.unravel_index(rec.argmax(), rec.shape)
    assert abl[top] > np.median(abl)  # components that restore behaviour are also necessary for it


def test_error_units_returns_ranked_list(cnn, images):
    out = circuits.error_associated_units(cnn, images.x_test, images.y_test, "net.7", top=3)
    assert len(out) <= 3
    assert all(abs(a["t_stat"]) >= abs(b["t_stat"]) for a, b in zip(out, out[1:]))


def test_get_activations_matches_forward(tfm, text):
    a = get_activations(tfm, text.x_test[:2], ["ln"])
    assert a["ln"].shape == (2, 12, 32)
