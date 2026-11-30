import torch

from neurolens import data
from neurolens.models import TransformerCache, accuracy


def test_splits_are_disjoint_and_sized(images):
    assert len(images.x_train) + len(images.x_val) + len(images.x_test) == 1797
    assert images.x_train.shape[1:] == (1, 8, 8)


def test_text_labels_follow_negation_rule():
    rng = __import__("numpy").random.default_rng(0)
    for _ in range(200):
        sent, label = data.make_sentence(rng)
        words = sent.split()
        pos = any(w in data.POSITIVE for w in words)
        negated = any(w in data.NEGATORS for w in words)
        assert label == int(pos) ^ int(negated)


def test_models_learn(cnn, images, mlp, tab, tfm, text):
    assert accuracy(cnn, images.x_test, images.y_test) > 0.9
    assert accuracy(mlp, tab.x_test, tab.y_test) > 0.9
    assert accuracy(tfm, text.x_test, text.y_test) > 0.9


def test_transformer_cache_shapes(tfm, text):
    cache = TransformerCache()
    tfm(text.x_test[:4], cache=cache)
    assert len(cache.attn) == 2 and cache.attn[0].shape == (4, 4, data.MAX_LEN, data.MAX_LEN)
    assert torch.allclose(cache.attn[0].sum(-1), torch.ones(4, 4, data.MAX_LEN), atol=1e-5)


def test_head_patch_with_own_activations_is_identity(tfm, text):
    ids = text.x_test[:3]
    cache = TransformerCache()
    base = tfm(ids, cache=cache)
    patched = tfm(ids, patch={0: {1: cache.heads[0][:, 1]}})
    assert torch.allclose(base, patched, atol=1e-5)
