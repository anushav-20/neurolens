"""Small, fully offline datasets for the three modalities NeuroLens analyses.

* images  -> scikit-learn ``digits`` (8x8 handwritten digits, 10 classes)
* tabular -> scikit-learn ``breast_cancer`` (30 features, 2 classes)
* text    -> a synthetic sentiment corpus with negation (so token-level
             explanations have a known ground truth)

Everything is deterministic given a seed and needs no network access.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass
class Split:
    """Train / validation / test tensors plus metadata."""

    x_train: torch.Tensor
    y_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor
    num_classes: int
    feature_names: list[str] | None = None
    vocab: dict[str, int] | None = None


def _split(x: np.ndarray, y: np.ndarray, seed: int, long_x: bool = False):
    x_tr, x_tmp, y_tr, y_tmp = train_test_split(x, y, test_size=0.4, random_state=seed, stratify=y)
    x_va, x_te, y_va, y_te = train_test_split(x_tmp, y_tmp, test_size=0.5, random_state=seed, stratify=y_tmp)
    fx = (lambda a: torch.as_tensor(a, dtype=torch.long)) if long_x else (lambda a: torch.as_tensor(a, dtype=torch.float32))
    fy = lambda a: torch.as_tensor(a, dtype=torch.long)  # noqa: E731
    return fx(x_tr), fy(y_tr), fx(x_va), fy(y_va), fx(x_te), fy(y_te)


def load_images(seed: int = 0) -> Split:
    d = load_digits()
    x = (d.images / 16.0).astype(np.float32)[:, None, :, :]
    return Split(*_split(x, d.target, seed), num_classes=10)


def load_tabular(seed: int = 0) -> Split:
    d = load_breast_cancer()
    x = StandardScaler().fit_transform(d.data).astype(np.float32)
    return Split(*_split(x, d.target, seed), num_classes=2, feature_names=list(d.feature_names))


POSITIVE = ["good", "great", "excellent", "wonderful", "superb", "lovely"]
NEGATIVE = ["bad", "awful", "terrible", "poor", "horrible", "dreadful"]
NEUTRAL = ["the", "movie", "was", "plot", "acting", "really", "film", "story", "and", "a", "very", "scene"]
NEGATORS = ["not", "never"]
PAD, UNK = "<pad>", "<unk>"
MAX_LEN = 12


def build_vocab() -> dict[str, int]:
    words = [PAD, UNK, *NEUTRAL, *POSITIVE, *NEGATIVE, *NEGATORS]
    return {w: i for i, w in enumerate(words)}


def encode(text: str, vocab: dict[str, int], max_len: int = MAX_LEN) -> list[int]:
    ids = [vocab.get(w, vocab[UNK]) for w in text.lower().split()][:max_len]
    return ids + [vocab[PAD]] * (max_len - len(ids))


def decode(ids, vocab: dict[str, int]) -> list[str]:
    inv = {i: w for w, i in vocab.items()}
    return [inv[int(i)] for i in ids]


def make_sentence(rng: np.random.Generator) -> tuple[str, int]:
    """One review. Label is the polarity of the single sentiment word, flipped by a negator."""
    n = int(rng.integers(5, MAX_LEN))
    words = list(rng.choice(NEUTRAL, size=n))
    pos = int(rng.integers(0, n - 1))
    positive = bool(rng.integers(0, 2))
    sentiment = str(rng.choice(POSITIVE if positive else NEGATIVE))
    negated = rng.random() < 0.3
    words[pos] = sentiment
    if negated:
        words.insert(pos, str(rng.choice(NEGATORS)))
        words = words[:MAX_LEN]
    label = int(positive) ^ int(negated)
    return " ".join(words), label


def load_text(n: int = 3000, seed: int = 0) -> Split:
    rng = np.random.default_rng(seed)
    vocab = build_vocab()
    rows = [make_sentence(rng) for _ in range(n)]
    x = np.array([encode(t, vocab) for t, _ in rows])
    y = np.array([lab for _, lab in rows])
    s = Split(*_split(x, y, seed, long_x=True), num_classes=2)
    s.vocab = vocab
    return s


# --------------------------------------------------------------------- OOD / shift
def ood_images(n: int, seed: int = 0) -> torch.Tensor:
    """Uniform-noise 'digits' that look nothing like the training set."""
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, 1, 8, 8, generator=g)


def shift_images(x: torch.Tensor, noise: float = 0.3, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return (x + noise * torch.randn(x.shape, generator=g)).clamp(0, 1)


def ood_tabular(n: int, dim: int, seed: int = 0, scale: float = 4.0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return scale * torch.randn(n, dim, generator=g)
