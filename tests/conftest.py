import pytest
import torch

from neurolens import data
from neurolens.models import SmallCNN, TabularMLP, TinyTransformerClassifier, fit


@pytest.fixture(scope="session")
def images():
    return data.load_images(0)


@pytest.fixture(scope="session")
def cnn(images):
    torch.manual_seed(0)
    m = SmallCNN()
    fit(m, images.x_train, images.y_train, epochs=15)
    return m


@pytest.fixture(scope="session")
def tab():
    return data.load_tabular(0)


@pytest.fixture(scope="session")
def mlp(tab):
    torch.manual_seed(0)
    m = TabularMLP(tab.x_train.shape[1])
    fit(m, tab.x_train, tab.y_train, epochs=25)
    return m


@pytest.fixture(scope="session")
def text():
    return data.load_text(3000, seed=0)


@pytest.fixture(scope="session")
def tfm(text):
    torch.manual_seed(0)
    m = TinyTransformerClassifier(len(text.vocab), 2, d_model=32, n_heads=4, n_layers=2, max_len=data.MAX_LEN)
    fit(m, text.x_train, text.y_train, epochs=40)
    return m
