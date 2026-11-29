import pytest
import torch

from mellow.config import MODEL_PRESETS, GPTConfig, get_model_config
from mellow.utils import get_device, set_seed


def test_get_device_is_valid():
    assert get_device().type in {"mps", "cpu"}


def test_get_device_override():
    assert get_device("cpu").type == "cpu"


def test_set_seed_reproducible():
    set_seed(0)
    a = torch.randn(5)
    set_seed(0)
    b = torch.randn(5)
    assert torch.equal(a, b)


@pytest.mark.parametrize("name", list(MODEL_PRESETS))
def test_presets_valid(name):
    cfg = get_model_config(name)
    assert cfg.n_embd % cfg.n_head == 0
    assert cfg.head_size * cfg.n_head == cfg.n_embd


def test_override():
    assert get_model_config("debug", vocab_size=100).vocab_size == 100


def test_bad_head_split():
    with pytest.raises(ValueError):
        GPTConfig(n_layer=1, n_head=3, n_embd=64, block_size=8)
