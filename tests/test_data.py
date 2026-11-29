from pathlib import Path

import numpy as np
import pytest
import torch

from mellow.data import get_batch
from mellow.tokenizer import CharTokenizer

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data/processed"


def gen(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


# With data = arange(N), every token's value equals its position, so x and y reveal
# exactly which offsets were sampled.
ARANGE = np.arange(100, dtype=np.uint16)


def test_shapes_dtype_device(device):
    x, y = get_batch(ARANGE, batch_size=4, block_size=8, device=device, generator=gen())
    assert x.shape == y.shape == (4, 8)  # (B, T)
    assert x.dtype == y.dtype == torch.int64  # embedding lookup needs long
    assert x.device.type == y.device.type == device.type


def test_y_is_x_shifted_by_one():
    x, y = get_batch(ARANGE, batch_size=16, block_size=10, generator=gen())
    assert torch.equal(y[:, :-1], x[:, 1:])
    assert torch.equal(y, x + 1)  # with arange data: each target is the very next token


def test_windows_are_contiguous_slices():
    x, _ = get_batch(ARANGE, batch_size=16, block_size=10, generator=gen())
    starts = x[:, :1]
    assert torch.equal(x, starts + torch.arange(10))


def test_never_reads_past_end_and_reaches_last_offset():
    N, T = 12, 4
    data = np.arange(N, dtype=np.uint16)
    x, y = get_batch(data, batch_size=2000, block_size=T, generator=gen())
    assert int(y.max()) == N - 1  # last valid window was sampled ...
    assert int(x.min()) == 0  # ... and so was the first
    assert int(y.max()) < N  # never out of bounds
    assert set(x[:, 0].tolist()) == set(range(N - T))  # every offset 0..N-T-1 reachable


def test_ids_stay_below_vocab_size():
    V = 65
    data = np.random.default_rng(0).integers(0, V, size=500).astype(np.uint16)
    x, y = get_batch(data, batch_size=8, block_size=16, generator=gen())
    assert int(x.max()) < V and int(y.max()) < V
    assert int(x.min()) >= 0


def test_edge_block_size_n_minus_1_and_batch_1():
    data = np.arange(9, dtype=np.uint16)
    x, y = get_batch(data, batch_size=1, block_size=8, generator=gen())
    assert x.tolist() == [list(range(8))]  # only one valid window
    assert y.tolist() == [list(range(1, 9))]


def test_block_size_too_large_raises():
    with pytest.raises(ValueError, match="block_size"):
        get_batch(np.arange(8, dtype=np.uint16), batch_size=1, block_size=8)


def test_reproducible_with_generator():
    a = get_batch(ARANGE, 4, 8, generator=gen(123))
    b = get_batch(ARANGE, 4, 8, generator=gen(123))
    c = get_batch(ARANGE, 4, 8, generator=gen(456))
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert not torch.equal(a[0], c[0])


def test_reproducible_with_global_seed(seed):
    torch.manual_seed(seed)
    a, _ = get_batch(ARANGE, 4, 8)
    torch.manual_seed(seed)
    b, _ = get_batch(ARANGE, 4, 8)
    assert torch.equal(a, b)


def test_accepts_uint16_memmap(tmp_path):
    path = tmp_path / "split.bin"
    np.arange(50, dtype=np.uint16).tofile(path)
    data = np.memmap(path, dtype=np.uint16, mode="r")
    x, y = get_batch(data, batch_size=3, block_size=5, generator=gen())
    assert torch.equal(y, x + 1)


@pytest.mark.skipif(not (PROCESSED / "train.bin").exists(), reason="run scripts.prepare_data")
def test_real_batch_decodes_to_shakespeare():
    tok = CharTokenizer.load(PROCESSED / "meta.json")
    data = np.memmap(PROCESSED / "train.bin", dtype=np.uint16, mode="r")
    x, y = get_batch(data, batch_size=2, block_size=64, generator=gen())
    text_x, text_y = tok.decode(x[0]), tok.decode(y[0])
    assert text_x[1:] == text_y[:-1]  # same text, shifted one character
    assert any(c.isalpha() for c in text_x)
