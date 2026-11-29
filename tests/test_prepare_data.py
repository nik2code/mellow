import json

import numpy as np
import pytest

from mellow.data import train_val_split
from mellow.tokenizer import CharTokenizer
from scripts.prepare_data import prepare

TEXT = "First Citizen:\nBefore we proceed any further, hear me speak.\n\nAll:\nSpeak, speak.\n"


# --- train_val_split (pure) -------------------------------------------------------


def test_split_sizes_are_90_10():
    ids = np.arange(1000)
    train, val = train_val_split(ids, val_fraction=0.1)
    assert train.shape == (900,)
    assert val.shape == (100,)


def test_split_is_contiguous_and_complete():
    ids = np.arange(37)
    train, val = train_val_split(ids, val_fraction=0.1)
    np.testing.assert_array_equal(np.concatenate([train, val]), ids)  # no shuffle, no loss
    assert train[-1] + 1 == val[0]  # val starts exactly where train ends


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1, 1.5])
def test_split_rejects_bad_fraction(bad):
    with pytest.raises(ValueError):
        train_val_split(np.arange(10), val_fraction=bad)


def test_split_rejects_empty_side():
    with pytest.raises(ValueError):
        train_val_split(np.arange(1), val_fraction=0.1)  # train would be empty (int(0.9) == 0)


# --- prepare (writes files) -------------------------------------------------------


@pytest.fixture
def prepared(tmp_path):
    meta = prepare(TEXT, tmp_path, val_fraction=0.1)
    return tmp_path, meta


def test_prepare_writes_expected_files(prepared):
    out, _ = prepared
    for name in ("train.bin", "val.bin", "meta.json"):
        assert (out / name).exists()


def test_bins_are_uint16_and_decode_to_original(prepared):
    out, meta = prepared
    train = np.fromfile(out / "train.bin", dtype=np.uint16)
    val = np.fromfile(out / "val.bin", dtype=np.uint16)
    assert len(train) == meta["n_train"] and len(val) == meta["n_val"]
    assert len(train) + len(val) == len(TEXT)
    tok = CharTokenizer.load(out / "meta.json")
    assert tok.decode(np.concatenate([train, val]).tolist()) == TEXT


def test_meta_contents(prepared):
    out, meta = prepared
    on_disk = json.loads((out / "meta.json").read_text())
    assert on_disk == meta
    assert meta["vocab_size"] == len(set(TEXT))
    assert meta["chars"] == sorted(set(TEXT))
    assert meta["dtype"] == "uint16"
    assert len(meta["sha256"]) == 64


def test_vocab_covers_val_split(prepared):
    # vocab is built from the full corpus, so a char that only appears in val is still known
    _, meta = prepared
    val_text = TEXT[meta["n_train"] :]
    assert set(val_text) <= set(meta["chars"])


def test_prepare_is_deterministic(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    prepare(TEXT, a)
    prepare(TEXT, b)
    for name in ("train.bin", "val.bin", "meta.json"):
        assert (a / name).read_bytes() == (b / name).read_bytes()
