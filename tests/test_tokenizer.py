import pytest
import torch

from mellow.tokenizer import CharTokenizer

CORPUS = "To be, or not to be:\nthat is the question.\n"


@pytest.fixture
def tok() -> CharTokenizer:
    return CharTokenizer.from_text(CORPUS)


# --- vocabulary -----------------------------------------------------------------


def test_vocab_is_sorted_unique_chars(tok):
    assert list(tok.chars) == sorted(set(CORPUS))
    assert tok.vocab_size == len(set(CORPUS))


def test_ids_are_stable_across_rebuilds():
    # set() iteration order can vary between processes; sorting must make ids deterministic
    a = CharTokenizer.from_text(CORPUS)
    b = CharTokenizer.from_text(CORPUS[::-1])  # same characters, different order of appearance
    assert a.chars == b.chars
    assert a.encode("to be") == b.encode("to be")


def test_worked_example_from_docs():
    tok = CharTokenizer.from_text("To be, or not to be")
    assert tok.chars == (" ", ",", "T", "b", "e", "n", "o", "r", "t")
    assert tok.encode("to be") == [8, 6, 0, 3, 4]


def test_constructor_rejects_duplicates_and_multichar():
    with pytest.raises(ValueError):
        CharTokenizer(["a", "a"])
    with pytest.raises(ValueError):
        CharTokenizer(["ab"])
    with pytest.raises(ValueError):
        CharTokenizer([])


# --- encode / decode --------------------------------------------------------------


def test_round_trip_full_corpus(tok):
    assert tok.decode(tok.encode(CORPUS)) == CORPUS


def test_round_trip_whitespace_and_newlines(tok):
    s = "\n \n  the\n"
    assert tok.decode(tok.encode(s)) == s


def test_encode_shape_and_range(tok):
    ids = tok.encode(CORPUS)
    assert len(ids) == len(CORPUS)  # (T,)
    assert all(isinstance(i, int) for i in ids)
    assert all(0 <= i < tok.vocab_size for i in ids)


def test_encode_empty_and_single_char(tok):
    assert tok.encode("") == []
    assert tok.decode([]) == ""
    assert tok.decode(tok.encode("T")) == "T"


def test_unknown_char_raises_clear_error(tok):
    with pytest.raises(ValueError, match=r"'€'.*position 3"):
        tok.encode("the€")


def test_decode_out_of_range_id_raises(tok):
    with pytest.raises(ValueError):
        tok.decode([tok.vocab_size])
    with pytest.raises(ValueError):
        tok.decode([-1])


def test_decode_accepts_1d_tensor(tok):
    ids = torch.tensor(tok.encode("to be"), dtype=torch.long)  # (T,)
    assert tok.decode(ids) == "to be"


def test_decode_rejects_batched_tensor(tok):
    ids = torch.tensor([tok.encode("to"), tok.encode("be")])  # (B, T)
    with pytest.raises(ValueError, match="1-D"):
        tok.decode(ids)


# --- persistence ------------------------------------------------------------------


def test_save_load_round_trip(tok, tmp_path):
    path = tmp_path / "vocab.json"
    tok.save(path)
    loaded = CharTokenizer.load(path)
    assert loaded.chars == tok.chars
    assert loaded.encode(CORPUS) == tok.encode(CORPUS)
