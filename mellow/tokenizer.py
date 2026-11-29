"""Character-level tokenizer: a fixed, reversible map between text and integer ids.

Every distinct character in the corpus gets one id. Ids are *names*, not
quantities — the model only ever uses them to index an embedding table.
See docs/01-tokenization.md.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import torch


class CharTokenizer:
    """Maps each character of a fixed vocabulary to an id in ``[0, V)``.

    ``chars[i]`` is the character with id ``i``. Use :meth:`from_text` to build the
    vocabulary from a corpus; it is sorted so ids are deterministic across runs.
    """

    def __init__(self, chars: Sequence[str]) -> None:
        chars = tuple(chars)
        if not chars:
            raise ValueError("vocabulary must not be empty")
        if any(len(c) != 1 for c in chars):
            raise ValueError("every vocabulary entry must be a single character")
        if len(set(chars)) != len(chars):
            raise ValueError("vocabulary contains duplicate characters")
        self._chars = chars
        self._stoi = {ch: i for i, ch in enumerate(chars)}

    @classmethod
    def from_text(cls, text: str) -> CharTokenizer:
        """Build the vocabulary as the sorted set of characters in ``text``.

        Build it from the *full* corpus (train + val), so no val character is unknown.
        """
        return cls(sorted(set(text)))

    @property
    def chars(self) -> tuple[str, ...]:
        """The vocabulary; position ``i`` holds the character with id ``i``."""
        return self._chars

    @property
    def vocab_size(self) -> int:
        """``V``, the number of distinct tokens."""
        return len(self._chars)

    def encode(self, s: str) -> list[int]:
        """Text → ids.

        Args:
            s: string of length ``T``; every character must be in the vocabulary.
        Returns:
            (T,) list of ids in ``[0, V)``.
        Raises:
            ValueError: on a character outside the vocabulary (never silently dropped).
        """
        try:
            return [self._stoi[ch] for ch in s]
        except KeyError as err:
            ch = err.args[0]
            raise ValueError(
                f"character {ch!r} at position {s.index(ch)} is not in the vocabulary"
            ) from None

    def decode(self, ids: Sequence[int] | torch.Tensor) -> str:
        """Ids → text.

        Args:
            ids: (T,) sequence or 1-D tensor of ids in ``[0, V)``.
        Returns:
            String of length ``T``.
        Raises:
            ValueError: on a batched (non 1-D) tensor or an id outside ``[0, V)``.
        """
        if isinstance(ids, torch.Tensor):
            if ids.dim() != 1:
                raise ValueError(
                    f"decode expects a 1-D tensor of shape (T,), got {tuple(ids.shape)}"
                )
            ids = ids.tolist()
        V = self.vocab_size
        bad = [i for i in ids if not 0 <= i < V]
        if bad:
            raise ValueError(f"ids out of range [0, {V}): {bad[:5]}")
        return "".join(self._chars[i] for i in ids)

    def save(self, path: str | Path) -> None:
        """Write the vocabulary as JSON (``{"chars": [...]}``), preserving id order."""
        Path(path).write_text(json.dumps({"chars": list(self._chars)}, ensure_ascii=False))

    @classmethod
    def load(cls, path: str | Path) -> CharTokenizer:
        """Read a vocabulary written by :meth:`save`."""
        return cls(json.loads(Path(path).read_text())["chars"])

    def __repr__(self) -> str:
        return f"CharTokenizer(vocab_size={self.vocab_size})"
