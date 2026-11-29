"""Dataset helpers: train/val split and random batch sampling.

No file I/O here: the caller opens the split (e.g. ``np.memmap(path, dtype=np.uint16,
mode="r")``) and passes the array in. Writing the splits lives in
``scripts/prepare_data.py``.
"""

from __future__ import annotations

import numpy as np
import torch


def train_val_split(ids: np.ndarray, val_fraction: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Split a token stream into contiguous train and val parts.

    The split is *contiguous* (no shuffling): val is the last ``val_fraction`` of the
    corpus, so no training sample can overlap a validation sample.

    Args:
        ids: (N,) token ids.
        val_fraction: share of tokens held out for validation, in (0, 1).
    Returns:
        train: (N_train,) with ``N_train = floor((1 - val_fraction) * N)``
        val:   (N - N_train,)
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
    n_train = int(len(ids) * (1.0 - val_fraction))
    if n_train == 0 or n_train == len(ids):
        raise ValueError(
            f"corpus of {len(ids)} tokens is too small for val_fraction={val_fraction}"
        )
    return ids[:n_train], ids[n_train:]


def get_batch(
    data: np.ndarray,
    batch_size: int,
    block_size: int,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample ``B`` random windows of ``T`` tokens, and their next-token targets.

    For each random offset ``i`` in ``[0, N - T - 1]``::

        x = data[i     : i + T]
        y = data[i + 1 : i + T + 1]     # y[t] is the token that follows x[t]

    so one window gives ``T`` next-token prediction examples at once. Pass the array of a
    *single* split, so no window can cross the train/val boundary.

    Args:
        data: (N,) token ids of one split; any integer dtype, including a uint16 memmap.
        batch_size: ``B``.
        block_size: ``T``, the context length; must be ``< N``.
        device: where to put the result.
        generator: optional CPU ``torch.Generator`` for reproducible offsets;
            defaults to the global RNG.
    Returns:
        x: (B, T) int64 inputs on ``device``.
        y: (B, T) int64 targets on ``device``.
    """
    n = len(data)
    if block_size >= n:
        raise ValueError(f"block_size ({block_size}) must be smaller than the data length ({n})")
    # high is exclusive: offsets 0 .. n - block_size - 1, so i + block_size + 1 <= n
    offsets = torch.randint(n - block_size, (batch_size,), generator=generator).tolist()
    x = np.stack([data[i : i + block_size] for i in offsets]).astype(np.int64)
    y = np.stack([data[i + 1 : i + 1 + block_size] for i in offsets]).astype(np.int64)
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
