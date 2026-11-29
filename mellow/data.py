"""Dataset helpers: train/val split (and, in Phase 1 step 4, batch sampling).

Pure functions only — file I/O lives in ``scripts/prepare_data.py``.
"""

from __future__ import annotations

import numpy as np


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
