"""Device selection and seeding helpers."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def get_device(prefer: str | None = None) -> torch.device:
    """Return the best available device: ``mps`` on Apple Silicon, else ``cpu``.

    ``prefer`` (or the ``MELLOW_DEVICE`` env var) forces a specific device,
    e.g. ``"cpu"`` to cross-check MPS results.
    """
    choice = prefer or os.environ.get("MELLOW_DEVICE")
    if choice:
        return torch.device(choice)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and MPS) for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds the MPS generator
