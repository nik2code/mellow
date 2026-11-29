"""Shared pytest fixtures and markers (see CONTRIBUTING.md §3)."""

from __future__ import annotations

import pytest
import torch

from mellow.config import GPTConfig, get_model_config
from mellow.utils import set_seed

MPS_AVAILABLE = torch.backends.mps.is_available()
DEVICES = ["cpu"] + (["mps"] if MPS_AVAILABLE else [])


def pytest_collection_modifyitems(config, items):
    if MPS_AVAILABLE:
        return
    skip = pytest.mark.skip(reason="MPS not available")
    for item in items:
        if "mps" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def seed() -> int:
    """Seed all RNGs; returns the seed used."""
    set_seed(1337)
    return 1337


@pytest.fixture(params=DEVICES)
def device(request) -> torch.device:
    """Run the test once per available device (cpu, and mps when present)."""
    return torch.device(request.param)


@pytest.fixture
def debug_config() -> GPTConfig:
    """Tiny model config for unit tests."""
    return get_model_config("debug")
