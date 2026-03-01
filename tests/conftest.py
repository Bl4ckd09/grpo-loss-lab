"""Shared fixtures for GRPO Loss Lab tests."""

import numpy as np
import pytest


@pytest.fixture
def rng():
    """Reproducible random number generator."""
    return np.random.default_rng(42)


@pytest.fixture
def basic_inputs_shared(rng):
    """Standard 2D inputs: (batch=4, group=4)."""
    log_ratios = rng.normal(0, 0.3, (4, 4))
    rewards = rng.normal(0, 1, (4, 4))
    return log_ratios, rewards


@pytest.fixture
def token_inputs_shared(rng):
    """Standard 3D token-level inputs: (batch=2, group=3, seq_len=10)."""
    log_ratios = rng.normal(0, 0.1, (2, 3, 10))
    rewards = rng.normal(0, 1, (2, 3))
    mask = np.ones((2, 3, 10))
    mask[:, :, 7:] = 0  # last 3 tokens are padding
    return log_ratios, rewards, mask
