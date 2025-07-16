"""Pytest configuration and shared fixtures."""

import numpy as np
import pytest
from numpy.testing import assert_allclose


@pytest.fixture
def rng() -> np.random.Generator:
    """Create a seeded random number generator for reproducible tests."""
    return np.random.default_rng(42)


@pytest.fixture
def seed() -> int:
    """Fixed seed for reproducible tests."""
    return 42


@pytest.fixture
def n_samples() -> int:
    """Default number of samples for distribution tests."""
    return 10000


@pytest.fixture
def tolerance() -> dict[str, float]:
    """Tolerances for numerical comparisons."""
    return {
        "mean": 0.05,  # 5% tolerance for mean
        "std": 0.05,   # 5% tolerance for std
        "ks": 0.05,    # KS test p-value threshold
        "log_prob": 1e-6,  # Absolute tolerance for log prob
    }


def pytest_configure(config: pytest.Config) -> None:
    """Configure pytest with custom markers."""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
    config.addinivalue_line(
        "markers", "integration: marks tests as integration tests"
    )
    config.addinivalue_line(
        "markers", "statistical: marks tests that perform statistical validation"
    )