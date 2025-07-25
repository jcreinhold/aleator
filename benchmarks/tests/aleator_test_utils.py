"""Test utilities for aleator API compatibility.

This module provides helper functions to simulate the batch operations that were
available in the old aleator_py API using the new single-value aleator API.

The new aleator API only provides single sample/log_prob operations, so we implement
batch operations by looping with proper seeding for reproducibility.
"""

from typing import Any

import numpy as np
from numpy.typing import NDArray

import aleator


def sample_n(dist: Any, n: int, seed: int | None = None) -> NDArray[np.float64]:
    """Sample n values from a distribution with reproducible seeding.

    Args:
        dist: Aleator distribution object
        n: Number of samples to generate
        seed: Optional seed for reproducibility. If provided, uses seed+i for each sample

    Returns:
        NumPy array of n samples

    Example:
        >>> dist = aleator.Normal(0, 1)
        >>> samples = sample_n(dist, 5, seed=42)
        >>> len(samples)
        5

    """
    if seed is not None:
        samples = [extract_sample_value(dist.sample(seed=seed + i)) for i in range(n)]
    else:
        samples = [extract_sample_value(dist.sample()) for _ in range(n)]

    return np.array(samples, dtype=np.float64)


def log_prob_batch(dist: Any, values: list[float] | NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute log probabilities for multiple values.

    Args:
        dist: Aleator distribution object
        values: Array-like of values to compute log probabilities for

    Returns:
        NumPy array of log probabilities

    Example:
        >>> dist = aleator.Normal(0, 1)
        >>> values = [0.0, 1.0, -1.0]
        >>> log_probs = log_prob_batch(dist, values)
        >>> len(log_probs)
        3

    """
    values_list = values.tolist() if isinstance(values, np.ndarray) else list(values)

    log_probs = [extract_sample_value(dist.log_prob(v)) for v in values_list]
    return np.array(log_probs, dtype=np.float64)


def forward_sample(dist: Any, n: int, seed: int | None = None) -> NDArray[np.float64]:
    """Sample n values from a distribution (equivalent to old aleator_py.forward_sample).

    This is a convenience function that wraps sample_n to provide the same interface
    as the old aleator_py.forward_sample function.

    Args:
        dist: Aleator distribution object
        n: Number of samples to generate
        seed: Optional seed for reproducibility

    Returns:
        NumPy array of n samples

    Example:
        >>> dist = aleator.Normal(0, 1)
        >>> samples = forward_sample(dist, 1000, seed=42)
        >>> len(samples)
        1000

    """
    return sample_n(dist, n, seed=seed)


def check_distribution_support(dist: Any, samples: NDArray[np.float64]) -> bool:
    """Check if all samples are within the support of the distribution.

    Args:
        dist: Aleator distribution object
        samples: Array of samples to check

    Returns:
        True if all samples are in support, False otherwise

    """
    dist_type = type(dist).__name__

    if dist_type == "Normal":
        # Normal distribution has support on all real numbers
        return np.all(np.isfinite(samples))
    elif dist_type == "Beta":
        # Beta distribution has support on [0, 1]
        return np.all((samples >= 0) & (samples <= 1))
    elif dist_type == "Uniform":
        # Uniform distribution has support on [low, high]
        return np.all((samples >= dist.low) & (samples <= dist.high))
    elif dist_type == "Gamma":
        # Gamma distribution has support on (0, ∞)
        return np.all(samples > 0)
    elif dist_type == "Bernoulli":
        # Bernoulli distribution has support on {0, 1}
        return np.all(np.isin(samples, [0.0, 1.0]))
    else:
        # For unknown distributions, just check finiteness
        return np.all(np.isfinite(samples))


def get_distribution_bounds(dist: Any) -> tuple[float, float]:
    """Get theoretical bounds for a distribution for testing purposes.

    Args:
        dist: Aleator distribution object

    Returns:
        Tuple of (lower_bound, upper_bound). Uses -/+ inf for unbounded.

    """
    dist_type = type(dist).__name__

    if dist_type == "Normal":  # noqa: SIM116
        # Normal: unbounded
        return (-np.inf, np.inf)
    elif dist_type == "Beta":
        # Beta: [0, 1]
        return (0.0, 1.0)
    elif dist_type == "Uniform":
        # Uniform: [low, high]
        return (dist.low, dist.high)
    elif dist_type == "Gamma":
        # Gamma: (0, ∞)
        return (0.0, np.inf)
    elif dist_type == "Bernoulli":
        # Bernoulli: {0, 1}
        return (0.0, 1.0)
    else:
        # Unknown distribution
        return (-np.inf, np.inf)


def create_test_values(dist: Any, n_values: int = 10) -> NDArray[np.float64]:
    """Create test values appropriate for a distribution's support.

    Args:
        dist: Aleator distribution object
        n_values: Number of test values to create

    Returns:
        Array of test values within the distribution's support

    """
    dist_type = type(dist).__name__

    if dist_type == "Normal":
        # Test values around the mean
        mean = dist.mean
        std = dist.std
        return np.linspace(mean - 3 * std, mean + 3 * std, n_values)
    elif dist_type == "Beta":
        # Test values in [0, 1]
        return np.linspace(0.01, 0.99, n_values)  # Avoid exact 0 and 1
    elif dist_type == "Uniform":
        # Test values in [low, high]
        return np.linspace(dist.low + 1e-6, dist.high - 1e-6, n_values)
    elif dist_type == "Gamma":
        # Test values in (0, ∞)
        return np.logspace(-2, 2, n_values)  # From 0.01 to 100
    elif dist_type == "Bernoulli":
        # Only two valid values
        return np.array([0.0, 1.0])
    else:
        # Default range
        return np.linspace(-5, 5, n_values)


# Backend testing utilities
def get_available_backends() -> list[Any]:
    """Get list of available backends for testing.

    Returns:
        List of backend instances

    """
    backends = []
    # Native backend should always be available
    backends.append(aleator.NativeBackend())
    # Burn backend should always be available
    backends.append(aleator.BurnBackend())
    return backends


def create_distribution_with_backend(dist_class: type, backend: Any, *args: Any, **kwargs: Any) -> Any:
    """Create a distribution with a specific backend.

    Args:
        dist_class: Distribution class (e.g., aleator.Normal)
        backend: Backend instance
        *args: Distribution parameters
        **kwargs: Additional keyword arguments

    Returns:
        Distribution instance with specified backend

    """
    return dist_class(*args, backend=backend, **kwargs)


def extract_sample_value(sample: float | aleator.AutodiffScalar) -> float:
    """Extract float value from a sample (handles both native and burn backends).

    Args:
        sample: Sample from distribution (could be float or AutodiffScalar)

    Returns:
        Float value of the sample

    """
    # For burn backend, sample might be AutodiffScalar
    if isinstance(sample, aleator.AutodiffScalar):
        return float(sample.value())
    else:
        return float(sample)
