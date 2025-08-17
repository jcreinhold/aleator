"""Shared test fixtures and utilities for aleator-py test suite.

This module provides:
- Common test fixtures for models and data
- Statistical validation utilities
- Performance profiling tools
- Test configuration and markers
"""

import time
import tracemalloc

import numpy as np
import pytest
from scipy import stats

import aleator
from aleator import Bernoulli, Beta, Gamma, Normal

# ============================================================================
# Test Markers Configuration
# ============================================================================


def pytest_configure(config):
    """Register custom test markers."""
    config.addinivalue_line("markers", "unit: Fast unit tests (<100ms)")
    config.addinivalue_line("markers", "integration: Component integration tests (<1s)")
    config.addinivalue_line("markers", "statistical: Statistical validation tests (slow)")
    config.addinivalue_line("markers", "system: End-to-end system tests")
    config.addinivalue_line("markers", "benchmark: Performance benchmarks")
    config.addinivalue_line("markers", "slow: Tests taking >1 second")
    config.addinivalue_line("markers", "broken: Known broken tests (NUTS bug)")


# ============================================================================
# Random Seed Management
# ============================================================================


@pytest.fixture(scope="session")
def random_seed():
    """Consistent random seed for reproducible tests."""
    return 42


@pytest.fixture(autouse=True)
def set_random_seed(random_seed):
    """Automatically set random seed for each test."""
    # Using legacy API for compatibility with existing tests
    np.random.seed(random_seed)  # noqa: NPY002


# ============================================================================
# Standard Test Datasets (Session-scoped for caching)
# ============================================================================


@pytest.fixture(scope="session")
def standard_test_datasets():
    """Define cached test datasets to avoid regeneration."""
    # Use modern NumPy random generator
    rng = np.random.Generator(np.random.PCG64(42))
    return {
        "beta_bernoulli": [1, 1, 0, 1, 0, 1, 1, 0, 1, 1],
        "normal_samples": rng.normal(0, 1, 100).tolist(),
        "gamma_data": rng.gamma(2, 2, 50).tolist(),
        "hierarchical_groups": {
            "group_sizes": [10, 15, 12],
            "group_means": [0.5, 0.7, 0.3],
            "group_data": [
                rng.binomial(1, 0.5, 10).tolist(),
                rng.binomial(1, 0.7, 15).tolist(),
                rng.binomial(1, 0.3, 12).tolist(),
            ],
        },
    }


# ============================================================================
# Model Fixtures
# ============================================================================


@pytest.fixture
def beta_bernoulli_data(standard_test_datasets):
    """Provide standard Beta-Bernoulli test data."""
    return standard_test_datasets["beta_bernoulli"]


@pytest.fixture
def beta_bernoulli_model(beta_bernoulli_data):
    """Provide standard Beta-Bernoulli model for testing."""

    def model(ctx):
        theta = ctx.sample("theta", Beta(2.0, 2.0))
        for i, obs in enumerate(beta_bernoulli_data):
            ctx.observe(f"y_{i}", Bernoulli(theta), obs)
        return theta

    return model


@pytest.fixture
def normal_model():
    """Provide Normal distribution model."""

    def model(ctx):
        x = ctx.sample("x", Normal(0.0, 1.0))
        return x

    return model


@pytest.fixture
def gamma_model(standard_test_datasets):
    """Gamma model with observations."""
    gamma_data = standard_test_datasets["gamma_data"]

    def model(ctx):
        # Prior on rate parameter
        rate = ctx.sample("rate", Gamma(2.0, 2.0))
        # Observe data (using Normal as approximation for now)
        for i, obs in enumerate(gamma_data):
            ctx.observe(f"obs_{i}", Normal(2.0 / rate, 1.0), obs)
        return rate

    return model


@pytest.fixture
def hierarchical_model(standard_test_datasets):
    """Hierarchical model for testing complex scenarios."""
    groups_data = standard_test_datasets["hierarchical_groups"]

    def model(ctx):
        # Hyperpriors
        alpha = ctx.sample("alpha", Gamma(2.0, 2.0))
        beta = ctx.sample("beta", Gamma(2.0, 2.0))

        # Group-level parameters
        thetas = []
        for g, group_data in enumerate(groups_data["group_data"]):
            theta = ctx.sample(f"theta_{g}", Beta(alpha, beta))
            thetas.append(theta)

            # Observations
            for i, obs in enumerate(group_data):
                ctx.observe(f"obs_{g}_{i}", Bernoulli(theta), obs)

        return thetas

    return model


# ============================================================================
# MCMC Configuration Fixtures
# ============================================================================


@pytest.fixture
def quick_mcmc_config():
    """Quick MCMC configuration for fast tests."""
    return aleator.MCMCConfig(chains=1, warmup=10, samples=20, seed=42)


@pytest.fixture
def standard_mcmc_config():
    """Provide standard MCMC configuration for integration tests."""
    return aleator.MCMCConfig(chains=2, warmup=100, samples=200, seed=42)


@pytest.fixture
def statistical_mcmc_config():
    """Rigorous MCMC configuration for statistical validation."""
    return aleator.MCMCConfig(chains=4, warmup=1000, samples=2000, seed=42)


# ============================================================================
# Statistical Validation Utilities
# ============================================================================


@pytest.fixture(scope="session")
def statistical_validator():
    """Session-scoped validator with caching for expensive computations."""
    return StatisticalValidator()


class StatisticalValidator:
    """Unified statistical validation framework."""

    def __init__(self):
        """Initialize statistical validator with empty caches."""
        self._ess_cache = {}
        self._rhat_cache = {}

    def compute_ess(self, samples: np.ndarray, chain_id: str | None = None) -> float:
        """Compute effective sample size with caching.

        Args:
            samples: Array of samples (n_samples, n_params)
            chain_id: Optional identifier for caching

        Returns:
            Effective sample size

        """
        if chain_id and chain_id in self._ess_cache:
            return self._ess_cache[chain_id]

        # Simple ESS calculation using autocorrelation
        n = len(samples)
        if n < 2:
            return n

        # Compute autocorrelation
        mean = np.mean(samples)
        c0 = np.var(samples)

        if c0 == 0:
            ess = n
        else:
            # Sum autocorrelations until they become negligible
            sum_autocorr = 1.0
            for k in range(1, min(n // 4, 1000)):
                ck = np.mean((samples[:-k] - mean) * (samples[k:] - mean)) / c0
                if ck < 0.05:
                    break
                sum_autocorr += 2 * ck

            ess = n / sum_autocorr

        if chain_id:
            self._ess_cache[chain_id] = ess

        return ess

    def compute_rhat(self, chains: list[np.ndarray]) -> float:
        """Compute R-hat (potential scale reduction factor) convergence diagnostic.

        Args:
            chains: List of chains, each an array of samples

        Returns:
            R-hat value (should be < 1.01 for convergence)

        """
        if len(chains) < 2:
            return 1.0

        # Convert to numpy array: (n_chains, n_samples)
        chains = [np.asarray(chain).flatten() for chain in chains]
        n_samples = min(len(chain) for chain in chains)

        # Truncate chains to same length
        chains = np.array([chain[:n_samples] for chain in chains])

        # Between-chain variance
        chain_means = np.mean(chains, axis=1)
        between_var = n_samples * np.var(chain_means, ddof=1)

        # Within-chain variance
        within_var = np.mean([np.var(chain, ddof=1) for chain in chains])

        # Posterior variance estimate
        var_est = ((n_samples - 1) / n_samples) * within_var + (1 / n_samples) * between_var

        # R-hat
        rhat = np.sqrt(var_est / within_var) if within_var > 0 else 1.0

        return rhat

    def verify_posterior(
        self,
        samples: np.ndarray,
        analytical_mean: float,
        analytical_var: float,
        alpha: float = 0.05,
        min_ess: float = 100,
    ) -> tuple[bool, str]:
        """Verify samples match analytical posterior distribution.

        Args:
            samples: MCMC samples
            analytical_mean: True posterior mean
            analytical_var: True posterior variance
            alpha: Significance level for tests
            min_ess: Minimum effective sample size required

        Returns:
            Tuple of (test_passed, diagnostic_message)

        """
        samples = np.asarray(samples).flatten()

        # Compute effective sample size
        ess = self.compute_ess(samples)
        if ess < min_ess:
            return False, f"ESS too low: {ess:.1f} < {min_ess}"

        # Compute sample statistics
        sample_mean = np.mean(samples)
        sample_var = np.var(samples, ddof=1)

        # Monte Carlo standard error for the mean
        mc_se_mean = np.sqrt(sample_var / ess)

        # Critical value for two-tailed test

        z_critical = stats.norm.ppf(1 - alpha / 2)

        # Check if sample mean is within expected range
        mean_error = abs(sample_mean - analytical_mean)
        mean_threshold = z_critical * mc_se_mean

        if mean_error > mean_threshold:
            return False, (
                f"Mean outside tolerance: "
                f"|{sample_mean:.4f} - {analytical_mean:.4f}| = {mean_error:.4f} > {mean_threshold:.4f}"
            )

        # Check variance (using chi-squared test)
        var_ratio = sample_var / analytical_var
        chi2_lower = stats.chi2.ppf(alpha / 2, df=ess - 1) / (ess - 1)
        chi2_upper = stats.chi2.ppf(1 - alpha / 2, df=ess - 1) / (ess - 1)

        if var_ratio < chi2_lower or var_ratio > chi2_upper:
            return False, (
                f"Variance outside tolerance: ratio = {var_ratio:.4f} not in [{chi2_lower:.4f}, {chi2_upper:.4f}]"
            )

        return True, f"Posterior validated (ESS={ess:.1f}, mean_error={mean_error:.4f})"


# ============================================================================
# Performance Profiling Utilities
# ============================================================================


@pytest.fixture
def memory_profiler():
    """Memory profiling utility for performance tests."""

    class MemoryProfiler:
        def __init__(self):
            self.snapshot = None
            self.is_running = False

        def start(self):
            """Start memory profiling."""
            if not self.is_running:
                tracemalloc.start()
                self.snapshot = tracemalloc.take_snapshot()
                self.is_running = True

        def get_peak_memory(self) -> float:
            """Get peak memory usage in MB."""
            if self.snapshot and self.is_running:
                current = tracemalloc.take_snapshot()
                stats = current.compare_to(self.snapshot, "lineno")
                return sum(stat.size_diff for stat in stats) / 1024 / 1024  # MB
            return 0.0

        def stop(self):
            """Stop memory profiling."""
            if self.is_running:
                tracemalloc.stop()
                self.is_running = False

    profiler = MemoryProfiler()
    yield profiler
    # Cleanup
    if profiler.is_running:
        profiler.stop()


@pytest.fixture
def performance_monitor(memory_profiler):
    """Monitor performance for tests."""

    class PerformanceMonitor:
        def __init__(self, memory_profiler):
            self.memory_profiler = memory_profiler
            self.start_time = None
            self.end_time = None

        def start(self):
            """Start performance monitoring."""
            self.start_time = time.perf_counter()
            self.memory_profiler.start()

        def stop(self):
            """Stop performance monitoring and return metrics."""
            self.end_time = time.perf_counter()
            memory_mb = self.memory_profiler.get_peak_memory()
            self.memory_profiler.stop()

            return {
                "duration_seconds": self.end_time - self.start_time,
                "memory_mb": memory_mb,
            }

    return PerformanceMonitor(memory_profiler)


# ============================================================================
# Test Utilities
# ============================================================================


@pytest.fixture
def assert_samples_valid():
    """Provide assertion helper for validating MCMC samples."""

    def _assert(samples, min_unique=10, no_nans=True, finite=True):
        """Validate MCMC samples meet basic quality criteria.

        Args:
            samples: Array of samples
            min_unique: Minimum number of unique values
            no_nans: Check for NaN values
            finite: Check for infinite values

        """
        samples = np.asarray(samples).flatten()

        if no_nans:
            assert not np.any(np.isnan(samples)), "Samples contain NaN values"

        if finite:
            assert np.all(np.isfinite(samples)), "Samples contain infinite values"

        unique_values = len(np.unique(samples))
        assert unique_values >= min_unique, f"Too few unique values: {unique_values} < {min_unique}"

    return _assert
