"""Property-based tests for aleator using hypothesis."""

import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

import aleator

from .aleator_test_utils import (
    check_distribution_support,
    extract_sample_value,
    forward_sample,
    get_available_backends,
    log_prob_batch,
    sample_n,
)


class TestNormalProperties:
    """Property-based tests for Normal distribution."""

    @given(
        mean=st.floats(min_value=-1000, max_value=1000, allow_nan=False),
        std=st.floats(min_value=0.001, max_value=100, allow_nan=False),
    )
    def test_normal_creation_properties(self, mean: float, std: float) -> None:
        """Test that Normal can be created with any valid parameters."""
        dist = aleator.Normal(mean, std)
        assert dist is not None
        assert dist.mean == mean
        assert dist.std == std

    @given(
        mean=st.floats(min_value=-100, max_value=100, allow_nan=False),
        std=st.floats(min_value=0.1, max_value=10, allow_nan=False),
        n=st.integers(min_value=1, max_value=1000),
    )
    def test_normal_samples_finite(self, mean: float, std: float, n: int) -> None:
        """Test that all Normal samples are finite."""
        dist = aleator.Normal(mean, std)
        samples = sample_n(dist, n, seed=42)

        assert samples.shape == (n,)
        assert np.all(np.isfinite(samples))
        assert check_distribution_support(dist, samples)

    @given(
        mean=st.floats(min_value=-10, max_value=10, allow_nan=False),
        std=st.floats(min_value=0.1, max_value=5, allow_nan=False),
        value=st.floats(min_value=-20, max_value=20, allow_nan=False),
    )
    def test_normal_log_prob_properties(self, mean: float, std: float, value: float) -> None:
        """Test properties of Normal log probability."""
        dist = aleator.Normal(mean, std)
        log_prob = dist.log_prob(value)

        # Log prob should be finite
        assert math.isfinite(log_prob)

        # Log prob at mean should be maximum
        log_prob_at_mean = dist.log_prob(mean)
        assert log_prob <= log_prob_at_mean + 1e-10

    @given(
        mean=st.floats(min_value=-10, max_value=10, allow_nan=False),
        std=st.floats(min_value=0.1, max_value=5, allow_nan=False),
        values=arrays(np.float64, shape=st.integers(min_value=1, max_value=100)),
    )
    def test_normal_batch_consistency(self, mean: float, std: float, values: np.ndarray) -> None:
        """Test that batch log_prob matches individual computations."""
        if not np.all(np.isfinite(values)):
            return  # Skip non-finite arrays

        dist = aleator.Normal(mean, std)

        # Batch computation using helper
        batch_log_probs = log_prob_batch(dist, values)

        # Individual computation
        individual_log_probs = np.array([dist.log_prob(float(v)) for v in values])

        np.testing.assert_allclose(batch_log_probs, individual_log_probs, rtol=1e-10)

    @given(
        mean=st.floats(min_value=-5, max_value=5, allow_nan=False),
        std=st.floats(min_value=0.1, max_value=5, allow_nan=False),
    )
    def test_normal_backend_consistency(self, mean: float, std: float) -> None:
        """Test that different backends produce consistent results."""
        backends = get_available_backends()

        if len(backends) < 2:
            return  # Skip if only one backend available

        results = []
        for backend in backends:
            dist = aleator.Normal(mean, std, backend=backend)
            sample = dist.sample(seed=42)
            sample_value = extract_sample_value(sample)
            log_prob = dist.log_prob(mean)
            log_prob_value = extract_sample_value(log_prob)

            results.append((sample_value, log_prob_value))

        # All backends should produce the same results
        for i in range(1, len(results)):
            assert abs(results[0][0] - results[i][0]) < 1e-10
            assert abs(results[0][1] - results[i][1]) < 1e-10


class TestBetaProperties:
    """Property-based tests for Beta distribution."""

    @given(
        alpha=st.floats(min_value=0.001, max_value=100, allow_nan=False),
        beta=st.floats(min_value=0.001, max_value=100, allow_nan=False),
    )
    def test_beta_creation_properties(self, alpha: float, beta: float) -> None:
        """Test that Beta can be created with any valid parameters."""
        dist = aleator.Beta(alpha, beta)
        assert dist is not None
        assert dist.alpha == alpha
        assert dist.beta == beta

    @given(
        alpha=st.floats(min_value=0.1, max_value=10, allow_nan=False),
        beta=st.floats(min_value=0.1, max_value=10, allow_nan=False),
        n=st.integers(min_value=1, max_value=1000),
    )
    def test_beta_samples_in_support(self, alpha: float, beta: float, n: int) -> None:
        """Test that all Beta samples are in [0, 1]."""
        dist = aleator.Beta(alpha, beta)
        samples = sample_n(dist, n, seed=42)

        assert samples.shape == (n,)
        assert np.all((samples >= 0) & (samples <= 1))
        assert np.all(np.isfinite(samples))
        assert check_distribution_support(dist, samples)

    @given(
        alpha=st.floats(min_value=0.1, max_value=10, allow_nan=False),
        beta=st.floats(min_value=0.1, max_value=10, allow_nan=False),
        value=st.floats(min_value=0.01, max_value=0.99),  # Avoid boundaries
    )
    def test_beta_log_prob_properties(self, alpha: float, beta: float, value: float) -> None:
        """Test properties of Beta log probability."""
        dist = aleator.Beta(alpha, beta)
        log_prob = dist.log_prob(value)

        # Log prob should be finite for values in (0, 1)
        assert math.isfinite(log_prob)

        # Log prob should be -inf outside [0, 1]
        assert dist.log_prob(-0.1) == -np.inf
        assert dist.log_prob(1.1) == -np.inf


class TestUniformProperties:
    """Property-based tests for Uniform distribution."""

    @given(
        low=st.floats(min_value=-100, max_value=100, allow_nan=False),
        high=st.floats(min_value=-99, max_value=101, allow_nan=False),
    )
    def test_uniform_creation_properties(self, low: float, high: float) -> None:
        """Test that Uniform can be created with valid parameters."""
        if high <= low:
            # Should raise error for invalid parameters
            with pytest.raises(ValueError):
                aleator.Uniform(low, high)
        else:
            dist = aleator.Uniform(low, high)
            assert dist is not None
            assert dist.low == low
            assert dist.high == high

    @given(
        low=st.floats(min_value=-10, max_value=0, allow_nan=False),
        high=st.floats(min_value=1, max_value=10, allow_nan=False),
        n=st.integers(min_value=1, max_value=1000),
    )
    def test_uniform_samples_in_support(self, low: float, high: float, n: int) -> None:
        """Test that all Uniform samples are in [low, high]."""
        dist = aleator.Uniform(low, high)
        samples = sample_n(dist, n, seed=42)

        assert samples.shape == (n,)
        assert np.all((samples >= low) & (samples <= high))
        assert np.all(np.isfinite(samples))


class TestGammaProperties:
    """Property-based tests for Gamma distribution."""

    @given(
        shape=st.floats(min_value=0.1, max_value=10, allow_nan=False),
        rate=st.floats(min_value=0.1, max_value=10, allow_nan=False),
        n=st.integers(min_value=1, max_value=1000),
    )
    def test_gamma_samples_positive(self, shape: float, rate: float, n: int) -> None:
        """Test that all Gamma samples are positive."""
        dist = aleator.Gamma(shape, rate)
        samples = sample_n(dist, n, seed=42)

        assert samples.shape == (n,)
        assert np.all(samples > 0)
        assert np.all(np.isfinite(samples))
        assert check_distribution_support(dist, samples)


class TestBernoulliProperties:
    """Property-based tests for Bernoulli distribution."""

    @given(
        p=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
        n=st.integers(min_value=1, max_value=1000),
    )
    def test_bernoulli_samples_binary(self, p: float, n: int) -> None:
        """Test that all Bernoulli samples are 0 or 1."""
        dist = aleator.Bernoulli(p)
        samples = sample_n(dist, n, seed=42)

        assert samples.shape == (n,)
        assert np.all(np.isin(samples, [0.0, 1.0]))
        assert np.all(np.isfinite(samples))

    @given(
        p=st.floats(min_value=0.01, max_value=0.99),  # Avoid extremes for statistical test
        n=st.integers(min_value=100, max_value=2000),
    )
    def test_bernoulli_mean_approximation(self, p: float, n: int) -> None:
        """Test that Bernoulli sample mean approximates p for large n."""
        dist = aleator.Bernoulli(p)
        samples = sample_n(dist, n, seed=42)

        sample_mean = np.mean(samples)

        # Allow generous tolerance for hypothesis testing
        # Standard error is sqrt(p(1-p)/n)
        se = np.sqrt(p * (1 - p) / n)
        tolerance = 4 * se  # 4 standard errors

        assert abs(sample_mean - p) <= tolerance


class TestDistributionInvariants:
    """Test mathematical invariants of distributions."""

    @given(
        mean=st.floats(min_value=-5, max_value=5, allow_nan=False),
        std=st.floats(min_value=0.1, max_value=5, allow_nan=False),
    )
    def test_normal_pdf_integrates_to_one(self, mean: float, std: float) -> None:
        """Test that Normal PDF approximately integrates to one."""
        dist = aleator.Normal(mean, std)

        # Sample many points over a wide range
        x_values = np.linspace(mean - 5 * std, mean + 5 * std, 1000)
        log_probs = log_prob_batch(dist, x_values)
        probs = np.exp(log_probs)

        # Approximate integral using trapezoidal rule
        dx = x_values[1] - x_values[0]
        integral = np.trapezoid(probs, dx=dx)

        # Should be close to 1 (allowing for numerical integration error)
        assert 0.95 < integral < 1.05

    @given(
        alpha=st.floats(min_value=1.0, max_value=10, allow_nan=False),
        beta=st.floats(min_value=1.0, max_value=10, allow_nan=False),
    )
    def test_beta_mean_variance(self, alpha: float, beta: float) -> None:
        """Test that Beta sample statistics match theoretical values."""
        dist = aleator.Beta(alpha, beta)

        # Get large sample for good approximation
        samples = sample_n(dist, 10000, seed=42)

        # Theoretical mean and variance
        theoretical_mean = alpha / (alpha + beta)
        theoretical_var = (alpha * beta) / ((alpha + beta) ** 2 * (alpha + beta + 1))

        # Sample statistics
        sample_mean = np.mean(samples)
        sample_var = np.var(samples)

        # Allow reasonable tolerance for large samples
        mean_tolerance = 4 * np.sqrt(theoretical_var / len(samples))  # 4 SEs
        var_tolerance = theoretical_var * 0.1  # 10% tolerance

        assert abs(sample_mean - theoretical_mean) < mean_tolerance
        assert abs(sample_var - theoretical_var) < var_tolerance


class TestForwardSampleProperties:
    """Property-based tests for forward sampling helper."""

    @given(
        mean=st.floats(min_value=-10, max_value=10, allow_nan=False),
        std=st.floats(min_value=0.1, max_value=5, allow_nan=False),
        n=st.integers(min_value=1, max_value=1000),
    )
    def test_forward_sample_normal_deterministic(self, mean: float, std: float, n: int) -> None:
        """Test that forward sampling is deterministic with same seed."""
        dist = aleator.Normal(mean, std)

        samples1 = forward_sample(dist, n, seed=42)
        samples2 = forward_sample(dist, n, seed=42)

        assert samples1.shape == (n,)
        assert samples2.shape == (n,)
        np.testing.assert_array_equal(samples1, samples2)

    @given(
        alpha=st.floats(min_value=0.1, max_value=10, allow_nan=False),
        beta=st.floats(min_value=0.1, max_value=10, allow_nan=False),
        n=st.integers(min_value=1, max_value=1000),
    )
    def test_forward_sample_shape(self, alpha: float, beta: float, n: int) -> None:
        """Test that forward sample produces correct shape."""
        dist = aleator.Beta(alpha, beta)
        samples = forward_sample(dist, n, seed=42)

        assert samples.shape == (n,)
        assert isinstance(samples, np.ndarray)
        assert samples.dtype == np.float64
        assert check_distribution_support(dist, samples)

    @given(
        n1=st.integers(min_value=1, max_value=100),
        n2=st.integers(min_value=1, max_value=100),
    )
    def test_forward_sample_concatenation_property(self, n1: int, n2: int) -> None:
        """Test that concatenating forward samples equals one larger sample."""
        dist = aleator.Normal(0, 1)

        # Two separate samples
        samples1 = forward_sample(dist, n1, seed=42)
        samples2 = forward_sample(dist, n2, seed=42 + n1)
        combined = np.concatenate([samples1, samples2])

        # One large sample
        large_sample = forward_sample(dist, n1 + n2, seed=42)

        # Should be identical
        np.testing.assert_array_equal(combined, large_sample)
