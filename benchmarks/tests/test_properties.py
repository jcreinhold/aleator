"""Property-based tests for aleator-py using hypothesis."""

import math

import aleator_py
import numpy as np
import pytest
from hypothesis import given, strategies as st
from hypothesis.extra.numpy import arrays
from numpy.testing import assert_array_less


class TestNormalProperties:
    """Property-based tests for Normal distribution."""

    @given(
        mean=st.floats(min_value=-1000, max_value=1000, allow_nan=False),
        std=st.floats(min_value=0.001, max_value=100, allow_nan=False),
    )
    def test_normal_creation_properties(self, mean: float, std: float) -> None:
        """Test that Normal can be created with any valid parameters."""
        dist = aleator_py.Normal(mean, std)
        assert dist is not None

    @given(
        mean=st.floats(min_value=-100, max_value=100, allow_nan=False),
        std=st.floats(min_value=0.1, max_value=10, allow_nan=False),
        n=st.integers(min_value=1, max_value=1000),
    )
    def test_normal_samples_finite(self, mean: float, std: float, n: int) -> None:
        """Test that all Normal samples are finite."""
        dist = aleator_py.Normal(mean, std)
        samples = dist.sample_n(n)
        
        assert samples.shape == (n,)
        assert np.all(np.isfinite(samples))

    @given(
        mean=st.floats(min_value=-10, max_value=10, allow_nan=False),
        std=st.floats(min_value=0.1, max_value=5, allow_nan=False),
        value=st.floats(min_value=-20, max_value=20, allow_nan=False),
    )
    def test_normal_log_prob_properties(self, mean: float, std: float, value: float) -> None:
        """Test properties of Normal log probability."""
        dist = aleator_py.Normal(mean, std)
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
            
        dist = aleator_py.Normal(mean, std)
        
        # Batch computation
        batch_log_probs = dist.log_prob_batch(values)
        
        # Individual computation
        individual_log_probs = np.array([dist.log_prob(v) for v in values])
        
        np.testing.assert_allclose(batch_log_probs, individual_log_probs, rtol=1e-10)


class TestBetaProperties:
    """Property-based tests for Beta distribution."""

    @given(
        alpha=st.floats(min_value=0.001, max_value=100, allow_nan=False),
        beta=st.floats(min_value=0.001, max_value=100, allow_nan=False),
    )
    def test_beta_creation_properties(self, alpha: float, beta: float) -> None:
        """Test that Beta can be created with any valid parameters."""
        dist = aleator_py.Beta(alpha, beta)
        assert dist is not None

    @given(
        alpha=st.floats(min_value=0.1, max_value=10, allow_nan=False),
        beta=st.floats(min_value=0.1, max_value=10, allow_nan=False),
        n=st.integers(min_value=1, max_value=1000),
    )
    def test_beta_samples_in_support(self, alpha: float, beta: float, n: int) -> None:
        """Test that all Beta samples are in [0, 1]."""
        dist = aleator_py.Beta(alpha, beta)
        samples = dist.sample_n(n)
        
        assert samples.shape == (n,)
        assert np.all((0 <= samples) & (samples <= 1))
        assert np.all(np.isfinite(samples))

    @given(
        alpha=st.floats(min_value=0.5, max_value=10, allow_nan=False),
        beta=st.floats(min_value=0.5, max_value=10, allow_nan=False),
        value=st.floats(min_value=0.01, max_value=0.99, allow_nan=False),
    )
    def test_beta_log_prob_properties(self, alpha: float, beta: float, value: float) -> None:
        """Test properties of Beta log probability."""
        dist = aleator_py.Beta(alpha, beta)
        log_prob = dist.log_prob(value)
        
        # Log prob should be finite for valid values
        assert math.isfinite(log_prob)
        
        # For symmetric Beta(a,a), log_prob should be symmetric around 0.5
        if abs(alpha - beta) < 1e-10:
            log_prob_symmetric = dist.log_prob(1 - value)
            np.testing.assert_allclose(log_prob, log_prob_symmetric, rtol=1e-5)


class TestForwardSampleProperties:
    """Property-based tests for forward_sample function."""

    @given(
        mean=st.floats(min_value=-10, max_value=10, allow_nan=False),
        std=st.floats(min_value=0.1, max_value=5, allow_nan=False),
        n=st.integers(min_value=1, max_value=1000),
        seed=st.integers(min_value=0, max_value=2**32 - 1),
    )
    def test_forward_sample_normal_deterministic(
        self, mean: float, std: float, n: int, seed: int
    ) -> None:
        """Test that forward_sample is deterministic with seed."""
        dist = aleator_py.Normal(mean, std)
        
        samples1 = aleator_py.forward_sample(dist, n, seed=seed)
        samples2 = aleator_py.forward_sample(dist, n, seed=seed)
        
        np.testing.assert_array_equal(samples1, samples2)

    @given(
        dist_type=st.sampled_from(["normal", "beta"]),
        n=st.integers(min_value=0, max_value=1000),
    )
    def test_forward_sample_shape(self, dist_type: str, n: int) -> None:
        """Test that forward_sample returns correct shape."""
        if dist_type == "normal":
            dist = aleator_py.Normal(0, 1)
        else:
            dist = aleator_py.Beta(2, 2)
        
        samples = aleator_py.forward_sample(dist, n)
        assert isinstance(samples, np.ndarray)
        assert samples.shape == (n,)


class TestDistributionInvariants:
    """Test mathematical invariants of distributions."""

    @given(
        mean=st.floats(min_value=-10, max_value=10, allow_nan=False),
        std=st.floats(min_value=0.1, max_value=5, allow_nan=False),
    )
    def test_normal_pdf_integrates_to_one(self, mean: float, std: float) -> None:
        """Test that Normal PDF integrates to approximately 1."""
        dist = aleator_py.Normal(mean, std)
        
        # Sample many points
        x = np.linspace(mean - 10 * std, mean + 10 * std, 10000)
        dx = x[1] - x[0]
        
        # Compute PDF from log_prob
        log_probs = dist.log_prob_batch(x)
        pdf = np.exp(log_probs)
        
        # Integrate using trapezoidal rule
        integral = np.trapezoid(pdf, x)
        
        # Should be close to 1
        assert 0.99 < integral < 1.01

    @given(
        alpha=st.floats(min_value=0.5, max_value=10, allow_nan=False),
        beta=st.floats(min_value=0.5, max_value=10, allow_nan=False),
    )
    def test_beta_mean_variance(self, alpha: float, beta: float) -> None:
        """Test that Beta samples have correct mean and variance."""
        dist = aleator_py.Beta(alpha, beta)
        samples = dist.sample_n(50000, seed=42)
        
        # Theoretical moments
        expected_mean = alpha / (alpha + beta)
        expected_var = (alpha * beta) / ((alpha + beta) ** 2 * (alpha + beta + 1))
        
        # Sample moments
        sample_mean = np.mean(samples)
        sample_var = np.var(samples)
        
        # Check within reasonable tolerance
        assert abs(sample_mean - expected_mean) < 0.01
        assert abs(sample_var - expected_var) < 0.01