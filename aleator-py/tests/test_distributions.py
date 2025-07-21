"""Tests for Aleator distribution bindings."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import aleator_py as aleator


class TestDistributions:
    """Test all distribution implementations."""

    def setup_method(self):
        """Create backend for tests."""
        self.backend = aleator.NativeBackend()

    def test_normal_creation(self):
        """Test Normal distribution creation."""
        dist = aleator.normal(self.backend, 0.0, 1.0)
        assert dist.mean == 0.0
        assert dist.std == 1.0
        assert repr(dist) == "Normal(mean=0.0, std=1.0)"

        # Test validation
        with pytest.raises(ValueError, match="Standard deviation must be positive"):
            aleator.normal(self.backend, 0.0, -1.0)

    def test_normal_sampling(self):
        """Test Normal distribution sampling."""
        dist = aleator.normal(self.backend, 5.0, 2.0)

        # Single sample
        sample = dist.sample()
        assert isinstance(sample, float)

        # Multiple samples with seed for determinism
        samples = dist.sample_n(1000, seed=42)
        assert isinstance(samples, np.ndarray)
        assert samples.shape == (1000,)
        assert abs(samples.mean() - 5.0) < 0.2
        assert abs(samples.std() - 2.0) < 0.2

    def test_normal_log_prob(self):
        """Test Normal distribution log probability."""
        dist = aleator.normal(self.backend, 0.0, 1.0)

        # At mean, standard normal has log(1/√(2π)) ≈ -0.9189
        log_p = dist.log_prob(0.0)
        assert abs(log_p - (-0.9189385332046727)) < 1e-10

        # Batch log_prob
        values = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
        log_probs = dist.log_prob_batch(values)
        assert log_probs.shape == values.shape
        assert all(np.isfinite(log_probs))

    def test_beta_creation(self):
        """Test Beta distribution creation."""
        dist = aleator.beta(self.backend, 2.0, 3.0)
        assert dist.alpha == 2.0
        assert dist.beta == 3.0
        assert repr(dist) == "Beta(alpha=2.0, beta=3.0)"

        # Test validation
        with pytest.raises(ValueError, match="Alpha and beta must be positive"):
            aleator.beta(self.backend, -1.0, 2.0)

    def test_beta_sampling(self):
        """Test Beta distribution sampling."""
        dist = aleator.beta(self.backend, 2.0, 2.0)

        # Single sample
        sample = dist.sample()
        assert 0.0 <= sample <= 1.0

        # Multiple samples
        samples = dist.sample_n(1000, seed=42)
        assert all(0.0 <= s <= 1.0 for s in samples)
        assert abs(samples.mean() - 0.5) < 0.05  # Mean of Beta(2,2) is 0.5

    def test_beta_log_prob(self):
        """Test Beta distribution log probability."""
        dist = aleator.beta(self.backend, 2.0, 2.0)

        # Test valid values
        log_p = dist.log_prob(0.5)
        assert np.isfinite(log_p)

        # Test invalid values - should return -inf instead of raising
        log_p = dist.log_prob(1.5)
        assert log_p == float("-inf")

        # Batch log_prob
        values = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
        log_probs = dist.log_prob_batch(values)
        assert all(np.isfinite(log_probs))

    def test_uniform_creation(self):
        """Test Uniform distribution creation."""
        dist = aleator.uniform(self.backend, 0.0, 10.0)
        assert dist.low == 0.0
        assert dist.high == 10.0

        # Test validation
        with pytest.raises(ValueError, match="Low must be less than high"):
            aleator.uniform(self.backend, 10.0, 0.0)

    def test_uniform_sampling(self):
        """Test Uniform distribution sampling."""
        dist = aleator.uniform(self.backend, 5.0, 15.0)

        # Single sample
        sample = dist.sample()
        assert 5.0 <= sample <= 15.0

        # Multiple samples
        samples = dist.sample_n(1000, seed=42)
        assert all(5.0 <= s <= 15.0 for s in samples)
        assert abs(samples.mean() - 10.0) < 0.5  # Mean should be around 10

    def test_gamma_creation(self):
        """Test Gamma distribution creation."""
        dist = aleator.gamma(self.backend, 2.0, 1.0)
        assert dist.shape == 2.0
        assert dist.rate == 1.0

        # Test validation
        with pytest.raises(ValueError, match="Shape and rate must be positive"):
            aleator.gamma(self.backend, -1.0, 1.0)

    def test_gamma_sampling(self):
        """Test Gamma distribution sampling."""
        dist = aleator.gamma(self.backend, 2.0, 1.0)

        # Single sample
        sample = dist.sample()
        assert sample > 0

        # Multiple samples
        samples = dist.sample_n(1000, seed=42)
        assert all(s > 0 for s in samples)
        # Mean of Gamma(k, θ) is k/θ
        assert abs(samples.mean() - 2.0) < 0.2

    def test_bernoulli_creation(self):
        """Test Bernoulli distribution creation."""
        dist = aleator.bernoulli(self.backend, 0.7)
        assert dist.p == 0.7

        # Test validation
        with pytest.raises(ValueError, match="Probability must be in"):
            aleator.bernoulli(self.backend, 1.5)

    def test_bernoulli_sampling(self):
        """Test Bernoulli distribution sampling."""
        dist = aleator.bernoulli(self.backend, 0.3)

        # Single sample
        sample = dist.sample()
        assert sample in [0.0, 1.0]

        # Multiple samples
        samples = dist.sample_n(1000, seed=42)
        assert all(s in [0.0, 1.0] for s in samples)
        assert abs(samples.mean() - 0.3) < 0.05

    def test_categorical_creation(self):
        """Test Categorical distribution creation."""
        probs = [0.2, 0.5, 0.3]
        dist = aleator.categorical(self.backend, probs)
        assert dist.probs == probs

        # Test validation
        with pytest.raises(ValueError, match="Probabilities must sum to 1"):
            aleator.categorical(self.backend, [0.5, 0.5, 0.5])

    def test_categorical_sampling(self):
        """Test Categorical distribution sampling."""
        probs = [0.1, 0.6, 0.3]
        dist = aleator.categorical(self.backend, probs)

        # Single sample
        sample = dist.sample()
        assert 0 <= sample < 3

        # Multiple samples
        samples = dist.sample_n(1000, seed=42)
        assert all(0 <= s < 3 for s in samples)

        # Check approximate probabilities
        unique, counts = np.unique(samples, return_counts=True)
        empirical_probs = counts / len(samples)
        for i, p in enumerate(probs):
            assert abs(empirical_probs[i] - p) < 0.05

    def test_forward_sample(self):
        """Test forward sampling utility."""
        dist = aleator.normal(self.backend, 0.0, 1.0)
        samples = aleator.forward_sample(dist, 100, seed=42)
        assert samples.shape == (100,)
        assert all(np.isfinite(samples))

    @given(
        mean=st.floats(min_value=-100, max_value=100),
        std=st.floats(min_value=0.1, max_value=10),
    )
    def test_normal_properties(self, mean, std):
        """Property-based testing for Normal distribution."""
        dist = aleator.normal(self.backend, mean, std)

        # Test single sample
        sample = dist.sample()
        assert isinstance(sample, float)
        assert np.isfinite(sample)

        # Test log_prob
        log_p = dist.log_prob(mean)
        assert np.isfinite(log_p)

    @given(
        alpha=st.floats(min_value=0.1, max_value=10),
        beta=st.floats(min_value=0.1, max_value=10),
    )
    def test_beta_properties(self, alpha, beta):
        """Property-based testing for Beta distribution."""
        dist = aleator.beta(self.backend, alpha, beta)

        # Test single sample
        sample = dist.sample()
        assert 0.0 <= sample <= 1.0

        # Test log_prob at valid point
        log_p = dist.log_prob(0.5)
        assert np.isfinite(log_p)


class TestBackend:
    """Test backend functionality."""

    def test_backend_creation(self):
        """Test NativeBackend creation."""
        backend = aleator.NativeBackend()
        assert repr(backend) == "NativeBackend(dtype=float64)"

    def test_backend_reuse(self):
        """Test reusing backend across distributions."""
        backend = aleator.NativeBackend()

        dist1 = aleator.normal(backend, 0.0, 1.0)
        dist2 = aleator.beta(backend, 2.0, 2.0)

        # Both distributions should work with same backend
        assert isinstance(dist1.sample(), float)
        assert isinstance(dist2.sample(), float)
