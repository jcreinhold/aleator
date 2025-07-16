"""Tests for Aleator distribution bindings."""

import numpy as np
import pytest
from hypothesis import given, strategies as st

import aleator_py as aleator


class TestDistributions:
    """Test all distribution implementations."""

    def test_normal_creation(self):
        """Test Normal distribution creation."""
        dist = aleator.normal(0.0, 1.0)
        assert dist.mean == 0.0
        assert dist.std == 1.0
        assert repr(dist) == "Normal(mean=0.0, std=1.0)"

        # Test validation
        with pytest.raises(ValueError, match="Standard deviation must be positive"):
            aleator.normal(0.0, -1.0)

    def test_normal_sampling(self):
        """Test Normal distribution sampling."""
        dist = aleator.normal(5.0, 2.0)
        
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
        dist = aleator.normal(0.0, 1.0)
        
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
        dist = aleator.beta(2.0, 3.0)
        assert dist.alpha == 2.0
        assert dist.beta == 3.0
        assert repr(dist) == "Beta(alpha=2.0, beta=3.0)"

        # Test validation
        with pytest.raises(ValueError, match="Alpha and beta must be positive"):
            aleator.beta(-1.0, 2.0)

    def test_beta_sampling(self):
        """Test Beta distribution sampling."""
        dist = aleator.beta(2.0, 2.0)
        
        # Single sample
        sample = dist.sample()
        assert 0.0 <= sample <= 1.0
        
        # Multiple samples
        samples = dist.sample_n(1000, seed=42)
        assert all(0.0 <= s <= 1.0 for s in samples)
        assert abs(samples.mean() - 0.5) < 0.05  # Mean of Beta(2,2) is 0.5

    def test_beta_log_prob(self):
        """Test Beta distribution log probability."""
        dist = aleator.beta(2.0, 2.0)
        
        # Test valid values
        log_p = dist.log_prob(0.5)
        assert np.isfinite(log_p)
        
        # Test invalid values
        with pytest.raises(ValueError, match="Value must be in"):
            dist.log_prob(1.5)
        
        # Batch log_prob
        values = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
        log_probs = dist.log_prob_batch(values)
        assert all(np.isfinite(log_probs))

    def test_uniform_creation(self):
        """Test Uniform distribution creation."""
        dist = aleator.uniform(0.0, 10.0)
        assert dist.low == 0.0
        assert dist.high == 10.0
        
        with pytest.raises(ValueError, match="low must be less than high"):
            aleator.uniform(10.0, 0.0)

    def test_uniform_sampling(self):
        """Test Uniform distribution sampling."""
        dist = aleator.uniform(5.0, 15.0)
        
        samples = dist.sample_n(1000, seed=42)
        assert all(5.0 <= s <= 15.0 for s in samples)
        assert abs(samples.mean() - 10.0) < 0.2
        assert abs(samples.min() - 5.0) < 0.5
        assert abs(samples.max() - 15.0) < 0.5

    def test_gamma_creation(self):
        """Test Gamma distribution creation."""
        dist = aleator.gamma(2.0, 1.0)
        assert dist.shape == 2.0
        assert dist.rate == 1.0
        
        with pytest.raises(ValueError, match="Shape and rate must be positive"):
            aleator.gamma(-1.0, 1.0)

    def test_gamma_sampling(self):
        """Test Gamma distribution sampling."""
        dist = aleator.gamma(2.0, 1.0)
        
        samples = dist.sample_n(1000, seed=42)
        assert all(s >= 0.0 for s in samples)
        # Mean of Gamma(α, β) is α/β
        assert abs(samples.mean() - 2.0) < 0.2

    def test_bernoulli_creation(self):
        """Test Bernoulli distribution creation."""
        dist = aleator.bernoulli(0.7)
        assert dist.p == 0.7
        
        with pytest.raises(ValueError, match="Probability must be in"):
            aleator.bernoulli(1.5)

    def test_bernoulli_sampling(self):
        """Test Bernoulli distribution sampling."""
        dist = aleator.bernoulli(0.7)
        
        samples = dist.sample_n(1000, seed=42)
        assert all(s in [0.0, 1.0] for s in samples)
        assert abs(samples.mean() - 0.7) < 0.05

    def test_bernoulli_log_prob(self):
        """Test Bernoulli distribution log probability."""
        dist = aleator.bernoulli(0.7)
        
        assert np.isfinite(dist.log_prob(0.0))
        assert np.isfinite(dist.log_prob(1.0))
        
        with pytest.raises(ValueError, match="Value must be 0 or 1"):
            dist.log_prob(0.5)

    def test_categorical_creation(self):
        """Test Categorical distribution creation."""
        probs = [0.2, 0.3, 0.5]
        dist = aleator.categorical(probs)
        assert dist.probs == probs
        
        # Test validation
        with pytest.raises(ValueError, match="Probabilities cannot be empty"):
            aleator.categorical([])
        
        with pytest.raises(ValueError, match="Probabilities must sum to 1"):
            aleator.categorical([0.5, 0.3])

    def test_categorical_sampling(self):
        """Test Categorical distribution sampling."""
        probs = [0.1, 0.3, 0.6]
        dist = aleator.categorical(probs)
        
        samples = dist.sample_n(1000, seed=42)
        assert all(s in [0.0, 1.0, 2.0] for s in samples)
        
        # Check empirical probabilities
        counts = np.bincount(samples.astype(int))
        empirical_probs = counts / len(samples)
        for i, p in enumerate(probs):
            assert abs(empirical_probs[i] - p) < 0.05

    def test_categorical_log_prob(self):
        """Test Categorical distribution log probability."""
        dist = aleator.categorical([0.2, 0.3, 0.5])
        
        assert np.isfinite(dist.log_prob(0.0))
        assert np.isfinite(dist.log_prob(1.0))
        assert np.isfinite(dist.log_prob(2.0))
        
        with pytest.raises(ValueError, match="must be a valid category index"):
            dist.log_prob(3.0)

    def test_forward_sample(self):
        """Test forward sampling utility function."""
        dist = aleator.normal(0.0, 1.0)
        samples = aleator.forward_sample(dist, 100, seed=42)
        assert samples.shape == (100,)
        assert isinstance(samples, np.ndarray)


class TestPropertyBased:
    """Property-based tests using hypothesis."""

    @given(
        mean=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False),
        std=st.floats(min_value=0.01, max_value=1e3, allow_nan=False),
    )
    def test_normal_properties(self, mean, std):
        """Test Normal distribution properties."""
        dist = aleator.normal(mean, std)
        
        # Test that sampling works
        sample = dist.sample()
        assert np.isfinite(sample)
        
        # Test that log_prob works
        log_p = dist.log_prob(mean)
        assert np.isfinite(log_p)

    @given(
        alpha=st.floats(min_value=0.01, max_value=100, allow_nan=False),
        beta=st.floats(min_value=0.01, max_value=100, allow_nan=False),
    )
    def test_beta_properties(self, alpha, beta):
        """Test Beta distribution properties."""
        dist = aleator.beta(alpha, beta)
        
        # Samples should be in [0, 1]
        samples = dist.sample_n(10)
        assert all(0.0 <= s <= 1.0 for s in samples)
        
        # Log prob at mean should be finite
        mean = alpha / (alpha + beta)
        if 0 < mean < 1:
            log_p = dist.log_prob(mean)
            assert np.isfinite(log_p)

    @given(
        shape=st.floats(min_value=0.01, max_value=100, allow_nan=False),
        rate=st.floats(min_value=0.01, max_value=100, allow_nan=False),
    )
    def test_gamma_properties(self, shape, rate):
        """Test Gamma distribution properties."""
        dist = aleator.gamma(shape, rate)
        
        # Samples should be non-negative
        samples = dist.sample_n(10)
        assert all(s >= 0.0 for s in samples)
        
        # Log prob at mean should be finite
        mean = shape / rate
        log_p = dist.log_prob(mean)
        assert np.isfinite(log_p) or log_p == float('-inf')

    @given(p=st.floats(min_value=0.0, max_value=1.0))
    def test_bernoulli_properties(self, p):
        """Test Bernoulli distribution properties."""
        dist = aleator.bernoulli(p)
        
        # Samples should be 0 or 1
        samples = dist.sample_n(10)
        assert all(s in [0.0, 1.0] for s in samples)
        
        # Log probs should be finite
        if p > 0:
            assert np.isfinite(dist.log_prob(1.0))
        if p < 1:
            assert np.isfinite(dist.log_prob(0.0))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])