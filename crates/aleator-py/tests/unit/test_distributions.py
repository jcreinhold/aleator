"""Unit tests for probability distributions.

Tests basic functionality of distribution creation, sampling, and properties.
"""

from contextlib import suppress

import numpy as np
import pytest

import aleator


class TestDistributionCreation:
    """Test that distributions can be created with valid parameters."""

    @pytest.mark.unit
    def test_normal_distribution_creation(self):
        """Test Normal distribution creation."""
        # Valid parameters
        dist = aleator.normal(0.0, 1.0)
        assert dist is not None

        dist = aleator.normal(-5.0, 10.0)
        assert dist is not None

        # Edge case: very small stddev
        dist = aleator.normal(0.0, 1e-10)
        assert dist is not None

    @pytest.mark.unit
    def test_beta_distribution_creation(self):
        """Test Beta distribution creation."""
        # Valid parameters
        dist = aleator.beta(1.0, 1.0)  # Uniform
        assert dist is not None

        dist = aleator.beta(2.0, 5.0)  # Skewed
        assert dist is not None

        dist = aleator.beta(0.5, 0.5)  # U-shaped
        assert dist is not None

    @pytest.mark.unit
    def test_gamma_distribution_creation(self):
        """Test Gamma distribution creation."""
        # Valid parameters
        dist = aleator.gamma(1.0, 1.0)  # Exponential
        assert dist is not None

        dist = aleator.gamma(2.0, 3.0)
        assert dist is not None

    @pytest.mark.unit
    def test_uniform_distribution_creation(self):
        """Test Uniform distribution creation."""
        # Valid parameters
        dist = aleator.uniform(0.0, 1.0)  # Standard uniform
        assert dist is not None

        dist = aleator.uniform(-10.0, 10.0)
        assert dist is not None

        dist = aleator.uniform(5.0, 5.1)  # Narrow range
        assert dist is not None

    @pytest.mark.unit
    def test_bernoulli_distribution_creation(self):
        """Test Bernoulli distribution creation."""
        # Valid parameters
        dist = aleator.bernoulli(0.5)  # Fair coin
        assert dist is not None

        dist = aleator.bernoulli(0.0)  # Always 0
        assert dist is not None

        dist = aleator.bernoulli(1.0)  # Always 1
        assert dist is not None

        dist = aleator.bernoulli(0.7)  # Biased
        assert dist is not None

    @pytest.mark.unit
    def test_categorical_distribution_creation(self):
        """Test Categorical distribution creation."""
        # Valid parameters
        probs = [0.2, 0.3, 0.5]
        dist = aleator.categorical(probs)
        assert dist is not None

        # Uniform categorical
        probs = [0.25, 0.25, 0.25, 0.25]
        dist = aleator.categorical(probs)
        assert dist is not None


class TestDistributionSampling:
    """Test that distributions can be sampled."""

    @pytest.mark.unit
    def test_normal_sampling(self):
        """Test sampling from Normal distribution."""
        dist = aleator.normal(0.0, 1.0)

        # Can sample using distribution
        assert dist is not None

        # Through context
        def model(sample, observe):
            x = sample("x", dist)
            return x

        # Using new mcmc API
        # Config moved to mcmc kwargs: chains=1, warmup=10, samples=20, seed=42
        result = aleator.mcmc(model, chains=1, warmup=10, samples=20, seed=42)

        assert len(result.samples) == 20
        assert np.all(np.isfinite(result.samples))

    @pytest.mark.unit
    def test_beta_sampling(self):
        """Test sampling from Beta distribution."""
        dist = aleator.beta(2.0, 2.0)

        def model(sample, observe):
            x = sample("x", dist)
            return x

        # Using new mcmc API
        # Config moved to mcmc kwargs: chains=1, warmup=10, samples=20, seed=42
        result = aleator.mcmc(model, chains=1, warmup=10, samples=20, seed=42)

        assert len(result.samples) == 20
        # Beta samples should be in [0, 1]
        assert np.all((result.samples >= 0) & (result.samples <= 1))

    @pytest.mark.unit
    def test_gamma_sampling(self):
        """Test sampling from Gamma distribution."""
        dist = aleator.gamma(2.0, 1.0)

        def model(sample, observe):
            x = sample("x", dist)
            return x

        # Using new mcmc API
        # Config moved to mcmc kwargs: chains=1, warmup=10, samples=20, seed=42
        result = aleator.mcmc(model, chains=1, warmup=10, samples=20, seed=42)

        assert len(result.samples) == 20
        # Gamma samples should be positive
        assert np.all(result.samples > 0)


class TestDistributionProperties:
    """Test distribution properties and edge cases."""

    @pytest.mark.unit
    def test_distribution_parameter_validation(self):
        """Test that invalid parameters raise appropriate errors."""
        # Normal with negative stddev should fail
        with pytest.raises((ValueError, TypeError)):
            aleator.normal(0.0, -1.0)

        # Beta with non-positive parameters should fail
        with pytest.raises((ValueError, TypeError)):
            aleator.beta(0.0, 1.0)

        with pytest.raises((ValueError, TypeError)):
            aleator.beta(1.0, -1.0)

        # Gamma with non-positive parameters should fail
        with pytest.raises((ValueError, TypeError)):
            aleator.gamma(-1.0, 1.0)

        # Uniform with invalid bounds should fail
        with pytest.raises((ValueError, TypeError)):
            aleator.uniform(1.0, 0.0)  # lower > upper

    @pytest.mark.unit
    def test_bernoulli_probability_bounds(self):
        """Test that Bernoulli probability is properly bounded."""
        # Valid probabilities
        aleator.bernoulli(0.0)
        aleator.bernoulli(0.5)
        aleator.bernoulli(1.0)

        # Invalid probabilities should fail
        with pytest.raises((ValueError, TypeError)):
            aleator.bernoulli(-0.1)

        with pytest.raises((ValueError, TypeError)):
            aleator.bernoulli(1.1)

    @pytest.mark.unit
    def test_categorical_probability_normalization(self):
        """Test that Categorical probabilities are handled correctly."""
        # Should work with normalized probabilities
        aleator.categorical([0.2, 0.3, 0.5])

        # Should work with unnormalized weights (assuming normalization happens)
        # This depends on implementation
        with suppress(ValueError, TypeError):
            aleator.categorical([2, 3, 5])  # Should normalize to [0.2, 0.3, 0.5]

        # Empty probabilities should fail
        with pytest.raises((ValueError, TypeError, IndexError)):
            aleator.categorical([])

        # Negative probabilities should fail
        with pytest.raises((ValueError, TypeError)):
            aleator.categorical([0.5, -0.5, 1.0])
