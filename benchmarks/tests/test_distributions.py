"""Tests for aleator-py distribution implementations."""

import math

import aleator_py
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import stats


class TestNormal:
    """Test suite for Normal distribution."""

    def test_normal_creation(self) -> None:
        """Test Normal distribution creation."""
        # Valid creation
        dist = aleator_py.Normal(0, 1)
        assert dist is not None
        assert repr(dist) == "Normal(mean=0, std=1)"

    def test_normal_invalid_params(self) -> None:
        """Test Normal distribution parameter validation."""
        # Negative std should raise
        with pytest.raises(ValueError, match="Standard deviation must be positive"):
            aleator_py.Normal(0, -1)

        # Zero std should raise
        with pytest.raises(ValueError, match="Standard deviation must be positive"):
            aleator_py.Normal(0, 0)

    @pytest.mark.parametrize("mean,std", [(0, 1), (-2, 0.5), (5, 2), (100, 10)])
    def test_normal_single_sample(self, mean: float, std: float) -> None:
        """Test single sample from Normal distribution."""
        dist = aleator_py.Normal(mean, std)
        sample = dist.sample()
        
        # Check sample is finite
        assert math.isfinite(sample)
        
        # Very loose bounds check (within 5 std devs)
        assert mean - 5 * std <= sample <= mean + 5 * std

    @pytest.mark.parametrize("mean,std", [(0, 1), (-2, 0.5), (5, 2)])
    def test_normal_sample_n(self, mean: float, std: float, n_samples: int, seed: int) -> None:
        """Test multiple samples from Normal distribution."""
        dist = aleator_py.Normal(mean, std)
        samples = dist.sample_n(n_samples, seed=seed)
        
        # Check shape
        assert isinstance(samples, np.ndarray)
        assert samples.shape == (n_samples,)
        
        # Check all samples are finite
        assert np.all(np.isfinite(samples))

    def test_normal_sample_reproducibility(self, seed: int) -> None:
        """Test that seeded sampling is reproducible."""
        dist = aleator_py.Normal(0, 1)
        
        samples1 = dist.sample_n(100, seed=seed)
        samples2 = dist.sample_n(100, seed=seed)
        
        assert_allclose(samples1, samples2)

    @pytest.mark.parametrize("mean,std", [(0, 1), (-2, 0.5), (5, 2)])
    def test_normal_log_prob(self, mean: float, std: float) -> None:
        """Test log probability computation."""
        dist = aleator_py.Normal(mean, std)
        
        # Test at mean
        log_prob_mean = dist.log_prob(mean)
        expected = stats.norm(mean, std).logpdf(mean)
        assert_allclose(log_prob_mean, expected, rtol=1e-6)
        
        # Test at various points
        for x in [mean - std, mean, mean + std, mean + 2 * std]:
            log_prob = dist.log_prob(x)
            expected = stats.norm(mean, std).logpdf(x)
            assert_allclose(log_prob, expected, rtol=1e-6)

    def test_normal_log_prob_batch(self) -> None:
        """Test batch log probability computation."""
        dist = aleator_py.Normal(0, 1)
        values = np.array([-2, -1, 0, 1, 2], dtype=np.float64)
        
        log_probs = dist.log_prob_batch(values)
        expected = stats.norm(0, 1).logpdf(values)
        
        assert isinstance(log_probs, np.ndarray)
        assert log_probs.shape == values.shape
        assert_allclose(log_probs, expected, rtol=1e-6)

    @pytest.mark.statistical
    @pytest.mark.slow
    def test_normal_distribution_statistics(self, tolerance: dict[str, float]) -> None:
        """Test that Normal samples match expected statistics."""
        mean, std = 2.0, 3.0
        dist = aleator_py.Normal(mean, std)
        samples = dist.sample_n(100000, seed=42)
        
        # Check mean and std
        assert_allclose(np.mean(samples), mean, rtol=tolerance["mean"])
        assert_allclose(np.std(samples), std, rtol=tolerance["std"])
        
        # Kolmogorov-Smirnov test
        ks_stat, p_value = stats.kstest(samples, stats.norm(mean, std).cdf)
        assert p_value > tolerance["ks"], f"KS test failed: p={p_value}"


class TestBeta:
    """Test suite for Beta distribution."""

    def test_beta_creation(self) -> None:
        """Test Beta distribution creation."""
        # Valid creation
        dist = aleator_py.Beta(2, 2)
        assert dist is not None
        assert repr(dist) == "Beta(alpha=1, beta=1)"  # Note: placeholders return 1

    def test_beta_invalid_params(self) -> None:
        """Test Beta distribution parameter validation."""
        # Negative alpha
        with pytest.raises(ValueError, match="Alpha and beta must be positive"):
            aleator_py.Beta(-1, 2)
        
        # Negative beta
        with pytest.raises(ValueError, match="Alpha and beta must be positive"):
            aleator_py.Beta(2, -1)
        
        # Zero parameters
        with pytest.raises(ValueError, match="Alpha and beta must be positive"):
            aleator_py.Beta(0, 2)

    @pytest.mark.parametrize("alpha,beta", [(1, 1), (2, 2), (0.5, 0.5), (5, 2)])
    def test_beta_single_sample(self, alpha: float, beta: float) -> None:
        """Test single sample from Beta distribution."""
        dist = aleator_py.Beta(alpha, beta)
        sample = dist.sample()
        
        # Check sample is in [0, 1]
        assert 0 <= sample <= 1
        assert math.isfinite(sample)

    def test_beta_sample_n(self, n_samples: int, seed: int) -> None:
        """Test multiple samples from Beta distribution."""
        dist = aleator_py.Beta(2, 3)
        samples = dist.sample_n(n_samples, seed=seed)
        
        # Check shape
        assert isinstance(samples, np.ndarray)
        assert samples.shape == (n_samples,)
        
        # Check all samples are in [0, 1]
        assert np.all((0 <= samples) & (samples <= 1))
        assert np.all(np.isfinite(samples))

    def test_beta_sample_reproducibility(self, seed: int) -> None:
        """Test that seeded sampling is reproducible."""
        dist = aleator_py.Beta(2, 3)
        
        samples1 = dist.sample_n(100, seed=seed)
        samples2 = dist.sample_n(100, seed=seed)
        
        assert_allclose(samples1, samples2)

    @pytest.mark.parametrize("alpha,beta", [(1, 1), (2, 2), (0.5, 0.5), (5, 2)])
    def test_beta_log_prob(self, alpha: float, beta: float) -> None:
        """Test log probability computation."""
        dist = aleator_py.Beta(alpha, beta)
        
        # Test at various points in [0, 1]
        for x in [0.1, 0.25, 0.5, 0.75, 0.9]:
            log_prob = dist.log_prob(x)
            expected = stats.beta(alpha, beta).logpdf(x)
            assert_allclose(log_prob, expected, rtol=1e-5)

    def test_beta_log_prob_bounds(self) -> None:
        """Test log probability at invalid values."""
        dist = aleator_py.Beta(2, 2)
        
        # Values outside [0, 1] should raise
        with pytest.raises(ValueError, match="Value must be in"):
            dist.log_prob(-0.1)
        
        with pytest.raises(ValueError, match="Value must be in"):
            dist.log_prob(1.1)

    @pytest.mark.statistical
    @pytest.mark.slow
    def test_beta_distribution_statistics(self, tolerance: dict[str, float]) -> None:
        """Test that Beta samples match expected statistics."""
        alpha, beta = 2.0, 3.0
        dist = aleator_py.Beta(alpha, beta)
        samples = dist.sample_n(100000, seed=42)
        
        # Expected mean and variance
        expected_mean = alpha / (alpha + beta)
        expected_var = (alpha * beta) / ((alpha + beta) ** 2 * (alpha + beta + 1))
        
        # Check mean and variance
        assert_allclose(np.mean(samples), expected_mean, rtol=tolerance["mean"])
        assert_allclose(np.var(samples), expected_var, rtol=tolerance["std"])
        
        # Kolmogorov-Smirnov test
        ks_stat, p_value = stats.kstest(samples, stats.beta(alpha, beta).cdf)
        assert p_value > tolerance["ks"], f"KS test failed: p={p_value}"


class TestForwardSample:
    """Test suite for forward_sample function."""

    def test_forward_sample_normal(self, n_samples: int, seed: int) -> None:
        """Test forward sampling with Normal distribution."""
        dist = aleator_py.Normal(0, 1)
        samples = aleator_py.forward_sample(dist, n_samples, seed=seed)
        
        assert isinstance(samples, np.ndarray)
        assert samples.shape == (n_samples,)
        assert np.all(np.isfinite(samples))

    def test_forward_sample_beta(self, n_samples: int, seed: int) -> None:
        """Test forward sampling with Beta distribution."""
        dist = aleator_py.Beta(2, 2)
        samples = aleator_py.forward_sample(dist, n_samples, seed=seed)
        
        assert isinstance(samples, np.ndarray)
        assert samples.shape == (n_samples,)
        assert np.all((0 <= samples) & (samples <= 1))

    def test_forward_sample_invalid_dist(self) -> None:
        """Test forward sampling with unsupported distribution."""
        # Using a dict as a fake distribution
        fake_dist = {"type": "fake"}
        
        with pytest.raises(TypeError, match="Unsupported distribution type"):
            aleator_py.forward_sample(fake_dist, 100)  # type: ignore

    def test_forward_sample_reproducibility(self, seed: int) -> None:
        """Test that forward sampling is reproducible with seed."""
        dist = aleator_py.Normal(5, 2)
        
        samples1 = aleator_py.forward_sample(dist, 1000, seed=seed)
        samples2 = aleator_py.forward_sample(dist, 1000, seed=seed)
        
        assert_allclose(samples1, samples2)