"""Tests for aleator distribution implementations."""

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import stats

import aleator

from .aleator_test_utils import (
    check_distribution_support,
    extract_sample_value,
    forward_sample,
    get_available_backends,
    log_prob_batch,
    sample_n,
)


class TestNormal:
    """Test suite for Normal distribution."""

    def test_normal_creation(self) -> None:
        """Test Normal distribution creation."""
        # Valid creation
        dist = aleator.Normal(0, 1)
        assert dist is not None
        # Note: repr format is different in new API
        assert "Normal" in repr(dist)
        assert "mean=0" in repr(dist) or "mean=0.0" in repr(dist)
        assert "std=1" in repr(dist) or "std=1.0" in repr(dist)

    def test_normal_invalid_params(self) -> None:
        """Test Normal distribution parameter validation."""
        # Negative std should raise
        with pytest.raises(ValueError, match="Standard deviation must be positive"):
            aleator.Normal(0, -1)

        # Zero std should raise
        with pytest.raises(ValueError, match="Standard deviation must be positive"):
            aleator.Normal(0, 0)

    @pytest.mark.parametrize("mean,std", [(0, 1), (-2, 0.5), (5, 2), (100, 10)])
    def test_normal_single_sample(self, mean: float, std: float) -> None:
        """Test single sample from Normal distribution."""
        dist = aleator.Normal(mean, std)
        sample = dist.sample(seed=42)

        # Check sample is finite
        assert math.isfinite(sample)

        # Very loose bounds check (within 5 std devs)
        assert mean - 5 * std <= sample <= mean + 5 * std

    @pytest.mark.parametrize("mean,std", [(0, 1), (-2, 0.5), (5, 2)])
    def test_normal_sample_n(self, mean: float, std: float, n_samples: int, seed: int) -> None:
        """Test multiple samples from Normal distribution."""
        dist = aleator.Normal(mean, std)
        samples = sample_n(dist, n_samples, seed=seed)

        # Check shape
        assert isinstance(samples, np.ndarray)
        assert samples.shape == (n_samples,)

        # Check all samples are finite
        assert np.all(np.isfinite(samples))

        # Check samples are in reasonable range
        assert check_distribution_support(dist, samples)

    def test_normal_sample_reproducibility(self, seed: int) -> None:
        """Test that seeded sampling is reproducible."""
        dist = aleator.Normal(0, 1)

        samples1 = sample_n(dist, 100, seed=seed)
        samples2 = sample_n(dist, 100, seed=seed)

        assert_allclose(samples1, samples2)

    @pytest.mark.parametrize("mean,std", [(0, 1), (-2, 0.5), (5, 2)])
    def test_normal_log_prob(self, mean: float, std: float) -> None:
        """Test log probability computation."""
        dist = aleator.Normal(mean, std)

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
        dist = aleator.Normal(0, 1)
        values = np.array([-2, -1, 0, 1, 2], dtype=np.float64)

        log_probs = log_prob_batch(dist, values)
        expected = stats.norm(0, 1).logpdf(values)

        assert isinstance(log_probs, np.ndarray)
        assert log_probs.shape == values.shape
        assert_allclose(log_probs, expected, rtol=1e-6)

    def test_normal_properties(self) -> None:
        """Test Normal distribution properties."""
        mean, std = 2.5, 1.5
        dist = aleator.Normal(mean, std)

        # Test properties are accessible
        assert dist.mean == mean
        assert dist.std == std

    @pytest.mark.statistical
    @pytest.mark.slow
    def test_normal_distribution_statistics(self, tolerance: dict[str, float]) -> None:
        """Test that Normal samples match expected statistics."""
        mean, std = 2.0, 3.0
        dist = aleator.Normal(mean, std)
        samples = sample_n(dist, 100000, seed=42)

        # Check mean and std
        assert_allclose(np.mean(samples), mean, rtol=tolerance["mean"])
        assert_allclose(np.std(samples), std, rtol=tolerance["std"])

        # Kolmogorov-Smirnov test
        ks_stat, p_value = stats.kstest(samples, stats.norm(mean, std).cdf)
        assert p_value > tolerance["ks"], f"KS test failed: p={p_value}"

    @pytest.mark.parametrize("backend", get_available_backends())
    def test_normal_with_backends(self, backend: aleator.NativeBackend | aleator.BurnBackend) -> None:
        """Test Normal distribution with different backends."""
        dist = aleator.Normal(0.0, 1.0, backend=backend)

        # Test sampling works
        sample = dist.sample(seed=42)
        sample_value = extract_sample_value(sample)
        assert math.isfinite(sample_value)

        # Test log_prob works
        log_prob = dist.log_prob(0.0)
        log_prob_value = extract_sample_value(log_prob)
        assert math.isfinite(log_prob_value)


class TestBeta:
    """Test suite for Beta distribution."""

    def test_beta_creation(self) -> None:
        """Test Beta distribution creation."""
        # Valid creation
        dist = aleator.Beta(2, 2)
        assert dist is not None
        # Note: repr format is different in new API
        assert "Beta" in repr(dist)

    def test_beta_invalid_params(self) -> None:
        """Test Beta distribution parameter validation."""
        # Negative alpha
        with pytest.raises(ValueError, match="Alpha and beta must be positive"):
            aleator.Beta(-1, 2)

        # Negative beta
        with pytest.raises(ValueError, match="Alpha and beta must be positive"):
            aleator.Beta(2, -1)

        # Zero parameters
        with pytest.raises(ValueError, match="Alpha and beta must be positive"):
            aleator.Beta(0, 2)

    @pytest.mark.parametrize("alpha,beta", [(1, 1), (2, 2), (0.5, 0.5), (5, 2)])
    def test_beta_single_sample(self, alpha: float, beta: float) -> None:
        """Test single sample from Beta distribution."""
        dist = aleator.Beta(alpha, beta)
        sample = dist.sample(seed=42)

        # Check sample is in [0, 1]
        assert 0 <= sample <= 1
        assert math.isfinite(sample)

    def test_beta_sample_n(self, n_samples: int, seed: int) -> None:
        """Test multiple samples from Beta distribution."""
        dist = aleator.Beta(2, 3)
        samples = sample_n(dist, n_samples, seed=seed)

        # Check shape
        assert isinstance(samples, np.ndarray)
        assert samples.shape == (n_samples,)

        # Check all samples are in [0, 1]
        assert check_distribution_support(dist, samples)
        assert np.all(np.isfinite(samples))

    def test_beta_sample_reproducibility(self, seed: int) -> None:
        """Test that seeded sampling is reproducible."""
        dist = aleator.Beta(2, 3)

        samples1 = sample_n(dist, 100, seed=seed)
        samples2 = sample_n(dist, 100, seed=seed)

        assert_allclose(samples1, samples2)

    @pytest.mark.parametrize("alpha,beta", [(1, 1), (2, 2), (0.5, 0.5), (5, 2)])
    def test_beta_log_prob(self, alpha: float, beta: float) -> None:
        """Test log probability computation."""
        dist = aleator.Beta(alpha, beta)

        # Test at various points in [0, 1]
        for x in [0.1, 0.25, 0.5, 0.75, 0.9]:
            log_prob = dist.log_prob(x)
            expected = stats.beta(alpha, beta).logpdf(x)
            assert_allclose(log_prob, expected, rtol=1e-5)

    def test_beta_log_prob_bounds(self) -> None:
        """Test log probability at boundary values."""
        dist = aleator.Beta(2, 2)

        # Test at boundaries - aleator returns -inf at exact boundaries
        log_prob_0 = dist.log_prob(0.0)
        log_prob_1 = dist.log_prob(1.0)

        # Aleator implementation returns -inf at boundaries for all Beta distributions
        assert log_prob_0 == -np.inf
        assert log_prob_1 == -np.inf

        # Test near boundaries - should be finite
        log_prob_near_0 = dist.log_prob(0.001)
        log_prob_near_1 = dist.log_prob(0.999)
        assert math.isfinite(log_prob_near_0)
        assert math.isfinite(log_prob_near_1)

        # Values outside [0, 1] should return -inf
        log_prob_neg = dist.log_prob(-0.1)
        log_prob_large = dist.log_prob(1.1)

        assert log_prob_neg == -np.inf
        assert log_prob_large == -np.inf

    def test_beta_properties(self) -> None:
        """Test Beta distribution properties."""
        alpha, beta = 2.0, 3.0
        dist = aleator.Beta(alpha, beta)

        # Test properties are accessible
        assert dist.alpha == alpha
        assert dist.beta == beta

    @pytest.mark.statistical
    @pytest.mark.slow
    def test_beta_distribution_statistics(self, tolerance: dict[str, float]) -> None:
        """Test that Beta samples match expected statistics."""
        alpha, beta = 2.0, 3.0
        dist = aleator.Beta(alpha, beta)
        samples = sample_n(dist, 100000, seed=42)

        # Expected mean and variance
        expected_mean = alpha / (alpha + beta)
        expected_var = (alpha * beta) / ((alpha + beta) ** 2 * (alpha + beta + 1))

        # Check mean and variance
        assert_allclose(np.mean(samples), expected_mean, rtol=tolerance["mean"])
        assert_allclose(np.var(samples), expected_var, rtol=tolerance["std"])

        # Kolmogorov-Smirnov test
        ks_stat, p_value = stats.kstest(samples, stats.beta(alpha, beta).cdf)
        assert p_value > tolerance["ks"], f"KS test failed: p={p_value}"


class TestUniform:
    """Test suite for Uniform distribution."""

    def test_uniform_creation(self) -> None:
        """Test Uniform distribution creation."""
        dist = aleator.Uniform(0, 1)
        assert dist is not None
        assert "Uniform" in repr(dist)

    def test_uniform_invalid_params(self) -> None:
        """Test Uniform distribution parameter validation."""
        # High <= low should raise
        with pytest.raises(ValueError):
            aleator.Uniform(1, 0)

    @pytest.mark.parametrize("low,high", [(0, 1), (-1, 1), (5, 10)])
    def test_uniform_single_sample(self, low: float, high: float) -> None:
        """Test single sample from Uniform distribution."""
        dist = aleator.Uniform(low, high)
        sample = dist.sample(seed=42)

        # Check sample is in [low, high]
        assert low <= sample <= high
        assert math.isfinite(sample)

    def test_uniform_properties(self) -> None:
        """Test Uniform distribution properties."""
        low, high = 2.0, 5.0
        dist = aleator.Uniform(low, high)

        assert dist.low == low
        assert dist.high == high


class TestGamma:
    """Test suite for Gamma distribution."""

    def test_gamma_creation(self) -> None:
        """Test Gamma distribution creation."""
        dist = aleator.Gamma(2, 1)
        assert dist is not None
        assert "Gamma" in repr(dist)

    @pytest.mark.parametrize("shape,rate", [(1, 1), (2, 0.5), (0.5, 2)])
    def test_gamma_single_sample(self, shape: float, rate: float) -> None:
        """Test single sample from Gamma distribution."""
        dist = aleator.Gamma(shape, rate)
        sample = dist.sample(seed=42)

        # Check sample is positive
        assert sample > 0
        assert math.isfinite(sample)

    def test_gamma_properties(self) -> None:
        """Test Gamma distribution properties."""
        shape, rate = 2.0, 1.5
        dist = aleator.Gamma(shape, rate)

        assert dist.shape == shape
        assert dist.rate == rate


class TestBernoulli:
    """Test suite for Bernoulli distribution."""

    def test_bernoulli_creation(self) -> None:
        """Test Bernoulli distribution creation."""
        dist = aleator.Bernoulli(0.5)
        assert dist is not None
        assert "Bernoulli" in repr(dist)

    def test_bernoulli_invalid_params(self) -> None:
        """Test Bernoulli distribution parameter validation."""
        # p outside [0,1] should raise
        with pytest.raises(ValueError):
            aleator.Bernoulli(-0.1)

        with pytest.raises(ValueError):
            aleator.Bernoulli(1.1)

    @pytest.mark.parametrize("p", [0.0, 0.25, 0.5, 0.75, 1.0])
    def test_bernoulli_single_sample(self, p: float) -> None:
        """Test single sample from Bernoulli distribution."""
        dist = aleator.Bernoulli(p)
        sample = dist.sample(seed=42)

        # Check sample is 0 or 1
        assert sample in [0.0, 1.0]

    def test_bernoulli_properties(self) -> None:
        """Test Bernoulli distribution properties."""
        p = 0.7
        dist = aleator.Bernoulli(p)

        assert dist.p == p


class TestForwardSample:
    """Test suite for forward_sample function."""

    def test_forward_sample_normal(self, n_samples: int, seed: int) -> None:
        """Test forward sampling with Normal distribution."""
        dist = aleator.Normal(0, 1)
        samples = forward_sample(dist, n_samples, seed=seed)

        assert isinstance(samples, np.ndarray)
        assert samples.shape == (n_samples,)
        assert np.all(np.isfinite(samples))

    def test_forward_sample_beta(self, n_samples: int, seed: int) -> None:
        """Test forward sampling with Beta distribution."""
        dist = aleator.Beta(2, 2)
        samples = forward_sample(dist, n_samples, seed=seed)

        assert isinstance(samples, np.ndarray)
        assert samples.shape == (n_samples,)
        assert np.all((samples >= 0) & (samples <= 1))

    def test_forward_sample_reproducibility(self, seed: int) -> None:
        """Test that forward sampling is reproducible with seed."""
        dist = aleator.Normal(5, 2)

        samples1 = forward_sample(dist, 1000, seed=seed)
        samples2 = forward_sample(dist, 1000, seed=seed)

        assert_allclose(samples1, samples2)

    def test_forward_sample_different_seeds(self) -> None:
        """Test that different seeds produce different results."""
        dist = aleator.Normal(0, 1)

        samples1 = forward_sample(dist, 100, seed=42)
        samples2 = forward_sample(dist, 100, seed=123)

        # Should be different (with high probability)
        assert not np.allclose(samples1, samples2)
