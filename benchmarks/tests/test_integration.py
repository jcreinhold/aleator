"""Integration tests for aleator with other libraries."""

import numpy as np
import pytest
import torch
from numpy.testing import assert_allclose
from scipy import stats

import aleator

from .aleator_test_utils import (
    extract_sample_value,
    get_available_backends,
    log_prob_batch,
    sample_n,
)


class TestNumpyIntegration:
    """Test integration with NumPy."""

    def test_samples_are_numpy_arrays(self) -> None:
        """Test that samples from helper functions are proper NumPy arrays."""
        dist = aleator.Normal(0, 1)
        samples = sample_n(dist, 100, seed=42)

        assert isinstance(samples, np.ndarray)
        assert samples.dtype == np.float64
        assert samples.flags.c_contiguous

    def test_numpy_operations_on_samples(self) -> None:
        """Test that samples work with NumPy operations."""
        dist = aleator.Normal(5, 2)
        samples = sample_n(dist, 1000, seed=42)

        # Standard NumPy operations should work
        mean = np.mean(samples)
        std = np.std(samples)
        median = np.median(samples)

        assert 4 < mean < 6
        assert 1.5 < std < 2.5
        assert 4 < median < 6

        # Vectorized operations
        transformed = np.exp(samples)
        assert transformed.shape == samples.shape
        assert np.all(transformed > 0)

    def test_log_prob_batch_with_numpy(self) -> None:
        """Test log_prob_batch helper with various NumPy array types."""
        dist = aleator.Normal(0, 1)

        # Different array creation methods
        arrays = [
            np.array([0.0, 1.0, -1.0]),
            np.linspace(-2, 2, 10),
            np.random.default_rng(42).standard_normal(20),
            np.zeros(5),
            np.ones(5) * 0.5,
        ]

        for arr in arrays:
            log_probs = log_prob_batch(dist, arr)
            assert log_probs.shape == arr.shape
            assert log_probs.dtype == np.float64

    def test_single_sample_compatibility(self) -> None:
        """Test that individual samples work with NumPy."""
        _ = aleator.Normal(0, 1)

        # Test with different backends
        for backend in get_available_backends():
            dist_with_backend = aleator.Normal(0.0, 1.0, backend=backend)
            sample = dist_with_backend.sample(seed=42)
            sample_value = extract_sample_value(sample)

            # Should work with NumPy operations
            np_sample = np.array(sample_value)
            assert np.isfinite(np_sample)
            assert isinstance(np_sample.item(), float)


class TestScipyIntegration:
    """Test integration with SciPy."""

    @pytest.mark.statistical
    def test_normal_matches_scipy(self) -> None:
        """Test that Normal distribution matches SciPy's implementation."""
        mean, std = 3.0, 2.0
        aleator_dist = aleator.Normal(mean, std)
        scipy_dist = stats.norm(mean, std)

        # Compare log probabilities
        x_values = np.linspace(mean - 3 * std, mean + 3 * std, 100)
        aleator_log_probs = log_prob_batch(aleator_dist, x_values)
        scipy_log_probs = scipy_dist.logpdf(x_values)

        assert_allclose(aleator_log_probs, scipy_log_probs, rtol=1e-6)

        # Compare samples statistically
        aleator_samples = sample_n(aleator_dist, 10000, seed=42)
        scipy_samples = scipy_dist.rvs(size=10000, random_state=42)

        # Two-sample KS test
        ks_stat, p_value = stats.ks_2samp(aleator_samples, scipy_samples)
        assert p_value > 0.01  # Should not reject null hypothesis

    @pytest.mark.statistical
    def test_beta_matches_scipy(self) -> None:
        """Test that Beta distribution matches SciPy's implementation."""
        alpha, beta = 2.0, 3.0
        aleator_dist = aleator.Beta(alpha, beta)
        scipy_dist = stats.beta(alpha, beta)

        # Compare log probabilities (avoid boundaries where aleator returns -inf)
        x_values = np.linspace(0.01, 0.99, 50)
        aleator_log_probs = log_prob_batch(aleator_dist, x_values)
        scipy_log_probs = scipy_dist.logpdf(x_values)

        assert_allclose(aleator_log_probs, scipy_log_probs, rtol=1e-5)

        # Compare samples statistically
        aleator_samples = sample_n(aleator_dist, 10000, seed=42)
        scipy_samples = scipy_dist.rvs(size=10000, random_state=42)

        # Two-sample KS test
        ks_stat, p_value = stats.ks_2samp(aleator_samples, scipy_samples)
        assert p_value > 0.01

    def test_uniform_matches_scipy(self) -> None:
        """Test that Uniform distribution matches SciPy's implementation."""
        low, high = -2.0, 3.0
        aleator_dist = aleator.Uniform(low, high)
        scipy_dist = stats.uniform(loc=low, scale=high - low)

        # Compare log probabilities
        x_values = np.linspace(low + 0.01, high - 0.01, 50)
        aleator_log_probs = log_prob_batch(aleator_dist, x_values)
        scipy_log_probs = scipy_dist.logpdf(x_values)

        assert_allclose(aleator_log_probs, scipy_log_probs, rtol=1e-6)


class TestPyTorchCompatibility:
    """Test compatibility with PyTorch tensors."""

    def test_samples_to_torch(self) -> None:
        """Test converting samples to PyTorch tensors."""
        dist = aleator.Normal(0, 1)
        samples = sample_n(dist, 100, seed=42)

        # Convert to PyTorch
        tensor = torch.from_numpy(samples)
        assert tensor.shape == (100,)
        assert tensor.dtype == torch.float64

        # Operations should work
        mean = tensor.mean()
        assert -0.5 < mean < 0.5

    def test_torch_values_to_log_prob(self) -> None:
        """Test computing log_prob from PyTorch tensor values."""
        dist = aleator.Normal(0, 1)

        # Create PyTorch tensor
        values_torch = torch.randn(50, dtype=torch.float64)
        values_numpy = values_torch.numpy()

        # Compute log probabilities using helper
        log_probs = log_prob_batch(dist, values_numpy)

        # Convert back to torch
        log_probs_torch = torch.from_numpy(log_probs)
        assert log_probs_torch.shape == values_torch.shape

    def test_individual_sample_torch_conversion(self) -> None:
        """Test converting individual samples to PyTorch."""
        _ = aleator.Normal(0, 1)

        for backend in get_available_backends():
            dist_with_backend = aleator.Normal(0.0, 1.0, backend=backend)
            sample = dist_with_backend.sample(seed=42)
            sample_value = extract_sample_value(sample)

            # Convert to torch
            torch_sample = torch.tensor(sample_value)
            assert torch_sample.dtype == torch.float32  # Default dtype
            assert torch_sample.shape == ()  # Scalar


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_extreme_parameters(self) -> None:
        """Test distributions with extreme parameters."""
        # Very small std
        dist1 = aleator.Normal(0, 1e-6)
        sample = dist1.sample(seed=42)
        assert abs(sample) < 1e-3

        # Very large std
        dist2 = aleator.Normal(0, 1e6)
        samples = sample_n(dist2, 1000, seed=42)
        assert samples.std() > 1e3  # Should be large but maybe not exactly 1e6

        # Extreme beta parameters
        dist3 = aleator.Beta(0.01, 0.01)
        samples = sample_n(dist3, 1000, seed=42)
        # Beta(0.01, 0.01) should produce samples near boundaries
        assert np.any(samples < 0.1) or np.any(samples > 0.9)

    def test_zero_samples(self) -> None:
        """Test behavior with zero samples requested."""
        dist = aleator.Normal(0, 1)
        samples = sample_n(dist, 0, seed=42)

        assert isinstance(samples, np.ndarray)
        assert samples.shape == (0,)
        assert samples.dtype == np.float64

    def test_large_sample_sizes(self) -> None:
        """Test with large sample sizes."""
        dist = aleator.Normal(0, 1)

        # Test moderately large sample size
        samples = sample_n(dist, 50000, seed=42)
        assert samples.shape == (50000,)
        assert np.isfinite(samples).all()

        # Check statistical properties are reasonable
        assert abs(np.mean(samples)) < 0.1  # Should be close to 0
        assert 0.9 < np.std(samples) < 1.1  # Should be close to 1

    def test_numerical_stability(self) -> None:
        """Test numerical stability with extreme log probabilities."""
        # Normal with very small std - log prob should be very negative far from mean
        dist = aleator.Normal(0, 0.001)

        # Far from mean
        log_prob_far = dist.log_prob(10.0)
        assert log_prob_far < -1000  # Should be very negative
        assert np.isfinite(log_prob_far)

        # At mean
        log_prob_mean = dist.log_prob(0.0)
        assert np.isfinite(log_prob_mean)

    def test_backend_consistency(self) -> None:
        """Test that different backends produce consistent results."""
        backends = get_available_backends()

        if len(backends) < 2:
            pytest.skip("Need at least 2 backends for consistency test")

        # Test same distribution with different backends
        results = []
        for backend in backends:
            dist = aleator.Normal(0.0, 1.0, backend=backend)
            sample = dist.sample(seed=42)
            sample_value = extract_sample_value(sample)
            results.append(sample_value)

        # Results should be close (allowing for small numerical differences)
        for i in range(1, len(results)):
            assert abs(results[0] - results[i]) < 1e-10

    def test_parameter_edge_values(self) -> None:
        """Test distributions at parameter edge values."""
        # Beta with alpha=beta=1 (uniform on [0,1])
        dist = aleator.Beta(1.0, 1.0)
        samples = sample_n(dist, 1000, seed=42)

        # Should be approximately uniform
        assert np.all((samples >= 0) & (samples <= 1))
        # Mean should be around 0.5
        assert 0.4 < np.mean(samples) < 0.6

        # Bernoulli with extreme probabilities
        dist_low = aleator.Bernoulli(0.001)
        samples_low = sample_n(dist_low, 1000, seed=42)
        assert np.mean(samples_low) < 0.1  # Should be mostly 0s

        dist_high = aleator.Bernoulli(0.999)
        samples_high = sample_n(dist_high, 1000, seed=42)
        assert np.mean(samples_high) > 0.9  # Should be mostly 1s
