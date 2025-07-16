"""Integration tests for aleator-py with other libraries."""

import aleator_py
import numpy as np
import pytest
import torch
from numpy.testing import assert_allclose
from scipy import stats


class TestNumpyIntegration:
    """Test integration with NumPy."""

    def test_samples_are_numpy_arrays(self) -> None:
        """Test that samples are proper NumPy arrays."""
        dist = aleator_py.Normal(0, 1)
        samples = dist.sample_n(100)
        
        assert isinstance(samples, np.ndarray)
        assert samples.dtype == np.float64
        assert samples.flags.c_contiguous

    def test_numpy_operations_on_samples(self) -> None:
        """Test that samples work with NumPy operations."""
        dist = aleator_py.Normal(5, 2)
        samples = dist.sample_n(1000)
        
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
        """Test log_prob_batch with various NumPy array types."""
        dist = aleator_py.Normal(0, 1)
        
        # Different array creation methods
        arrays = [
            np.array([0.0, 1.0, -1.0]),
            np.linspace(-2, 2, 10),
            np.random.randn(20),
            np.zeros(5),
            np.ones(5) * 0.5,
        ]
        
        for arr in arrays:
            log_probs = dist.log_prob_batch(arr)
            assert log_probs.shape == arr.shape
            assert log_probs.dtype == np.float64


class TestScipyIntegration:
    """Test integration with SciPy."""

    @pytest.mark.statistical
    def test_normal_matches_scipy(self) -> None:
        """Test that Normal distribution matches SciPy's implementation."""
        mean, std = 3.0, 2.0
        aleator_dist = aleator_py.Normal(mean, std)
        scipy_dist = stats.norm(mean, std)
        
        # Compare log probabilities
        x_values = np.linspace(mean - 3*std, mean + 3*std, 100)
        aleator_log_probs = aleator_dist.log_prob_batch(x_values)
        scipy_log_probs = scipy_dist.logpdf(x_values)
        
        assert_allclose(aleator_log_probs, scipy_log_probs, rtol=1e-6)
        
        # Compare samples statistically
        aleator_samples = aleator_dist.sample_n(10000, seed=42)
        
        # Two-sample KS test
        ks_stat, p_value = stats.ks_2samp(
            aleator_samples,
            scipy_dist.rvs(size=10000, random_state=42)
        )
        assert p_value > 0.01  # Should not reject null hypothesis

    @pytest.mark.statistical
    def test_beta_matches_scipy(self) -> None:
        """Test that Beta distribution matches SciPy's implementation."""
        alpha, beta = 2.0, 3.0
        aleator_dist = aleator_py.Beta(alpha, beta)
        scipy_dist = stats.beta(alpha, beta)
        
        # Compare log probabilities
        x_values = np.linspace(0.1, 0.9, 50)
        aleator_log_probs = np.array([aleator_dist.log_prob(x) for x in x_values])
        scipy_log_probs = scipy_dist.logpdf(x_values)
        
        assert_allclose(aleator_log_probs, scipy_log_probs, rtol=1e-5)


class TestPyTorchCompatibility:
    """Test compatibility with PyTorch tensors."""

    def test_samples_to_torch(self) -> None:
        """Test converting samples to PyTorch tensors."""
        dist = aleator_py.Normal(0, 1)
        samples = dist.sample_n(100)
        
        # Convert to PyTorch
        tensor = torch.from_numpy(samples)
        assert tensor.shape == (100,)
        assert tensor.dtype == torch.float64
        
        # Operations should work
        mean = tensor.mean()
        assert -0.5 < mean < 0.5

    def test_torch_values_to_log_prob(self) -> None:
        """Test computing log_prob from PyTorch tensor values."""
        dist = aleator_py.Normal(0, 1)
        
        # Create PyTorch tensor
        values_torch = torch.randn(50)
        values_numpy = values_torch.numpy().astype(np.float64)  # Ensure float64
        
        # Compute log probabilities
        log_probs = dist.log_prob_batch(values_numpy)
        
        # Convert back to torch
        log_probs_torch = torch.from_numpy(log_probs)
        assert log_probs_torch.shape == values_torch.shape


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_extreme_parameters(self) -> None:
        """Test distributions with extreme parameters."""
        # Very small std
        dist1 = aleator_py.Normal(0, 1e-6)
        sample = dist1.sample()
        assert abs(sample) < 1e-3
        
        # Very large std
        dist2 = aleator_py.Normal(0, 1e6)
        samples = dist2.sample_n(1000)
        assert samples.std() > 1e5
        
        # Extreme beta parameters
        dist3 = aleator_py.Beta(0.01, 0.01)
        samples = dist3.sample_n(1000)
        # Should be mostly near 0 or 1
        near_boundaries = np.sum((samples < 0.1) | (samples > 0.9))
        assert near_boundaries > 800

    def test_zero_samples(self) -> None:
        """Test requesting zero samples."""
        dist = aleator_py.Normal(0, 1)
        samples = dist.sample_n(0)
        
        assert isinstance(samples, np.ndarray)
        assert samples.shape == (0,)

    def test_large_sample_sizes(self) -> None:
        """Test generating very large sample sizes."""
        dist = aleator_py.Normal(0, 1)
        
        # Should handle large sizes efficiently
        samples = dist.sample_n(1_000_000)
        assert samples.shape == (1_000_000,)
        assert -0.01 < samples.mean() < 0.01
        assert 0.99 < samples.std() < 1.01

    def test_numerical_stability(self) -> None:
        """Test numerical stability of log probability."""
        dist = aleator_py.Normal(0, 1)
        
        # Very unlikely values
        extreme_values = np.array([-100, -50, 50, 100], dtype=np.float64)
        log_probs = dist.log_prob_batch(extreme_values)
        
        # Should not overflow or return NaN
        assert np.all(np.isfinite(log_probs))
        assert np.all(log_probs < 0)  # All should be negative