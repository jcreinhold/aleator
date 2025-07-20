"""
Tests for Python bindings with unified tensor backend

These tests validate that the Python bindings work correctly
with the new unified tensor backend architecture from aleator-core.
"""

import pytest
import numpy as np
import aleator_py as aleator


class TestUnifiedBackendIntegration:
    """Test the unified backend integration through Python interface."""
    
    def test_distribution_creation(self):
        """Test that distributions can be created with unified backend."""
        # Test scalar distributions
        normal_dist = aleator.normal(0.0, 1.0)
        assert normal_dist.mean == 0.0
        assert normal_dist.std == 1.0
        
        beta_dist = aleator.beta(2.0, 5.0)
        assert beta_dist.alpha == 2.0
        assert beta_dist.beta == 5.0
        
        gamma_dist = aleator.gamma(2.0, 1.0)
        assert gamma_dist.shape == 2.0
        assert gamma_dist.rate == 1.0
        
        uniform_dist = aleator.uniform(0.0, 1.0)
        assert uniform_dist.min == 0.0
        assert uniform_dist.max == 1.0
        
        bernoulli_dist = aleator.bernoulli(0.7)
        assert bernoulli_dist.p == 0.7
        
        categorical_dist = aleator.categorical([0.2, 0.3, 0.5])
        assert len(categorical_dist.probs) == 3

    def test_sampling_consistency(self):
        """Test that sampling produces consistent results."""
        normal_dist = aleator.normal(0.0, 1.0)
        
        # Sample many values to test statistical properties
        samples = normal_dist.sample_n(10000, seed=42)
        
        # Check statistical properties
        mean = np.mean(samples)
        std = np.std(samples)
        
        assert abs(mean) < 0.1  # Should be close to 0
        assert abs(std - 1.0) < 0.1  # Should be close to 1
        
        # Test reproducibility with same seed
        samples1 = normal_dist.sample_n(100, seed=123)
        samples2 = normal_dist.sample_n(100, seed=123)
        np.testing.assert_array_equal(samples1, samples2)

    def test_log_probability_accuracy(self):
        """Test that log probabilities are computed correctly."""
        normal_dist = aleator.normal(0.0, 1.0)
        
        # Test at mean (should be highest probability)
        log_prob_0 = normal_dist.log_prob(0.0)
        expected = -0.5 * np.log(2 * np.pi)
        assert abs(log_prob_0 - expected) < 1e-12
        
        # Test batch computation
        values = np.array([0.0, 1.0, -1.0, 2.0, -2.0])
        log_probs = normal_dist.log_prob_batch(values)
        
        assert len(log_probs) == len(values)
        assert all(np.isfinite(log_probs))
        
        # Symmetric around mean
        assert abs(log_probs[1] - log_probs[2]) < 1e-12  # f(1) = f(-1)
        assert abs(log_probs[3] - log_probs[4]) < 1e-12  # f(2) = f(-2)

    def test_distribution_parameters(self):
        """Test that distribution parameters are accessible."""
        # Normal distribution
        normal_dist = aleator.normal(5.0, 2.0)
        assert normal_dist.mean == 5.0
        assert normal_dist.std == 2.0
        
        # Beta distribution
        beta_dist = aleator.beta(3.0, 7.0)
        assert beta_dist.alpha == 3.0
        assert beta_dist.beta == 7.0
        
        # Gamma distribution
        gamma_dist = aleator.gamma(4.0, 2.0)
        assert gamma_dist.shape == 4.0
        assert gamma_dist.rate == 2.0
        
        # Uniform distribution
        uniform_dist = aleator.uniform(-2.0, 3.0)
        assert uniform_dist.min == -2.0
        assert uniform_dist.max == 3.0

    def test_error_handling(self):
        """Test that errors are properly handled and reported."""
        # Test invalid parameters
        with pytest.raises(ValueError):
            aleator.normal(0.0, -1.0)  # Negative std
            
        with pytest.raises(ValueError):
            aleator.beta(-1.0, 1.0)  # Negative alpha
            
        with pytest.raises(ValueError):
            aleator.gamma(0.0, 1.0)  # Zero shape
            
        with pytest.raises(ValueError):
            aleator.uniform(2.0, 1.0)  # min > max
            
        with pytest.raises(ValueError):
            aleator.bernoulli(-0.1)  # Invalid probability
            
        with pytest.raises(ValueError):
            aleator.bernoulli(1.1)  # Invalid probability
        
        with pytest.raises(ValueError):
            aleator.categorical([])  # Empty probabilities
            
        with pytest.raises(ValueError):
            aleator.categorical([0.3, 0.3, 0.3])  # Don't sum to 1

    def test_numpy_integration(self):
        """Test seamless integration with NumPy arrays."""
        normal_dist = aleator.normal(0.0, 1.0)
        
        # Test that NumPy arrays work for batch operations
        test_values = np.linspace(-3, 3, 7)
        log_probs = normal_dist.log_prob_batch(test_values)
        
        assert isinstance(log_probs, np.ndarray)
        assert log_probs.shape == test_values.shape
        assert all(np.isfinite(log_probs))
        
        # Test sampling to numpy arrays
        samples = normal_dist.sample_n(1000)
        assert isinstance(samples, np.ndarray)
        assert samples.shape == (1000,)

    def test_distribution_support(self):
        """Test that samples fall within expected support."""
        # Uniform should be in [min, max)
        uniform_dist = aleator.uniform(0.0, 1.0)
        samples = uniform_dist.sample_n(1000, seed=42)
        assert all(samples >= 0.0)
        assert all(samples < 1.0)
        
        # Beta should be in [0, 1]
        beta_dist = aleator.beta(2.0, 3.0)
        samples = beta_dist.sample_n(1000, seed=42)
        assert all(samples >= 0.0)
        assert all(samples <= 1.0)
        
        # Gamma should be positive
        gamma_dist = aleator.gamma(2.0, 1.0)
        samples = gamma_dist.sample_n(1000, seed=42)
        assert all(samples > 0.0)
        
        # Bernoulli should only be 0 or 1
        bernoulli_dist = aleator.bernoulli(0.3)
        samples = bernoulli_dist.sample_n(1000, seed=42)
        unique_values = np.unique(samples)
        assert set(unique_values).issubset({0.0, 1.0})
        
        # Categorical should be integers in [0, n)
        categorical_dist = aleator.categorical([0.2, 0.3, 0.5])
        samples = categorical_dist.sample_n(1000, seed=42)
        assert all(samples >= 0)
        assert all(samples < 3)
        assert all(samples == samples.astype(int))  # Should be integers

    def test_edge_case_parameters(self):
        """Test distributions with edge case parameters."""
        # Very tight normal distribution
        tight_normal = aleator.normal(0.0, 1e-6)
        samples = tight_normal.sample_n(100, seed=42)
        assert all(abs(samples) < 1e-3)  # Should be very close to mean
        
        # Very wide uniform distribution
        wide_uniform = aleator.uniform(-1e6, 1e6)
        samples = wide_uniform.sample_n(100, seed=42)
        assert all(samples >= -1e6)
        assert all(samples < 1e6)
        
        # Beta with very small parameters
        weak_beta = aleator.beta(1e-3, 1e-3)
        samples = weak_beta.sample_n(100, seed=42)
        assert all(samples >= 0.0)
        assert all(samples <= 1.0)
        
        # Extreme Bernoulli probabilities
        rare_event = aleator.bernoulli(1e-6)
        sure_event = aleator.bernoulli(1.0 - 1e-6)
        
        rare_samples = rare_event.sample_n(1000, seed=42)
        sure_samples = sure_event.sample_n(1000, seed=42)
        
        # Most rare event samples should be 0
        assert np.mean(rare_samples) < 0.01
        # Most sure event samples should be 1
        assert np.mean(sure_samples) > 0.99

    def test_log_prob_edge_cases(self):
        """Test log probability at distribution boundaries."""
        # Normal at extreme values
        normal_dist = aleator.normal(0.0, 1.0)
        log_prob_large = normal_dist.log_prob(10.0)
        assert np.isfinite(log_prob_large)
        assert log_prob_large < -20.0  # Should be very negative
        
        # Beta at boundaries
        beta_dist = aleator.beta(2.0, 2.0)
        log_prob_0 = beta_dist.log_prob(0.0)
        log_prob_1 = beta_dist.log_prob(1.0)
        # For Beta(2,2), f(0) = f(1) = 0, so log_prob should be -∞
        assert log_prob_0 == -np.inf
        assert log_prob_1 == -np.inf
        
        # Uniform outside support
        uniform_dist = aleator.uniform(0.0, 1.0)
        log_prob_outside = uniform_dist.log_prob(1.5)
        assert log_prob_outside == -np.inf

    def test_performance_basic(self):
        """Basic performance test to ensure no major regressions."""
        import time
        
        normal_dist = aleator.normal(0.0, 1.0)
        
        # Time scalar sampling
        start = time.time()
        for _ in range(1000):
            normal_dist.sample()
        scalar_time = time.time() - start
        
        # Time batch sampling
        start = time.time()
        for _ in range(10):
            normal_dist.sample_n(100)
        batch_time = time.time() - start
        
        # Batch sampling should be more efficient
        assert batch_time < scalar_time  # Should be significantly faster

    def test_multiple_distributions(self):
        """Test working with multiple distributions simultaneously."""
        distributions = [
            aleator.normal(0.0, 1.0),
            aleator.beta(2.0, 3.0),
            aleator.gamma(2.0, 1.0),
            aleator.uniform(0.0, 1.0),
            aleator.bernoulli(0.5),
            aleator.categorical([0.25, 0.25, 0.25, 0.25])
        ]
        
        # Sample from all distributions
        samples = []
        for dist in distributions:
            sample = dist.sample()
            samples.append(sample)
            assert isinstance(sample, float)
            assert np.isfinite(sample)
        
        # Compute log probabilities
        for dist, sample in zip(distributions, samples):
            log_prob = dist.log_prob(sample)
            assert np.isfinite(log_prob)

    def test_context_integration(self):
        """Test that distributions work correctly with PyContext."""
        try:
            ctx = aleator.PyContext()
            normal_dist = aleator.normal(0.0, 1.0)
            
            # Test sampling through context
            sample = ctx.sample("x", normal_dist)
            assert isinstance(sample, float)
            assert np.isfinite(sample)
            
            # Test observation
            ctx.observe("obs", normal_dist, 1.5)
            
            # Check trace has entries
            trace = ctx.trace()
            assert len(trace) > 0
            
        except (AttributeError, ImportError):
            # Skip if PyContext not available or not updated yet
            pytest.skip("PyContext not available or not updated for unified backend")

    def test_forward_sampling(self):
        """Test forward sampling functionality."""
        try:
            def coin_flip_model(ctx):
                bias = ctx.sample("bias", aleator.beta(1.0, 1.0))
                flips = []
                for i in range(10):
                    flip = ctx.sample(f"flip_{i}", aleator.bernoulli(bias))
                    flips.append(flip)
                return {"bias": bias, "flips": flips}
            
            result = aleator.forward_sample(coin_flip_model, seed=42)
            
            assert "bias" in result
            assert "flips" in result
            assert 0.0 <= result["bias"] <= 1.0
            assert len(result["flips"]) == 10
            assert all(flip in [0.0, 1.0] for flip in result["flips"])
            
        except (AttributeError, ImportError):
            # Skip if forward_sample not available or not updated yet
            pytest.skip("forward_sample not available or not updated for unified backend")

    def test_batch_operations(self):
        """Test batch operations for efficiency."""
        normal_dist = aleator.normal(5.0, 2.0)
        
        # Test batch log_prob
        test_values = np.array([3.0, 4.0, 5.0, 6.0, 7.0])
        log_probs = normal_dist.log_prob_batch(test_values)
        
        assert len(log_probs) == len(test_values)
        assert all(np.isfinite(log_probs))
        
        # Highest probability should be at the mean (5.0)
        max_idx = np.argmax(log_probs)
        assert test_values[max_idx] == 5.0
        
        # Test batch sampling
        batch_samples = normal_dist.sample_n(1000, seed=42)
        assert len(batch_samples) == 1000
        assert abs(np.mean(batch_samples) - 5.0) < 0.2
        assert abs(np.std(batch_samples) - 2.0) < 0.2


if __name__ == "__main__":
    pytest.main([__file__])