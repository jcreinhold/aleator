"""
Tests for Beta distribution with automatic backend selection.

These tests verify that the Beta distribution:
1. Works with both backends transparently
2. Automatically selects the right backend
3. Provides a clean, Pythonic interface
"""

import pytest
import aleator_py as aleator


def test_beta_default_backend():
    """Test Beta distribution with default (native) backend."""
    # Create distribution without specifying backend
    dist = aleator.Beta(2.0, 5.0)
    
    assert dist.alpha == 2.0
    assert dist.beta == 5.0
    assert dist.backend_type == "native"
    assert "Beta(alpha=2.0, beta=5.0, backend=native)" in repr(dist)
    
    # Sample should return float
    sample = dist.sample(seed=42)
    assert isinstance(sample, float)
    assert 0.0 <= sample <= 1.0
    
    # Log prob should return float
    log_prob = dist.log_prob(0.5)
    assert isinstance(log_prob, float)
    
    # Out of bounds values should return -inf
    assert dist.log_prob(-0.1) == float('-inf')
    assert dist.log_prob(1.1) == float('-inf')


def test_beta_explicit_native_backend():
    """Test Beta with explicit native backend."""
    backend = aleator.NativeBackend()
    dist = aleator.Beta(1.0, 1.0, backend=backend)
    
    assert dist.backend_type == "native"
    
    # Should work the same as default
    sample = dist.sample(seed=42)
    assert isinstance(sample, float)
    assert 0.0 <= sample <= 1.0


@pytest.mark.skipif(not aleator.is_burn_backend_available(), reason="Burn backend not available")
def test_beta_explicit_burn_backend():
    """Test Beta with explicit burn backend."""
    backend = aleator.BurnBackend()
    dist = aleator.Beta(2.0, 3.0, backend=backend)
    
    assert dist.backend_type == "burn"
    
    # Sample should return AutodiffScalar
    sample = dist.sample(seed=42)
    assert isinstance(sample, aleator.AutodiffScalar)
    assert 0.0 <= sample.value() <= 1.0
    
    # Log prob with float should return AutodiffScalar
    log_prob = dist.log_prob(0.5)
    assert isinstance(log_prob, aleator.AutodiffScalar)
    
    # Log prob with AutodiffScalar should work
    x = aleator.AutodiffScalar(0.3, requires_grad=True)
    log_prob2 = dist.log_prob(x)
    assert isinstance(log_prob2, aleator.AutodiffScalar)
    
    # Out of bounds values should return -inf
    log_prob_low = dist.log_prob(-0.1)
    assert log_prob_low.value() == float('-inf')
    log_prob_high = dist.log_prob(1.1)
    assert log_prob_high.value() == float('-inf')


@pytest.mark.skipif(not aleator.is_burn_backend_available(), reason="Burn backend not available") 
def test_beta_backend_context():
    """Test backend context manager for automatic selection."""
    # Default is native
    dist1 = aleator.Beta(1.0, 1.0)
    assert dist1.backend_type == "native"
    
    # Use burn backend in context
    with aleator.backend_context("burn"):
        dist2 = aleator.Beta(2.0, 3.0)
        assert dist2.backend_type == "burn"
        
        # Sample returns AutodiffScalar
        sample = dist2.sample()
        assert isinstance(sample, aleator.AutodiffScalar)
    
    # Back to native after context
    dist3 = aleator.Beta(3.0, 4.0)
    assert dist3.backend_type == "native"


def test_beta_validation():
    """Test parameter validation for Beta distribution."""
    # Invalid alpha
    with pytest.raises(ValueError, match="Alpha and beta must be positive"):
        aleator.Beta(-1.0, 2.0)
    
    with pytest.raises(ValueError, match="Alpha and beta must be positive"):
        aleator.Beta(0.0, 2.0)
    
    # Invalid beta
    with pytest.raises(ValueError, match="Alpha and beta must be positive"):
        aleator.Beta(2.0, -1.0)
    
    with pytest.raises(ValueError, match="Alpha and beta must be positive"):
        aleator.Beta(2.0, 0.0)


def test_beta_factory_function():
    """Test the beta factory function."""
    # Without backend (uses default)
    dist1 = aleator.beta(2.0, 5.0)
    assert isinstance(dist1, aleator.Beta)
    assert dist1.alpha == 2.0
    assert dist1.beta == 5.0
    
    # With backend
    backend = aleator.NativeBackend()
    dist2 = aleator.beta(1.0, 1.0, backend=backend)
    assert dist2.backend_type == "native"


@pytest.mark.skipif(not aleator.is_burn_backend_available(), reason="Burn backend not available")
def test_beta_gradient_flow():
    """Test gradient flow through Beta distribution with burn backend."""
    # Create distribution with burn backend
    with aleator.backend_context("burn"):
        dist = aleator.Beta(2.0, 5.0)
        
        # Create autodiff scalar
        x = aleator.AutodiffScalar(0.3, requires_grad=True)
        
        # Compute log prob
        log_prob = dist.log_prob(x)
        
        # Compute gradient
        grads = aleator.backward(log_prob, [("x", x)])
        
        # For Beta(2, 5), d(log_prob)/dx at x=0.3 should be positive
        # since the mode is at (2-1)/(2+5-2) = 0.2
        assert grads.get("x") > 0


def test_beta_consistency_across_backends():
    """Test that Beta distributions behave consistently across backends."""
    # Create two distributions with same parameters
    native_backend = aleator.NativeBackend()
    dist_native = aleator.Beta(2.0, 5.0, backend=native_backend)
    
    # Sample with same seed
    sample_native = dist_native.sample(seed=42)
    
    # Log prob of same value
    log_prob_native = dist_native.log_prob(0.3)
    
    if aleator.is_burn_backend_available():
        burn_backend = aleator.BurnBackend()
        dist_burn = aleator.Beta(2.0, 5.0, backend=burn_backend)
        
        # Sample with same seed should give same value
        sample_burn = dist_burn.sample(seed=42)
        assert sample_native == pytest.approx(sample_burn.value())
        
        # Log prob should be the same
        log_prob_burn = dist_burn.log_prob(0.3)
        assert log_prob_native == pytest.approx(log_prob_burn.value())


if __name__ == "__main__":
    pytest.main([__file__, "-v"])