"""
Tests for the unified distribution API.

These tests verify that the new unified API:
1. Works with both backends transparently
2. Automatically selects the right backend
3. Provides a clean, Pythonic interface
"""

import pytest
import numpy as np
import aleator_py as aleator


def test_unified_normal_default_backend():
    """Test unified Normal distribution with default (native) backend."""
    # Create distribution without specifying backend
    dist = aleator.Normal(1.0, 2.0)
    
    assert dist.mean == 1.0
    assert dist.std == 2.0
    assert dist.backend_type == "native"
    assert "Normal(mean=1.0, std=2.0, backend=native)" in repr(dist)
    
    # Sample should return float
    sample = dist.sample(seed=42)
    assert isinstance(sample, float)
    
    # Log prob should return float
    log_prob = dist.log_prob(0.5)
    assert isinstance(log_prob, float)


def test_unified_normal_explicit_native_backend():
    """Test unified Normal with explicit native backend."""
    backend = aleator.NativeBackend()
    dist = aleator.Normal(0.0, 1.0, backend=backend)
    
    assert dist.backend_type == "native"
    
    # Should work the same as default
    sample = dist.sample(seed=42)
    assert isinstance(sample, float)


@pytest.mark.skipif(not aleator.is_burn_backend_available(), reason="Burn backend not available")
def test_unified_normal_explicit_burn_backend():
    """Test unified Normal with explicit burn backend."""
    backend = aleator.BurnBackend()
    dist = aleator.Normal(0.0, 1.0, backend=backend)
    
    assert dist.backend_type == "burn"
    
    # Sample should return AutodiffScalar
    sample = dist.sample(seed=42)
    assert isinstance(sample, aleator.AutodiffScalar)
    
    # Log prob with float should return AutodiffScalar
    log_prob = dist.log_prob(0.5)
    assert isinstance(log_prob, aleator.AutodiffScalar)
    
    # Log prob with AutodiffScalar should work
    x = aleator.AutodiffScalar(0.5, requires_grad=True)
    log_prob2 = dist.log_prob(x)
    assert isinstance(log_prob2, aleator.AutodiffScalar)
    assert log_prob.value() == pytest.approx(log_prob2.value())


@pytest.mark.skipif(not aleator.is_burn_backend_available(), reason="Burn backend not available") 
def test_backend_context_manager():
    """Test backend context manager for automatic selection."""
    # Default is native
    dist1 = aleator.Normal(0.0, 1.0)
    assert dist1.backend_type == "native"
    
    # Use burn backend in context
    with aleator.backend_context("burn"):
        dist2 = aleator.Normal(0.0, 1.0)
        assert dist2.backend_type == "burn"
        
        # Sample returns AutodiffScalar
        sample = dist2.sample()
        assert isinstance(sample, aleator.AutodiffScalar)
    
    # Back to native after context
    dist3 = aleator.Normal(0.0, 1.0)
    assert dist3.backend_type == "native"


def test_backend_context_with_objects():
    """Test backend context with backend objects."""
    native_backend = aleator.NativeBackend()
    
    with aleator.backend_context(native_backend):
        dist = aleator.Normal(0.0, 1.0)
        assert dist.backend_type == "native"


@pytest.mark.skipif(not aleator.is_burn_backend_available(), reason="Burn backend not available")
def test_nested_backend_contexts():
    """Test nested backend contexts."""
    # Start with native
    dist1 = aleator.Normal(0.0, 1.0)
    assert dist1.backend_type == "native"
    
    with aleator.backend_context("burn"):
        dist2 = aleator.Normal(0.0, 1.0)
        assert dist2.backend_type == "burn"
        
        # Nested native context
        with aleator.backend_context("native"):
            dist3 = aleator.Normal(0.0, 1.0)
            assert dist3.backend_type == "native"
        
        # Back to burn
        dist4 = aleator.Normal(0.0, 1.0)
        assert dist4.backend_type == "burn"
    
    # Back to native
    dist5 = aleator.Normal(0.0, 1.0)
    assert dist5.backend_type == "native"


def test_unified_normal_validation():
    """Test parameter validation for unified Normal."""
    # Invalid standard deviation
    with pytest.raises(ValueError, match="Standard deviation must be positive"):
        aleator.Normal(0.0, -1.0)
    
    with pytest.raises(ValueError, match="Standard deviation must be positive"):
        aleator.Normal(0.0, 0.0)


def test_invalid_backend():
    """Test error handling for invalid backends."""
    # Invalid backend string
    with pytest.raises(ValueError, match="Invalid backend string"):
        with aleator.backend_context("invalid"):
            pass
    
    # Invalid backend object
    with pytest.raises(TypeError, match="Invalid backend type"):
        aleator.Normal(0.0, 1.0, backend="not_a_backend")


@pytest.mark.skipif(not aleator.is_burn_backend_available(), reason="Burn backend not available")
def test_gradient_flow_unified():
    """Test gradient flow through unified distributions."""
    # Create distribution with burn backend
    with aleator.backend_context("burn"):
        dist = aleator.Normal(0.0, 1.0)
        
        # Create autodiff scalar
        x = aleator.AutodiffScalar(1.5, requires_grad=True)
        
        # Compute log prob
        log_prob = dist.log_prob(x)
        
        # Compute gradient
        grads = aleator.backward(log_prob, [("x", x)])
        
        # For standard normal, d(log_prob)/dx = -x
        expected_grad = -1.5
        assert grads.get("x") == pytest.approx(expected_grad, rel=1e-5)


def test_factory_function():
    """Test the normal() factory function."""
    # Without backend
    dist1 = aleator.normal(1.0, 2.0)
    assert isinstance(dist1, aleator.Normal)
    assert dist1.mean == 1.0
    assert dist1.std == 2.0
    
    # With backend
    backend = aleator.NativeBackend()
    dist2 = aleator.normal(0.0, 1.0, backend=backend)
    assert dist2.backend_type == "native"


@pytest.mark.skipif(not aleator.is_burn_backend_available(), reason="Burn backend not available")
def test_lazy_backend_initialization():
    """Test that backend is lazily initialized."""
    # Create distribution without using it
    dist = aleator.Normal(0.0, 1.0)
    assert "auto" in repr(dist)  # Backend not yet determined
    
    # First use determines backend
    sample = dist.sample()
    assert isinstance(sample, float)
    assert dist.backend_type == "native"
    assert "native" in repr(dist)


def test_consistency_across_backends():
    """Test that distributions behave consistently across backends."""
    # Create two distributions with same parameters
    native_backend = aleator.NativeBackend()
    dist_native = aleator.Normal(0.0, 1.0, backend=native_backend)
    
    # Sample with same seed
    sample_native = dist_native.sample(seed=42)
    
    # Log prob of same value
    log_prob_native = dist_native.log_prob(0.5)
    
    if aleator.is_burn_backend_available():
        burn_backend = aleator.BurnBackend()
        dist_burn = aleator.Normal(0.0, 1.0, backend=burn_backend)
        
        # Sample with same seed should give same value
        sample_burn = dist_burn.sample(seed=42)
        assert sample_native == pytest.approx(sample_burn.value())
        
        # Log prob should be the same
        log_prob_burn = dist_burn.log_prob(0.5)
        assert log_prob_native == pytest.approx(log_prob_burn.value())


if __name__ == "__main__":
    pytest.main([__file__, "-v"])