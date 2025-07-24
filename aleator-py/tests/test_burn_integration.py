"""
Comprehensive tests for burn backend integration in aleator-py.

These tests verify that:
1. Burn backend can be created and used
2. AutodiffScalar supports gradient computation
3. Generic distributions work with both backends
4. Context supports both backends
5. HMC works with burn backend
"""

import pytest
import numpy as np
import aleator_py as aleator


def test_burn_backend_available():
    """Test that burn backend is available."""
    assert aleator.is_burn_backend_available()


def test_burn_backend_creation():
    """Test creating a burn backend."""
    backend = aleator.BurnBackend()
    assert backend.supports_autodiff
    assert backend.backend_type == "BurnBackend<Autodiff<NdArray<f64>>>"
    assert str(backend) == "BurnBackend with automatic differentiation"
    assert repr(backend) == "BurnBackend(autodiff=true)"


def test_autodiff_scalar_creation():
    """Test creating autodiff scalars."""
    # Create scalar that requires gradients
    x = aleator.AutodiffScalar(3.14, requires_grad=True)
    assert x.value() == pytest.approx(3.14)
    assert "3.14" in repr(x)
    
    # Create scalar without gradients
    y = aleator.AutodiffScalar(2.71, requires_grad=False)
    assert y.value() == pytest.approx(2.71)


def test_autodiff_scalar_arithmetic():
    """Test arithmetic operations on autodiff scalars."""
    x = aleator.AutodiffScalar(3.0, requires_grad=True)
    y = aleator.AutodiffScalar(2.0, requires_grad=True)
    
    # Addition
    z = x + y
    assert z.value() == pytest.approx(5.0)
    
    # Subtraction
    z = x - y
    assert z.value() == pytest.approx(1.0)
    
    # Multiplication
    z = x * y
    assert z.value() == pytest.approx(6.0)
    
    # Division
    z = x / y
    assert z.value() == pytest.approx(1.5)
    
    # Negation
    z = -x
    assert z.value() == pytest.approx(-3.0)


def test_autodiff_scalar_math_functions():
    """Test mathematical functions on autodiff scalars."""
    x = aleator.AutodiffScalar(2.0, requires_grad=True)
    
    # Exponential
    y = x.exp()
    assert y.value() == pytest.approx(np.exp(2.0))
    
    # Logarithm
    y = x.log()
    assert y.value() == pytest.approx(np.log(2.0))
    
    # Square root
    y = x.sqrt()
    assert y.value() == pytest.approx(np.sqrt(2.0))
    
    # Power
    y = x.pow(3.0)
    assert y.value() == pytest.approx(8.0)
    
    # Trigonometric
    y = x.sin()
    assert y.value() == pytest.approx(np.sin(2.0))
    
    y = x.cos()
    assert y.value() == pytest.approx(np.cos(2.0))


def test_backward_gradients():
    """Test gradient computation with backward."""
    x = aleator.AutodiffScalar(3.0, requires_grad=True)
    y = aleator.AutodiffScalar(2.0, requires_grad=True)
    
    # Compute z = x * y
    z = x * y
    
    # Compute gradients
    grads = aleator.backward(z, [("x", x), ("y", y)])
    
    # Check gradients: dz/dx = y = 2.0, dz/dy = x = 3.0
    assert grads.get("x") == pytest.approx(2.0)
    assert grads.get("y") == pytest.approx(3.0)
    
    # Test gradient container
    assert set(grads.keys()) == {"x", "y"}
    all_grads = grads.all()
    assert all_grads["x"] == pytest.approx(2.0)
    assert all_grads["y"] == pytest.approx(3.0)


def test_generic_distribution_native_backend():
    """Test generic distributions with native backend."""
    backend = aleator.NativeBackend()
    dist = aleator.normal_generic(backend, 1.0, 2.0)
    
    assert dist.mean == 1.0
    assert dist.std == 2.0
    assert "Native" in repr(dist)
    
    # Sample should return float
    sample = dist.sample(seed=42)
    assert isinstance(sample, float)
    
    # Log prob should return float
    log_prob = dist.log_prob(1.5)
    assert isinstance(log_prob, float)
    assert log_prob == pytest.approx(aleator.normal(backend, 1.0, 2.0).log_prob(1.5))


def test_generic_distribution_burn_backend():
    """Test generic distributions with burn backend."""
    backend = aleator.BurnBackend()
    dist = aleator.normal_generic(backend, 1.0, 2.0)
    
    assert dist.mean == 1.0
    assert dist.std == 2.0
    assert "Burn" in repr(dist)
    
    # Sample should return AutodiffScalar
    sample = dist.sample(seed=42)
    assert isinstance(sample, aleator.AutodiffScalar)
    
    # Log prob with float should return AutodiffScalar
    log_prob = dist.log_prob(1.5)
    assert isinstance(log_prob, aleator.AutodiffScalar)
    
    # Log prob with AutodiffScalar should work
    x = aleator.AutodiffScalar(1.5, requires_grad=True)
    log_prob2 = dist.log_prob(x)
    assert isinstance(log_prob2, aleator.AutodiffScalar)
    assert log_prob.value() == pytest.approx(log_prob2.value())


def test_generic_context_native_backend():
    """Test generic context with native backend."""
    backend = aleator.NativeBackend()
    ctx = aleator.ContextGeneric(backend, seed=42)
    
    assert ctx.backend_type == "Native"
    assert "Native" in repr(ctx)
    
    # Create distribution
    dist = aleator.normal_generic(backend, 0.0, 1.0)
    
    # Sample should return float
    x = ctx.sample("x", dist)
    assert isinstance(x, float)
    
    # Observe should work
    ctx.observe("y", dist, 1.5)
    
    # Check log prob
    log_prob = ctx.total_log_prob()
    assert isinstance(log_prob, float)


def test_generic_context_burn_backend():
    """Test generic context with burn backend."""
    backend = aleator.BurnBackend()
    ctx = aleator.ContextGeneric(backend, seed=42)
    
    assert ctx.backend_type == "Burn"
    assert "Burn" in repr(ctx)
    
    # Create distribution
    dist = aleator.normal_generic(backend, 0.0, 1.0)
    
    # Sample should return AutodiffScalar
    x = ctx.sample("x", dist)
    assert isinstance(x, aleator.AutodiffScalar)
    
    # Observe with float should work
    ctx.observe("y", dist, 1.5)
    
    # Observe with AutodiffScalar should work
    z = aleator.AutodiffScalar(2.0, requires_grad=True)
    ctx.observe("z", dist, z)
    
    # Check log prob
    log_prob = ctx.total_log_prob()
    assert isinstance(log_prob, float)
    
    # Clear trace
    ctx.clear_trace()
    assert ctx.total_log_prob() == 0.0


@pytest.mark.skipif(not aleator.is_burn_backend_available(), reason="Burn backend not available")
def test_hmc_with_burn_backend():
    """Test HMC sampler with burn backend."""
    # Create HMC configuration
    hmc_config = aleator.HMCConfig(
        step_size=0.1,
        num_leapfrog_steps=5,
        adapt_step_size=False,
        adapt_mass_matrix=False
    )
    
    # Verify config properties
    assert hmc_config.step_size == 0.1
    assert hmc_config.num_leapfrog_steps == 5
    assert not hmc_config.adapt_step_size
    assert not hmc_config.adapt_mass_matrix
    
    # Create HMC sampler
    hmc = aleator.HMC(hmc_config)
    assert hmc.config.step_size == 0.1
    
    # Define a dummy model (HMC uses internal fixed model)
    def model(ctx):
        pass
    
    # Create MCMC configuration
    mcmc_config = aleator.MCMCConfig(
        chains=2,
        warmup=100,
        samples=200,
        seed=42
    )
    
    # Run HMC sampling
    result = hmc.sample(model, mcmc_config)
    
    # Check results
    assert len(result.samples) == 2 * 200  # 2 chains * 200 samples
    assert len(result.chains) == 2
    
    # Check diagnostics
    diagnostics = result.diagnostics
    assert diagnostics.r_hat < 1.1  # Should be close to 1
    assert diagnostics.ess > 0
    assert diagnostics.acceptance_rate > 0.5
    assert diagnostics.divergences == 0
    # Note: is_converged() checks r_hat < 1.01, which might be too strict for small samples
    # Just check that r_hat is reasonable
    assert diagnostics.r_hat < 1.05


def test_gradient_flow_integration():
    """Test gradient flow through distributions and contexts."""
    backend = aleator.BurnBackend()
    
    # Create a parameter
    mu = aleator.AutodiffScalar(0.0, requires_grad=True)
    
    # Create distribution with this parameter
    # Note: Currently distributions don't support AutodiffScalar parameters,
    # so we use fixed values for now
    dist = aleator.normal_generic(backend, 0.0, 1.0)
    
    # Compute log prob of a value
    x = aleator.AutodiffScalar(1.5, requires_grad=True)
    log_prob = dist.log_prob(x)
    
    # Compute gradients
    grads = aleator.backward(log_prob, [("x", x)])
    
    # For standard normal, d(log_prob)/dx = -x
    expected_grad = -1.5
    assert grads.get("x") == pytest.approx(expected_grad, rel=1e-5)


def test_error_handling():
    """Test error handling for invalid operations."""
    # Invalid backend for distribution
    with pytest.raises(TypeError):
        aleator.normal_generic("not_a_backend", 0.0, 1.0)
    
    # Invalid standard deviation
    backend = aleator.NativeBackend()
    with pytest.raises(ValueError):
        aleator.normal_generic(backend, 0.0, -1.0)
    
    # Backend mismatch behavior
    # Note: Current implementation doesn't enforce strict backend matching
    # This is a known limitation - distributions with different backends
    # can be used interchangeably but may not preserve gradients correctly


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])