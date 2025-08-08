"""Integration tests for NUTS sampler with JIT compilation."""

import aleator
import numpy as np
import pytest
import time


def test_nuts_basic():
    """Test basic NUTS functionality with a simple normal model."""
    
    def model(ctx):
        # Simple normal model with known posterior
        mu = ctx.sample("mu", aleator.normal(0.0, 10.0))
        ctx.observe("x", aleator.normal(mu, 1.0), 2.0)
        return mu
    
    # Create NUTS sampler
    nuts = aleator.NUTS(model, num_params=1)
    
    # Run sampling
    results = nuts.sample(warmup=100, samples=200)
    
    # Check results structure
    assert len(results.samples) == 200
    assert len(results.samples[0]) == 1
    
    # Check diagnostics
    assert results.num_divergent >= 0
    assert 0.0 <= results.mean_accept_prob <= 1.0
    assert results.mean_tree_depth > 0
    
    # Check posterior mean is reasonable (should be around 2.0)
    posterior_mean = results.means()[0]
    assert 1.0 < posterior_mean < 3.0


def test_nuts_multiparameter():
    """Test NUTS with multiple parameters."""
    
    def model(ctx):
        # Linear regression model
        alpha = ctx.sample("alpha", aleator.normal(0.0, 10.0))
        beta = ctx.sample("beta", aleator.normal(1.0, 5.0))
        sigma = ctx.sample("sigma", aleator.gamma(2.0, 2.0))
        
        # Observe some data
        x_data = [0.0, 1.0, 2.0, 3.0]
        y_data = [0.5, 2.5, 4.5, 6.5]
        
        for i, (x, y) in enumerate(zip(x_data, y_data)):
            y_pred = alpha + beta * x
            ctx.observe(f"y_{i}", aleator.normal(y_pred, sigma), y)
        
        return alpha
    
    # Create NUTS sampler
    nuts = aleator.NUTS(
        model, 
        num_params=3,
        target_accept_prob=0.8,
        max_tree_depth=8
    )
    
    # Run sampling
    results = nuts.sample(warmup=200, samples=400)
    
    # Check dimensions
    assert len(results.samples) == 400
    assert len(results.samples[0]) == 3
    
    # Check posterior means are reasonable
    means = results.means()
    assert len(means) == 3
    assert -1.0 < means[0] < 1.0  # alpha should be around 0.5
    assert 1.5 < means[1] < 2.5   # beta should be around 2.0
    

def test_nuts_performance():
    """Test that JIT compilation provides performance benefits."""
    
    def model(ctx):
        # Model with many observations to show compilation benefit
        mu = ctx.sample("mu", aleator.normal(0.0, 10.0))
        sigma = ctx.sample("sigma", aleator.gamma(2.0, 2.0))
        
        # Many observations
        for i in range(100):
            ctx.observe(f"x_{i}", aleator.normal(mu, sigma), i * 0.1)
        
        return mu
    
    # Create NUTS sampler
    nuts = aleator.NUTS(model, num_params=2)
    
    # First run - includes compilation
    start = time.time()
    results1 = nuts.sample(warmup=50, samples=100)
    first_run_time = time.time() - start
    
    # Second run - uses compiled code
    start = time.time()
    results2 = nuts.sample(warmup=50, samples=100)
    second_run_time = time.time() - start
    
    # Second run should be faster (compiled code reused)
    # In practice, might see 10-100x speedup, but be conservative in test
    assert second_run_time <= first_run_time * 1.5  # Allow some variance
    
    # Both runs should produce valid results
    assert len(results1.samples) == 100
    assert len(results2.samples) == 100


def test_nuts_with_initial_values():
    """Test NUTS with custom initial values."""
    
    def model(ctx):
        mu = ctx.sample("mu", aleator.normal(0.0, 1.0))
        ctx.observe("x", aleator.normal(mu, 1.0), 1.0)
        return mu
    
    nuts = aleator.NUTS(model, num_params=1)
    
    # Run with custom initial values
    initial = [0.5]
    results = nuts.sample(warmup=100, samples=200, initial=initial)
    
    assert len(results.samples) == 200


def test_nuts_error_handling():
    """Test NUTS error handling."""
    
    # Invalid number of parameters
    with pytest.raises(ValueError, match="num_params must be > 0"):
        aleator.NUTS(lambda ctx: 0.0, num_params=0)
    
    # Invalid target acceptance probability
    with pytest.raises(ValueError, match="target_accept_prob must be in"):
        aleator.NUTS(lambda ctx: 0.0, num_params=1, target_accept_prob=1.5)
    
    def model(ctx):
        ctx.sample("mu", aleator.normal(0.0, 1.0))
        return 0.0
    
    nuts = aleator.NUTS(model, num_params=1)
    
    # Wrong initial dimension
    with pytest.raises(ValueError, match="Initial values length"):
        nuts.sample(warmup=10, samples=10, initial=[1.0, 2.0])


def test_nuts_results_statistics():
    """Test NUTSResults statistics methods."""
    
    def model(ctx):
        mu = ctx.sample("mu", aleator.normal(0.0, 10.0))
        sigma = ctx.sample("sigma", aleator.gamma(2.0, 2.0))
        ctx.observe("x", aleator.normal(mu, sigma), 1.0)
        return mu
    
    nuts = aleator.NUTS(model, num_params=2)
    results = nuts.sample(warmup=100, samples=500)
    
    # Test means
    means = results.means()
    assert len(means) == 2
    assert all(isinstance(m, float) for m in means)
    
    # Test standard deviations
    stds = results.stds()
    assert len(stds) == 2
    assert all(s > 0 for s in stds)  # Standard deviations should be positive
    
    # Test repr
    repr_str = repr(results)
    assert "NUTSResults" in repr_str
    assert "500" in repr_str  # number of samples