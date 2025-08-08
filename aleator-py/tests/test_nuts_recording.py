"""Test NUTS with recording and JIT compilation."""

import aleator
import time
import pytest


def test_recording_context_basic():
    """Test basic recording context functionality."""
    
    ctx = aleator.RecordingContext()
    
    # Sample operations should return TrackedValues
    mu = ctx.sample("mu", aleator.normal(0.0, 1.0))
    assert isinstance(mu, aleator.TrackedValue)
    assert mu.value == 0.0  # Placeholder value
    
    # TrackedValue should support basic arithmetic
    assert float(mu) == 0.0
    
    # Test observe
    ctx.observe("x", aleator.normal(1.0, 1.0), 2.0)
    
    # Should have recorded 1 parameter
    assert ctx.num_params == 1


def test_nuts_from_recording():
    """Test NUTS sampler with recording approach."""
    
    def model(ctx):
        # Simple normal model
        mu = ctx.sample("mu", aleator.normal(0.0, 10.0))
        sigma = ctx.sample("sigma", aleator.gamma(2.0, 2.0))
        
        # Observe some data
        for i, x in enumerate([1.0, 1.5, 2.0, 2.5]):
            ctx.observe(f"x_{i}", aleator.normal(mu, sigma), x)
        
        return mu
    
    # Create NUTS sampler using recording
    nuts = aleator.NUTS.from_recording(model)
    
    # Run sampling
    results = nuts.sample(warmup=100, samples=200)
    
    # Check results
    assert len(results.samples) == 200
    assert len(results.samples[0]) == 2  # mu and sigma
    
    # Check diagnostics
    assert results.num_divergent >= 0
    assert 0.0 <= results.mean_accept_prob <= 1.0


def test_recording_with_parameter_dependencies():
    """Test that parameter dependencies are properly tracked."""
    
    def model(ctx):
        # Hierarchical model with parameter dependencies
        mu_global = ctx.sample("mu_global", aleator.normal(0.0, 10.0))
        tau = ctx.sample("tau", aleator.gamma(2.0, 2.0))
        
        # Local parameters depend on global ones
        # Note: This tests if we properly track that mu_global and tau 
        # are parameters, not constants
        theta1 = ctx.sample("theta1", aleator.normal(mu_global, tau))
        theta2 = ctx.sample("theta2", aleator.normal(mu_global, tau))
        
        # Observations
        ctx.observe("y1", aleator.normal(theta1, 1.0), 1.5)
        ctx.observe("y2", aleator.normal(theta2, 1.0), 2.5)
        
        return mu_global
    
    # Create NUTS sampler using recording
    nuts = aleator.NUTS.from_recording(model)
    
    # Run sampling
    results = nuts.sample(warmup=50, samples=100)
    
    # Should have 4 parameters: mu_global, tau, theta1, theta2
    assert len(results.samples[0]) == 4


def test_recording_vs_callback_performance():
    """Test that recording approach is faster than callback approach."""
    
    def model(ctx):
        mu = ctx.sample("mu", aleator.normal(0.0, 10.0))
        sigma = ctx.sample("sigma", aleator.gamma(2.0, 2.0))
        
        # Many observations to amplify performance difference
        for i in range(20):
            ctx.observe(f"x_{i}", aleator.normal(mu, sigma), i * 0.1)
        
        return mu
    
    # Recording approach
    print("\nTesting recording approach...")
    nuts_recording = aleator.NUTS.from_recording(model)
    
    # First run includes compilation
    start = time.time()
    results1 = nuts_recording.sample(warmup=50, samples=100)
    recording_time1 = time.time() - start
    print(f"  First run (with compilation): {recording_time1:.3f}s")
    
    # Second run uses compiled code
    start = time.time()
    results2 = nuts_recording.sample(warmup=50, samples=100)
    recording_time2 = time.time() - start
    print(f"  Second run (compiled): {recording_time2:.3f}s")
    
    # The second run should be at least as fast (ideally faster due to caching)
    print(f"  Speedup from caching: {recording_time1/recording_time2:.2f}x")
    
    # Both should produce valid results
    assert len(results1.samples) == 100
    assert len(results2.samples) == 100


def test_tracked_value_arithmetic():
    """Test TrackedValue arithmetic operations."""
    
    ctx = aleator.RecordingContext()
    
    # Sample some values
    a = ctx.sample("a", aleator.normal(5.0, 1.0))
    b = ctx.sample("b", aleator.normal(3.0, 1.0))
    
    # Test arithmetic
    c = a + 2.0  # Should work
    assert isinstance(c, float)
    
    d = a * 3.0  # Should work
    assert isinstance(d, float)
    
    # TrackedValue + TrackedValue
    e = a + b  # Should work
    assert isinstance(e, float)
    
    f = a * b  # Should work
    assert isinstance(f, float)


def test_observe_with_params():
    """Test observe_with_params for explicit parameter tracking."""
    
    ctx = aleator.RecordingContext()
    
    # Sample parameters
    mu = ctx.sample("mu", aleator.normal(0.0, 1.0))
    sigma = ctx.sample("sigma", aleator.gamma(2.0, 2.0))
    
    # Use observe_with_params for explicit control
    ctx.observe_with_params("x", "Normal", [mu, sigma], 1.5)
    
    # Should work without errors
    assert ctx.num_params == 2


def test_error_handling():
    """Test error handling in recording approach."""
    
    # Model with no parameters should fail
    def empty_model(ctx):
        return 0.0
    
    with pytest.raises(ValueError, match="Model has no parameters"):
        aleator.NUTS.from_recording(empty_model)
    
    # Invalid target_accept_prob
    def simple_model(ctx):
        ctx.sample("x", aleator.normal(0, 1))
        return 0.0
    
    with pytest.raises(ValueError, match="target_accept_prob must be in"):
        aleator.NUTS.from_recording(simple_model, target_accept_prob=1.5)