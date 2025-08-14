"""
Diagnostic test to understand Beta distribution transform issue in NUTS.
"""

import numpy as np
import aleator as al
from aleator.lazy_distributions import Beta, Bernoulli
from aleator.recording_context import RecordingContext


def test_beta_distribution_diagnostics():
    """Diagnose what's happening with Beta distributions."""
    
    def model(ctx):
        theta = ctx.sample("theta", Beta(2, 2))
        # Only sample, no observations first
    
    recording_ctx = RecordingContext()
    model(recording_ctx)
    
    json_spec = recording_ctx.to_json()
    print("JSON spec:", json_spec)
    
    lazy_program = al.LazyProgram.from_json(json_spec)
    print(f"Num params: {lazy_program.num_params}")
    print(f"Param transforms: {lazy_program.param_transforms}")
    
    nuts = al.NUTS.from_lazy_program(lazy_program)
    
    # Test with different initialization values
    init_values = [0.1, 0.5, 0.9]
    
    for init_val in init_values:
        print(f"\nTesting with initial value: {init_val}")
        
        try:
            results = nuts.sample(warmup=100, samples=100, initial=[init_val])
            samples = [s[0] for s in results.samples]
            
            print(f"  Sample range: [{min(samples):.4f}, {max(samples):.4f}]")
            print(f"  Sample mean: {np.mean(samples):.4f}")
            print(f"  Sample std: {np.std(samples):.4f}")
            print(f"  Acceptance rate: {results.mean_accept_prob:.3f}")
            print(f"  Divergences: {results.num_divergent}")
            
        except Exception as e:
            print(f"  Error: {e}")


def test_simple_beta_bernoulli():
    """Test simplest possible Beta-Bernoulli model."""
    
    def model(ctx):
        theta = ctx.sample("theta", Beta(1, 1))  # Uniform prior
        ctx.observe("y", Bernoulli(theta), 1)    # Single success
    
    recording_ctx = RecordingContext()
    model(recording_ctx)
    
    json_spec = recording_ctx.to_json()
    lazy_program = al.LazyProgram.from_json(json_spec)
    nuts = al.NUTS.from_lazy_program(lazy_program)
    
    print("\nSimple Beta(1,1) + single success:")
    print(f"Param transforms: {lazy_program.param_transforms}")
    
    # Analytical posterior: Beta(1+1, 1+0) = Beta(2, 1)
    # Mean should be 2/3 ≈ 0.667
    
    results = nuts.sample(warmup=200, samples=500)
    samples = [s[0] for s in results.samples]
    
    print(f"  Analytical mean: {2.0/3.0:.4f}")
    print(f"  Empirical mean: {np.mean(samples):.4f}")
    print(f"  Range: [{min(samples):.4f}, {max(samples):.4f}]")
    print(f"  Acceptance: {results.mean_accept_prob:.3f}")
    print(f"  Divergences: {results.num_divergent}")


def test_beta_without_observation():
    """Test Beta distribution without any observations (should sample from prior)."""
    
    def model(ctx):
        theta = ctx.sample("theta", Beta(2, 2))
    
    recording_ctx = RecordingContext()
    model(recording_ctx)
    
    json_spec = recording_ctx.to_json()
    lazy_program = al.LazyProgram.from_json(json_spec)
    nuts = al.NUTS.from_lazy_program(lazy_program)
    
    print("\nBeta(2,2) prior only (no observations):")
    
    results = nuts.sample(warmup=100, samples=500)
    samples = [s[0] for s in results.samples]
    
    # Should sample from Beta(2,2) with mean = 0.5
    print(f"  Prior mean: 0.5000")
    print(f"  Empirical mean: {np.mean(samples):.4f}")
    print(f"  Range: [{min(samples):.4f}, {max(samples):.4f}]")
    print(f"  Acceptance: {results.mean_accept_prob:.3f}")


if __name__ == "__main__":
    print("=== Beta Distribution Diagnostics ===")
    
    try:
        test_beta_distribution_diagnostics()
    except Exception as e:
        print(f"Basic test failed: {e}")
    
    try:
        test_simple_beta_bernoulli()
    except Exception as e:
        print(f"Simple model failed: {e}")
        
    try:
        test_beta_without_observation()
    except Exception as e:
        print(f"Prior-only test failed: {e}")