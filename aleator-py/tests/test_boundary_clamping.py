"""Test to verify sigmoid clamping is working in Python NUTS sampling."""

import numpy as np
import aleator as al
from aleator.lazy_distributions import Beta, Bernoulli
from aleator.recording_context import RecordingContext


def test_extreme_unconstrained_values():
    """Test NUTS behavior with extreme unconstrained values that should trigger sigmoid clamping."""
    
    print("Testing sigmoid clamping with extreme unconstrained values...")
    
    def model(ctx):
        theta = ctx.sample("theta", Beta(2.0, 2.0))
        ctx.observe("y", Bernoulli(theta), [1])

    recording_ctx = RecordingContext()
    model(recording_ctx)
    json_spec = recording_ctx.to_json()
    lazy_program = al.LazyProgram.from_json(json_spec)
    
    # Test manually with extreme unconstrained values
    # These should trigger sigmoid clamping in the compiled version
    extreme_values = [-30.0, -20.0, -10.0, 10.0, 20.0, 30.0]
    
    print("\nTesting compiled gradient computation with extreme values:")
    print("unconstrained | should_clamp | behavior")
    print("-------------|--------------|----------")
    
    nuts = al.NUTS.from_lazy_program(lazy_program)
    
    for x in extreme_values:
        print(f"{x:11.1f} | {'Yes' if abs(x) >= 10 else 'No':>12} | ", end="")
        
        try:
            # Try to sample starting from this extreme position
            # If clamping works, we shouldn't get boundary values
            results = nuts.sample_from_position([x], warmup=5, samples=5)
            theta_samples = np.array([s[0] for s in results.samples])
            
            # Check if we get boundary clustering
            boundary_count = np.sum((theta_samples < 1e-6) | (theta_samples > 1-1e-6))
            
            print(f"Samples: {boundary_count}/5 at boundaries")
            
            if boundary_count == 5:
                print(f"    ⚠️  All samples at boundaries - clamping may not be working")
            elif boundary_count > 0:
                print(f"    ⚠️  Some boundary samples - partial issue")
            else:
                print(f"    ✓ No boundary samples - clamping appears to work")
                
        except Exception as e:
            print(f"Error: {e}")
    
    return


def test_simple_boundary_behavior():
    """Test basic boundary behavior in NUTS sampling."""
    
    print("\n" + "="*60)
    print("Testing basic NUTS boundary behavior")
    print("="*60)
    
    def model(ctx):
        theta = ctx.sample("theta", Beta(2.0, 2.0))
        ctx.observe("y", Bernoulli(theta), [1, 0, 1])

    recording_ctx = RecordingContext()
    model(recording_ctx)
    json_spec = recording_ctx.to_json()
    lazy_program = al.LazyProgram.from_json(json_spec)
    nuts = al.NUTS.from_lazy_program(lazy_program)
    
    # Start from a reasonable position and see what happens
    results = nuts.sample(warmup=20, samples=30)
    theta_samples = np.array([s[0] for s in results.samples])
    
    print(f"Sample statistics:")
    print(f"  Range: [{theta_samples.min():.6f}, {theta_samples.max():.6f}]")
    print(f"  Mean: {theta_samples.mean():.4f}")
    print(f"  Std: {theta_samples.std():.4f}")
    
    # Count boundary samples (very close to 0 or 1)
    boundary_samples = np.sum((theta_samples < 1e-6) | (theta_samples > 1-1e-6))
    near_boundary_samples = np.sum((theta_samples < 0.01) | (theta_samples > 0.99))
    
    print(f"  Exact boundary samples (< 1e-6 or > 1-1e-6): {boundary_samples}/{len(theta_samples)}")
    print(f"  Near boundary samples (< 0.01 or > 0.99): {near_boundary_samples}/{len(theta_samples)}")
    
    if boundary_samples > 0:
        print(f"  ⚠️  Found exact boundary samples - clamping not working")
        print(f"      Boundary values: {theta_samples[(theta_samples < 1e-6) | (theta_samples > 1-1e-6)]}")
    else:
        print(f"  ✓ No exact boundary samples")
    
    if near_boundary_samples == len(theta_samples):
        print(f"  ⚠️  ALL samples near boundaries - severe clustering issue")
    elif near_boundary_samples > len(theta_samples) * 0.5:
        print(f"  ⚠️  Many samples near boundaries - clustering issue")
    else:
        print(f"  ✓ Reasonable distribution of samples")
    
    return theta_samples


if __name__ == "__main__":
    print("Testing sigmoid clamping in Python NUTS sampling...")
    
    # Test 1: Extreme values
    test_extreme_unconstrained_values()
    
    # Test 2: Normal sampling behavior  
    samples = test_simple_boundary_behavior()
    
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print("If sigmoid clamping is working properly:")
    print("  1. No exact boundary samples (0.0 or 1.0)")
    print("  2. Samples should be clamped to [1e-7, 1-1e-7]")
    print("  3. Should see better mixing than previous tests")
    print()
    print("If you still see exact boundary samples, the clamping fix")
    print("may not be applied in the compiled gradient computation.")