"""
Debug the transform logic to understand the Beta distribution issue.
"""

import numpy as np
import aleator as al
from aleator.lazy_distributions import Beta
from aleator.recording_context import RecordingContext


def test_transform_roundtrip():
    """Test that the transform roundtrip is working correctly."""
    
    # Create a simple Beta model to check transforms
    def model(ctx):
        theta = ctx.sample("theta", Beta(2, 2))
    
    recording_ctx = RecordingContext()
    model(recording_ctx)
    
    json_spec = recording_ctx.to_json()
    lazy_program = al.LazyProgram.from_json(json_spec)
    
    print("JSON spec:")
    print(json_spec)
    print(f"\nParam transforms: {lazy_program.param_transforms}")
    
    # Test that we can create NUTS sampler
    nuts = al.NUTS.from_lazy_program(lazy_program)
    print(f"NUTS created with {nuts.num_params} parameters")
    
    # Try sampling with specific initial values to see what happens
    test_values = [0.1, 0.5, 0.9]
    
    for val in test_values:
        print(f"\nTesting initial value: {val}")
        try:
            # Do just a few samples to see the pattern
            results = nuts.sample(warmup=10, samples=5, initial=[val])
            samples = [s[0] for s in results.samples]
            print(f"  Samples: {samples}")
            print(f"  Mean: {np.mean(samples):.4f}")
            print(f"  All same?: {len(set(samples)) == 1}")
            print(f"  All zero?: {all(s == 0.0 for s in samples)}")
            
        except Exception as e:
            print(f"  Error: {e}")


def test_raw_nuts_output():
    """Check what NUTS is actually returning before transform."""
    
    # We need to access the raw unconstrained samples somehow
    # This might require modifying the NUTS sampler to expose them
    print("Need to check raw NUTS output...")


if __name__ == "__main__":
    print("=== Transform Debug Test ===")
    test_transform_roundtrip()
    test_raw_nuts_output()