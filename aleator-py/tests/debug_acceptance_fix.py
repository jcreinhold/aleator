"""Debug the acceptance probability fix to understand why sampling stopped working."""

import numpy as np
import aleator as al
from aleator.lazy_distributions import Beta, Bernoulli
from aleator.recording_context import RecordingContext


def debug_acceptance_calculation():
    """Debug what went wrong with the acceptance probability fix."""
    
    print("DEBUGGING ACCEPTANCE PROBABILITY FIX")
    print("=" * 60)
    
    def model(ctx):
        theta = ctx.sample("theta", Beta(2.0, 2.0))
        ctx.observe("y", Bernoulli(theta), [1, 0, 1])

    recording_ctx = RecordingContext()
    model(recording_ctx)
    json_spec = recording_ctx.to_json()
    lazy_program = al.LazyProgram.from_json(json_spec)
    
    # Test with different configurations
    configs = [
        (0.7, "Working config"),
        (0.8, "Previously broken config"),
    ]
    
    for target_accept, description in configs:
        print(f"\nTesting {description} (target_accept={target_accept})")
        print("-" * 40)
        
        config = al.NUTSConfig(
            target_accept_prob=target_accept,
            max_tree_depth=6,  # Smaller for debugging
            adapt_steps=20,
        )
        nuts = al.NUTS.from_lazy_program(lazy_program, config)
        
        try:
            # Very short run to see what's happening
            results = nuts.sample(warmup=10, samples=5)
            samples = np.array([s[0] for s in results.samples])
            
            print(f"Samples: {samples}")
            print(f"Range: [{samples.min():.6f}, {samples.max():.6f}]")
            print(f"All identical: {len(np.unique(samples)) == 1}")
            print(f"Mean accept prob: {getattr(results, 'mean_accept_prob', 'N/A')}")
            print(f"Divergent: {getattr(results, 'num_divergent', 'N/A')}")
            
            if len(np.unique(samples)) == 1:
                print("⚠️  CRITICAL: All samples identical - sampler completely stuck!")
            
        except Exception as e:
            print(f"ERROR: {e}")
    
    print("\n" + "=" * 60)
    print("ANALYSIS")
    print("=" * 60)
    print("If all samples are identical, the issue is likely:")
    print("1. Acceptance probability always 0 (all proposals rejected)")
    print("2. Acceptance probability calculation returns wrong values")  
    print("3. Tree building logic is broken")
    print("4. Step size becomes 0 or invalid")


def test_simple_single_step():
    """Test a single NUTS step to isolate the issue."""
    
    print("\n" + "=" * 60) 
    print("SINGLE STEP DEBUG")
    print("=" * 60)
    
    def model(ctx):
        theta = ctx.sample("theta", Beta(2.0, 2.0))
        ctx.observe("y", Bernoulli(theta), [1])

    recording_ctx = RecordingContext()
    model(recording_ctx)
    json_spec = recording_ctx.to_json()
    lazy_program = al.LazyProgram.from_json(json_spec)
    
    config = al.NUTSConfig(
        target_accept_prob=0.8,
        max_tree_depth=1,  # Minimal tree depth
        adapt_steps=5,     # Minimal adaptation
    )
    nuts = al.NUTS.from_lazy_program(lazy_program, config)
    
    print("Testing minimal NUTS configuration...")
    try:
        results = nuts.sample(warmup=2, samples=2)
        samples = np.array([s[0] for s in results.samples])
        
        print(f"Minimal samples: {samples}")
        print(f"Unique values: {len(np.unique(samples))}")
        
        if len(np.unique(samples)) == 1:
            print("⚠️  Even minimal config shows stagnation")
            print("   This confirms the acceptance calculation fix broke something fundamental")
        else:
            print("✓ Minimal config works - issue may be with deeper trees or adaptation")
            
    except Exception as e:
        print(f"ERROR even with minimal config: {e}")
        print("This suggests a very fundamental break in the acceptance calculation")


if __name__ == "__main__":
    debug_acceptance_calculation()
    test_simple_single_step()