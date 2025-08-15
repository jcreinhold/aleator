"""Debug constraint transforms to understand boundary clustering."""

import numpy as np
import aleator as al
from aleator.lazy_distributions import Beta, Normal, Bernoulli
from aleator.recording_context import RecordingContext

def test_constraint_mapping():
    """Test if constraint transforms are mapping values correctly."""
    print("=" * 70)
    print("DEBUGGING CONSTRAINT TRANSFORMS")
    print("=" * 70)
    
    def model(ctx):
        theta = ctx.sample("theta", Beta(2.0, 2.0))
        ctx.observe("y", Bernoulli(theta), [1, 0, 1])
    
    recording_ctx = RecordingContext()
    model(recording_ctx)
    json_spec = recording_ctx.to_json()
    lazy_program = al.LazyProgram.from_json(json_spec)
    
    # Test with very conservative settings to minimize issues
    config = al.NUTSConfig(
        target_accept_prob=0.65,  # Lower than usual
        max_tree_depth=4,         # Smaller trees
        adapt_steps=200,          # More adaptation
    )
    nuts = al.NUTS.from_lazy_program(lazy_program, config)
    
    # Run multiple short chains to see variation
    print("\nRunning multiple short chains:")
    print("Chain | First sample | Last sample  | Range     | Variation")
    print("------|--------------|--------------|-----------|----------")
    
    all_samples = []
    
    for chain_id in range(5):
        results = nuts.sample(warmup=100, samples=20)
        samples = np.array([s[0] for s in results.samples])
        
        first_sample = samples[0] 
        last_sample = samples[-1]
        sample_range = samples.max() - samples.min()
        variation = "STUCK" if sample_range < 1e-6 else "MOVING"
        
        print(f"{chain_id:5d} | {first_sample:12.8f} | {last_sample:12.8f} | {sample_range:9.6f} | {variation}")
        
        all_samples.extend(samples)
    
    all_samples = np.array(all_samples)
    
    print(f"\nOverall Analysis:")
    print(f"  All samples: {len(all_samples)}")
    print(f"  Unique values: {len(np.unique(all_samples))}")
    print(f"  Global range: [{all_samples.min():.8f}, {all_samples.max():.8f}]")
    print(f"  Global variance: {np.var(all_samples):.2e}")
    print(f"  Mean: {np.mean(all_samples):.6f} (expected ~0.643)")
    
    # Check for boundary clustering
    near_zero = np.sum(all_samples < 0.01)
    near_one = np.sum(all_samples > 0.99)
    
    print(f"\nBoundary Clustering Analysis:")
    print(f"  Samples < 0.01: {near_zero}/{len(all_samples)} ({100*near_zero/len(all_samples):.1f}%)")
    print(f"  Samples > 0.99: {near_one}/{len(all_samples)} ({100*near_one/len(all_samples):.1f}%)")
    
    if near_zero + near_one > 0.8 * len(all_samples):
        print("  ⚠️  SEVERE BOUNDARY CLUSTERING DETECTED")
    elif near_zero + near_one > 0.5 * len(all_samples):
        print("  ⚠️  MODERATE BOUNDARY CLUSTERING DETECTED")
    else:
        print("  ✓ No significant boundary clustering")

def test_normal_distribution():
    """Test Normal distribution to see if the issue is specific to Beta."""
    print("\n" + "=" * 70)
    print("TESTING NORMAL DISTRIBUTION (NO CONSTRAINTS)")
    print("=" * 70)
    
    def model(ctx):
        mu = ctx.sample("mu", Normal(0.0, 1.0))
        ctx.observe("y", Normal(mu, 1.0), [1.0, 0.8, 1.2])
    
    recording_ctx = RecordingContext()
    model(recording_ctx)
    json_spec = recording_ctx.to_json()
    lazy_program = al.LazyProgram.from_json(json_spec)
    
    nuts = al.NUTS.from_lazy_program(lazy_program)
    
    results = nuts.sample(warmup=100, samples=50)
    samples = np.array([s[0] for s in results.samples])
    
    print(f"Normal distribution results:")
    print(f"  Range: [{samples.min():.6f}, {samples.max():.6f}]")
    print(f"  Mean: {samples.mean():.6f} (expected ~1.0)")
    print(f"  Std: {samples.std():.6f}")
    print(f"  Unique values: {len(np.unique(samples))}/{len(samples)}")
    
    if len(np.unique(samples)) == 1:
        print("  ⚠️  ALL SAMPLES IDENTICAL - Problem affects Normal too!")
    elif len(np.unique(samples)) < 0.8 * len(samples):
        print("  ⚠️  HIGH REPETITION - Still problematic")
    else:
        print("  ✓ Good variation in Normal samples")

def test_step_size_investigation():
    """Investigate if step sizes are the issue."""
    print("\n" + "=" * 70) 
    print("STEP SIZE INVESTIGATION")
    print("=" * 70)
    
    def model(ctx):
        theta = ctx.sample("theta", Beta(2.0, 2.0))
        ctx.observe("y", Bernoulli(theta), [1])
    
    recording_ctx = RecordingContext()
    model(recording_ctx)
    json_spec = recording_ctx.to_json()
    lazy_program = al.LazyProgram.from_json(json_spec)
    
    # Test different step size configurations
    target_accepts = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    
    print("Target Accept | Sample Range | Variation | Notes")
    print("--------------|--------------|-----------|------")
    
    for target_accept in target_accepts:
        config = al.NUTSConfig(
            target_accept_prob=target_accept,
            max_tree_depth=3,
            adapt_steps=50,
        )
        nuts = al.NUTS.from_lazy_program(lazy_program, config)
        
        results = nuts.sample(warmup=50, samples=10)
        samples = np.array([s[0] for s in results.samples])
        
        sample_range = samples.max() - samples.min()
        variation = "STUCK" if sample_range < 1e-6 else "MOVING"
        
        notes = ""
        if len(np.unique(samples)) == 1:
            notes = "All identical"
        elif sample_range > 0.1:
            notes = "Good range"
        
        print(f"{target_accept:12.2f} | {sample_range:12.8f} | {variation:9s} | {notes}")

if __name__ == "__main__":
    test_constraint_mapping()
    test_normal_distribution()  
    test_step_size_investigation()