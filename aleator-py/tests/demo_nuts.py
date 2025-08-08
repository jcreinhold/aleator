"""Simple demonstration of NUTS with JIT compilation."""

import aleator
import numpy as np


def main():
    """Demonstrate NUTS sampling with automatic differentiation."""
    
    print("NUTS Sampling with JIT Compilation Demo")
    print("=" * 50)
    
    # Define a simple Bayesian model
    def coin_flip_model(ctx):
        """Bayesian coin flip model."""
        # Prior: uniform belief about coin fairness
        theta = ctx.sample("theta", aleator.beta(1.0, 1.0))
        
        # Observed data: 7 heads out of 10 flips
        flips = [1, 1, 0, 1, 1, 0, 1, 1, 0, 1]  # 1=heads, 0=tails
        
        for i, outcome in enumerate(flips):
            ctx.observe(f"flip_{i}", aleator.bernoulli(theta), float(outcome))
        
        return theta
    
    # Create NUTS sampler
    print("\nCreating NUTS sampler...")
    nuts = aleator.NUTS(
        coin_flip_model, 
        num_params=1,  # Just one parameter: theta
        target_accept_prob=0.8,
        max_tree_depth=5
    )
    
    # Run sampling
    print("Running NUTS sampling...")
    print("  - First execution traces the model")
    print("  - Model is compiled to native code")
    print("  - All subsequent iterations use compiled code")
    print()
    
    results = nuts.sample(
        warmup=500,   # Warmup iterations for adaptation
        samples=1000  # Actual samples to collect
    )
    
    # Analyze results
    print(f"Sampling complete!")
    print(f"  - Collected {len(results.samples)} samples")
    print(f"  - Divergent transitions: {results.num_divergent}")
    print(f"  - Mean acceptance probability: {results.mean_accept_prob:.3f}")
    print(f"  - Mean tree depth: {results.mean_tree_depth:.2f}")
    
    # Extract posterior samples for theta
    theta_samples = [s[0] for s in results.samples]
    
    print(f"\nPosterior statistics for theta (coin fairness):")
    print(f"  - Mean: {np.mean(theta_samples):.3f}")
    print(f"  - Std: {np.std(theta_samples):.3f}")
    print(f"  - 95% CI: [{np.percentile(theta_samples, 2.5):.3f}, {np.percentile(theta_samples, 97.5):.3f}]")
    
    print("\nExpected: theta ≈ 0.7 (7 heads out of 10 flips)")
    
    # Demonstrate compilation caching
    print("\n" + "=" * 50)
    print("Demonstrating compilation caching:")
    print("\nRunning again with same model (uses cached compilation)...")
    
    import time
    start = time.time()
    results2 = nuts.sample(warmup=100, samples=200)
    elapsed = time.time() - start
    
    print(f"  - Time for 300 iterations: {elapsed:.3f}s")
    print(f"  - Iterations per second: {300/elapsed:.0f}")
    print("\nNote: After initial compilation, all runs are fast!")


if __name__ == "__main__":
    main()