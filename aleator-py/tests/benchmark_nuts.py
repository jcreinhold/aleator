"""Benchmark demonstrating NUTS performance with JIT compilation."""

import aleator
import time
import numpy as np


def benchmark_nuts_compilation():
    """Demonstrate the performance benefit of JIT compilation."""
    
    def model(ctx):
        # Simple hierarchical model
        mu = ctx.sample("mu", aleator.normal(0.0, 10.0))
        tau = ctx.sample("tau", aleator.gamma(2.0, 2.0))
        
        # Multiple observations
        data = [1.2, 2.3, 1.8, 2.1, 1.9, 2.0, 2.2, 1.7]
        for i, y in enumerate(data):
            theta_i = ctx.sample(f"theta_{i}", aleator.normal(mu, tau))
            ctx.observe(f"y_{i}", aleator.normal(theta_i, 1.0), y)
        
        return mu
    
    # Create NUTS sampler
    nuts = aleator.NUTS(model, num_params=10)  # mu, tau, and 8 theta parameters
    
    print("Running NUTS with JIT compilation...")
    print("=" * 60)
    
    # First run - includes JIT compilation
    print("\nFirst run (includes compilation):")
    start = time.time()
    results1 = nuts.sample(warmup=100, samples=200)
    first_time = time.time() - start
    print(f"  Time: {first_time:.3f}s")
    print(f"  Samples: {len(results1.samples)}")
    print(f"  Divergent: {results1.num_divergent}")
    print(f"  Accept prob: {results1.mean_accept_prob:.3f}")
    
    # Second run - uses compiled code
    print("\nSecond run (uses compiled code):")
    start = time.time()
    results2 = nuts.sample(warmup=100, samples=200)
    second_time = time.time() - start
    print(f"  Time: {second_time:.3f}s")
    print(f"  Speedup: {first_time/second_time:.1f}x")
    
    # Third run - still fast
    print("\nThird run (still uses compiled code):")
    start = time.time()
    results3 = nuts.sample(warmup=100, samples=200)
    third_time = time.time() - start
    print(f"  Time: {third_time:.3f}s")
    print(f"  Speedup vs first: {first_time/third_time:.1f}x")
    
    print("\n" + "=" * 60)
    print("Summary:")
    print(f"  Initial compilation overhead: {first_time - second_time:.3f}s")
    print(f"  Average compiled run time: {(second_time + third_time)/2:.3f}s")
    print(f"  Performance improvement: {first_time/((second_time + third_time)/2):.1f}x")


def benchmark_vs_callback():
    """Compare JIT-compiled NUTS vs callback-based MCMC."""
    
    def model(ctx):
        mu = ctx.sample("mu", aleator.normal(0.0, 10.0))
        sigma = ctx.sample("sigma", aleator.gamma(2.0, 2.0))
        
        # Many observations to show the benefit
        for i in range(50):
            ctx.observe(f"x_{i}", aleator.normal(mu, sigma), i * 0.1)
        
        return mu
    
    print("\nComparison: JIT-compiled NUTS vs Callback-based MCMC")
    print("=" * 60)
    
    # NUTS with JIT compilation
    nuts = aleator.NUTS(model, num_params=2)
    
    print("\nNUTS with JIT compilation:")
    start = time.time()
    nuts_results = nuts.sample(warmup=100, samples=500)
    nuts_time = time.time() - start
    print(f"  Total time: {nuts_time:.3f}s")
    print(f"  Samples/second: {500/nuts_time:.0f}")
    
    # Callback-based MCMC (for comparison)
    print("\nCallback-based Metropolis-Hastings:")
    mh = aleator.MetropolisHastings(step_size=0.1)
    config = aleator.MCMCConfig(
        chains=1,
        warmup=100,
        samples=500,
        initial_method=aleator.from_prior()
    )
    
    start = time.time()
    mh_results = mh.sample(model, config)
    mh_time = time.time() - start
    print(f"  Total time: {mh_time:.3f}s")
    print(f"  Samples/second: {500/mh_time:.0f}")
    
    print(f"\nSpeedup: {mh_time/nuts_time:.1f}x faster with NUTS JIT compilation")


if __name__ == "__main__":
    print("NUTS JIT Compilation Performance Benchmark")
    print("=" * 60)
    
    # Run compilation benchmark
    benchmark_nuts_compilation()
    
    print("\n")
    
    # Run comparison benchmark  
    benchmark_vs_callback()