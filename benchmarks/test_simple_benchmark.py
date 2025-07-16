#!/usr/bin/env python
"""Simple benchmark to test all three implementations."""

import time
import numpy as np
import aleator_py
import pyro
import pyro.distributions as dist
import torch
from cmdstanpy import CmdStanModel
import tempfile
import os

def benchmark_aleator_normal(n_samples: int = 10000, seed: int = 42) -> dict:
    """Benchmark Aleator Normal distribution sampling."""
    normal = aleator_py.Normal(0, 1)
    
    # Time sampling
    start = time.time()
    samples = aleator_py.forward_sample(normal, n_samples, seed=seed)
    elapsed = time.time() - start
    
    # Compute statistics
    mean = np.mean(samples)
    std = np.std(samples)
    
    return {
        "implementation": "Aleator",
        "samples": n_samples,
        "elapsed_seconds": elapsed,
        "samples_per_second": n_samples / elapsed,
        "mean": mean,
        "std": std,
    }

def benchmark_pyro_normal(n_samples: int = 10000, seed: int = 42) -> dict:
    """Benchmark Pyro Normal distribution sampling."""
    pyro.set_rng_seed(seed)
    normal = dist.Normal(0, 1)
    
    # Time sampling
    start = time.time()
    samples = normal.sample((n_samples,))
    elapsed = time.time() - start
    
    # Compute statistics
    mean = samples.mean().item()
    std = samples.std().item()
    
    return {
        "implementation": "Pyro",
        "samples": n_samples,
        "elapsed_seconds": elapsed,
        "samples_per_second": n_samples / elapsed,
        "mean": mean,
        "std": std,
    }

def benchmark_stan_normal(n_samples: int = 10000, seed: int = 42) -> dict:
    """Benchmark Stan Normal distribution sampling."""
    # Create a simple Stan model
    stan_code = """
    parameters {
        real x;
    }
    model {
        x ~ normal(0, 1);
    }
    """
    
    # Write to temporary file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.stan', delete=False) as f:
        f.write(stan_code)
        stan_file = f.name
    
    try:
        # Compile and sample
        model = CmdStanModel(stan_file=stan_file)
        
        start = time.time()
        fit = model.sample(
            chains=1,
            iter_sampling=n_samples,
            iter_warmup=1000,
            seed=seed,
            show_progress=False,
            refresh=0,
        )
        elapsed = time.time() - start
        
        # Extract samples
        samples = fit.stan_variable('x')
        mean = np.mean(samples)
        std = np.std(samples)
        
        return {
            "implementation": "Stan",
            "samples": n_samples,
            "elapsed_seconds": elapsed,
            "samples_per_second": n_samples / elapsed,
            "mean": mean,
            "std": std,
        }
    finally:
        # Clean up
        if os.path.exists(stan_file):
            os.unlink(stan_file)

def main():
    """Run simple benchmarks."""
    print("Running simple Normal distribution benchmarks...\n")
    
    n_samples = 10000
    
    # Run benchmarks
    results = []
    
    print("Benchmarking Aleator...")
    aleator_result = benchmark_aleator_normal(n_samples)
    results.append(aleator_result)
    print(f"  ✓ {aleator_result['samples_per_second']:.0f} samples/second")
    
    print("\nBenchmarking Pyro...")
    pyro_result = benchmark_pyro_normal(n_samples)
    results.append(pyro_result)
    print(f"  ✓ {pyro_result['samples_per_second']:.0f} samples/second")
    
    # Skip Stan for now - requires separate installation
    # print("\nBenchmarking Stan...")
    # stan_result = benchmark_stan_normal(n_samples)
    # results.append(stan_result)
    # print(f"  ✓ {stan_result['samples_per_second']:.0f} samples/second")
    
    # Print summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"{'Implementation':<15} {'Samples/sec':>12} {'Mean':>10} {'Std':>10}")
    print("-"*60)
    
    for result in results:
        print(f"{result['implementation']:<15} "
              f"{result['samples_per_second']:>12.0f} "
              f"{result['mean']:>10.4f} "
              f"{result['std']:>10.4f}")
    
    print("\n✅ Simple benchmark completed successfully!")

if __name__ == "__main__":
    main()