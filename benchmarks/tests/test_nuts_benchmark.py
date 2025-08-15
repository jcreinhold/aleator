#!/usr/bin/env python3
"""Quick test of NUTS benchmark integration."""

import sys

from aleator_benchmarks.models.conjugate import BetaBernoulliModel
from aleator_benchmarks.runners.comparison import BenchmarkComparison


def main() -> int:
    """Run a quick test benchmark with NUTS."""
    # Initialize comparison framework
    comparison = BenchmarkComparison(
        output_dir="test_results",
        enable_stan=True,
        enable_pyro=True,
    )

    # Create a simple Beta-Bernoulli model for testing
    model = BetaBernoulliModel(alpha_prior=2.0, beta_prior=2.0)

    # Run with minimal configuration for speed
    mcmc_config = {
        "chains": 2,
        "warmup": 100,
        "samples": 100,
        "seed": 42,
    }

    # Run the benchmark
    result = comparison.run_single_benchmark(model, mcmc_config=mcmc_config)

    # Display results
    comparison.display_comparison_summary(result)

    # Check if NUTS ran successfully
    if result.aleator_nuts_result:
        print("\n✅ NUTS integration successful!")
        bench = result.aleator_nuts_result["benchmark_result"]
        print(f"   ESS: {bench.effective_sample_size:.0f}")
        print(f"   ESS/sec: {bench.ess_per_second:.1f}")
        print(f"   R-hat: {bench.r_hat_final:.3f}")

        # Check validation
        if result.aleator_nuts_vs_analytical:
            validation = result.aleator_nuts_vs_analytical
            if validation.is_mathematically_equivalent():
                print("   ✓ Mathematically equivalent to analytical solution!")
            else:
                print(f"   ✗ Not mathematically equivalent (p={validation.ks_test_p_value:.3f})")
    else:
        print("\n❌ NUTS did not run successfully")

    return 0


if __name__ == "__main__":
    sys.exit(main())
