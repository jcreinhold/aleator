#!/usr/bin/env python3
"""Diagnostic script to understand NUTS sampler behavior issues.

This script performs detailed analysis of NUTS sampling to identify:
1. Gradient computation issues
2. Transform handling problems
3. Convergence failures
4. Step size initialization problems
"""

import numpy as np

import aleator as al
from aleator.lazy_distributions import Bernoulli, Beta, Normal
from aleator.recording_context import RecordingContext


def test_beta_bernoulli_diagnostics():
    """Detailed diagnostic of Beta-Bernoulli model.

    Mathematical ground truth:
    Prior: θ ~ Beta(2, 2)
    Data: 7 successes, 3 failures
    Posterior: θ|y ~ Beta(9, 5)

    E[θ|y] = 9/14 ≈ 0.6429
    Var[θ|y] = 45/(14²·15) ≈ 0.0153
    SD[θ|y] ≈ 0.1237
    """
    print("=" * 60)
    print("Beta-Bernoulli Model Diagnostics")
    print("=" * 60)

    # Define model
    def model(ctx):
        theta = ctx.sample("theta", Beta(2.0, 2.0))
        ctx.observe("y", Bernoulli(theta), [1, 1, 0, 1, 0, 1, 1, 0, 1, 1])

    # Record and create program
    recording_ctx = RecordingContext()
    model(recording_ctx)

    json_spec = recording_ctx.to_json()
    print("\nJSON Specification:")
    print(json_spec[:500] + "..." if len(json_spec) > 500 else json_spec)

    lazy_program = al.LazyProgram.from_json(json_spec)

    # Create NUTS sampler with diagnostic config
    config = al.NUTSConfig(target_accept_prob=0.8, max_tree_depth=10, diagonal_mass=True, adapt_steps=500)

    nuts = al.NUTS.from_lazy_program(lazy_program, config=config)
    print(f"\nNumber of parameters: {nuts.num_params}")

    # Test with different initial values
    initial_values = [
        [0.5],  # Near true posterior mean
        [0.1],  # Low value
        [0.9],  # High value
        [0.001],  # Very low (near boundary)
        [0.999],  # Very high (near boundary)
    ]

    for i, initial in enumerate(initial_values):
        print(f"\n--- Test {i + 1}: Initial θ = {initial[0]:.3f} ---")

        try:
            results = nuts.sample(warmup=100, samples=200, initial=initial)

            theta_samples = np.array([s[0] for s in results.samples])

            print(f"  Samples shape: {theta_samples.shape}")
            print(f"  Unique values: {len(np.unique(theta_samples))}")
            print(f"  Min: {np.min(theta_samples):.6f}")
            print(f"  Max: {np.max(theta_samples):.6f}")
            print(f"  Mean: {np.mean(theta_samples):.6f}")
            print(f"  Std: {np.std(theta_samples, ddof=1):.6f}")
            print(f"  First 10 samples: {theta_samples[:10]}")
            print(f"  Divergences: {results.num_divergent}")
            print(f"  Accept prob: {results.mean_accept_prob:.3f}")
            print(f"  Tree depth: {results.mean_tree_depth:.1f}")

            # Check if stuck
            if len(np.unique(theta_samples)) < 10:
                print("  WARNING: Sampler appears stuck!")

        except Exception as e:
            print(f"  ERROR: {e}")

    print("\n" + "=" * 60)


def test_simple_normal_diagnostics():
    """Test simple Normal model for comparison."""
    print("\nSimple Normal Model Diagnostics")
    print("=" * 60)

    def model(ctx):
        mu = ctx.sample("mu", Normal(0, 1))
        ctx.observe("y", Normal(mu, 1), [1.0])

    recording_ctx = RecordingContext()
    model(recording_ctx)

    json_spec = recording_ctx.to_json()
    lazy_program = al.LazyProgram.from_json(json_spec)

    nuts = al.NUTS.from_lazy_program(lazy_program)
    print(f"Number of parameters: {nuts.num_params}")

    results = nuts.sample(warmup=100, samples=200)
    mu_samples = np.array([s[0] for s in results.samples])

    # Analytical posterior: N(0.5, 0.707²)
    # (precision: 1 + 1 = 2, mean: (0 + 1)/2 = 0.5)
    print(f"  Mean: {np.mean(mu_samples):.4f} (expected: 0.5)")
    print(f"  Std: {np.std(mu_samples, ddof=1):.4f} (expected: 0.707)")
    print(f"  Unique values: {len(np.unique(mu_samples))}")
    print(f"  Divergences: {results.num_divergent}")
    print(f"  Accept prob: {results.mean_accept_prob:.3f}")


def test_gradient_computation():
    """Test if gradients are being computed correctly."""
    print("\nGradient Computation Test")
    print("=" * 60)

    # Try to access internal gradient information if available
    def model(ctx):
        theta = ctx.sample("theta", Beta(2.0, 2.0))
        # Single observation for simplicity
        ctx.observe("y1", Bernoulli(theta), 1)
        ctx.observe("y0", Bernoulli(theta), 0)

    recording_ctx = RecordingContext()
    model(recording_ctx)

    json_spec = recording_ctx.to_json()
    lazy_program = al.LazyProgram.from_json(json_spec)

    print("Model structure:")
    print(f"  JSON length: {len(json_spec)}")

    # Create NUTS and test at specific points
    _ = al.NUTS.from_lazy_program(lazy_program)

    # Test log probability at different theta values
    test_values = [0.1, 0.3, 0.5, 0.7, 0.9]
    print("\nLog probability at different θ values:")
    print("(Prior: Beta(2,2), Obs: 1 success, 1 failure)")

    for theta in test_values:
        # Analytical log prob:
        # log P(θ|y) ∝ log Beta(θ; 2,2) + log θ + log(1-θ)
        #            = (2-1)log(θ) + (2-1)log(1-θ) + log(θ) + log(1-θ)
        #            = 2log(θ) + 2log(1-θ)
        #            = log(θ²(1-θ)²)
        log_prob_analytical = 2 * np.log(theta) + 2 * np.log(1 - theta)
        print(f"  θ={theta:.1f}: analytical={log_prob_analytical:.3f}")


if __name__ == "__main__":
    test_beta_bernoulli_diagnostics()
    test_simple_normal_diagnostics()
    test_gradient_computation()
