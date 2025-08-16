#!/usr/bin/env python3
"""Debug the transform issue with Beta distribution."""

import json

import numpy as np

import aleator as al
from aleator.lazy_distributions import Bernoulli, Beta
from aleator.recording_context import RecordingContext


def test_beta_transform():
    """Test the Beta distribution transform handling."""
    print("=" * 60)
    print("BETA TRANSFORM DEBUGGING")
    print("=" * 60)

    # Simple Beta model
    def model(ctx):
        theta = ctx.sample("theta", Beta(2.0, 2.0))
        ctx.observe("y", Bernoulli(theta), [1, 0])  # Simple: 1 success, 1 failure

    recording_ctx = RecordingContext()
    model(recording_ctx)

    json_spec = recording_ctx.to_json()
    print("\nModel JSON:")
    spec_dict = json.loads(json_spec)
    print(json.dumps(spec_dict, indent=2))

    lazy_program = al.LazyProgram.from_json(json_spec)
    print(f"\nNumber of parameters: {lazy_program.num_params}")

    # Check transform information
    print("\nParameter transforms:")
    param_transforms = lazy_program.param_transforms
    for i, transform in enumerate(param_transforms):
        print(f"  Parameter {i}: {transform}")

    # Create NUTS sampler
    nuts = al.NUTS.from_lazy_program(lazy_program)

    # Test sampling with different initial values
    print("\n" + "=" * 60)
    print("SAMPLING TESTS")
    print("=" * 60)

    test_cases = [
        ("Middle value", [0.5]),
        ("Low value", [0.1]),
        ("High value", [0.9]),
        ("Very low", [0.01]),
        ("Very high", [0.99]),
        ("Boundary low", [0.001]),
        ("Boundary high", [0.999]),
    ]

    for name, initial in test_cases:
        print(f"\n--- {name}: theta = {initial[0]} ---")
        try:
            # Short sampling run
            results = nuts.sample(warmup=50, samples=50, initial=initial)

            samples = np.array([s[0] for s in results.samples])

            # Check if stuck
            unique_count = len(np.unique(samples))
            if unique_count < 5:
                print(f"  ⚠️  STUCK! Only {unique_count} unique values")
                print(f"  Values: {np.unique(samples)}")
            else:
                print(f"  ✓ OK: {unique_count} unique values")
                print(f"  Range: [{np.min(samples):.4f}, {np.max(samples):.4f}]")
                print(f"  Mean: {np.mean(samples):.4f}")

            print(f"  Divergences: {results.num_divergent}")
            print(f"  Accept prob: {results.mean_accept_prob:.3f}")

        except Exception as e:
            print(f"  ✗ ERROR: {e}")

    # Test without initial values (default initialization)
    print("\n--- Default initialization ---")
    try:
        results = nuts.sample(warmup=50, samples=50)
        samples = np.array([s[0] for s in results.samples])
        print(f"  Range: [{np.min(samples):.4f}, {np.max(samples):.4f}]")
        print(f"  Mean: {np.mean(samples):.4f}")
        print(f"  Unique values: {len(np.unique(samples))}")
    except Exception as e:
        print(f"  ✗ ERROR: {e}")


def test_transform_boundaries():
    """Test how transforms handle boundary values."""
    print("\n" + "=" * 60)
    print("TRANSFORM BOUNDARY TESTS")
    print("=" * 60)

    # Values near Beta boundaries
    test_values = [0.0, 1e-10, 1e-7, 0.001, 0.5, 0.999, 1.0 - 1e-7, 1.0 - 1e-10, 1.0]

    print("\nBeta(2,2) transform test:")
    print("(Beta is constrained to (0,1), transform should map to unconstrained space)")

    for val in test_values:
        print(f"\nConstrained value: {val}")

        # The transform for Beta should be logit: log(x/(1-x))
        if val <= 0 or val >= 1:
            print(f"  WARNING: Value {val} is outside (0,1) bounds!")
        else:
            # Logit transform
            unconstrained = np.log(val / (1 - val))
            print(f"  Unconstrained (logit): {unconstrained:.6f}")

            # Inverse transform (sigmoid)
            back = 1 / (1 + np.exp(-unconstrained))
            print(f"  Back to constrained: {back:.10f}")

            # Check if transform is reversible
            if abs(back - val) > 1e-10:
                print(f"  ⚠️  Transform not reversible! Error: {abs(back - val)}")


def analyze_stuck_samples():
    """Analyze why samples get stuck at boundaries."""
    print("\n" + "=" * 60)
    print("STUCK SAMPLE ANALYSIS")
    print("=" * 60)

    # Model that often gets stuck
    def model(ctx):
        theta = ctx.sample("theta", Beta(2.0, 2.0))
        # Many observations to create strong likelihood
        ctx.observe("y", Bernoulli(theta), [1] * 7 + [0] * 3)

    recording_ctx = RecordingContext()
    model(recording_ctx)

    json_spec = recording_ctx.to_json()
    lazy_program = al.LazyProgram.from_json(json_spec)
    nuts = al.NUTS.from_lazy_program(lazy_program)

    # Try with initial value that often gets stuck
    print("\nTesting with theta=0.5 initial value:")
    try:
        results = nuts.sample(warmup=100, samples=100, initial=[0.5])
        samples = np.array([s[0] for s in results.samples])

        unique_vals = np.unique(samples)
        print(f"Unique values: {len(unique_vals)}")

        if len(unique_vals) < 10:
            print(f"STUCK! Sample values: {unique_vals}")

            # Check if stuck at boundary
            if any(v < 1e-6 for v in unique_vals):
                print("  -> Stuck near 0")
            if any(v > 1 - 1e-6 for v in unique_vals):
                print("  -> Stuck near 1")

            # Check sample distribution
            print("\nSample histogram:")
            hist, bins = np.histogram(samples, bins=10)
            for i, count in enumerate(hist):
                if count > 0:
                    print(f"  [{bins[i]:.4f}, {bins[i + 1]:.4f}]: {'*' * min(count, 50)}")
        else:
            print("OK - samples are mixing properly")
            print(f"Mean: {np.mean(samples):.4f} (expected ~0.64)")
            print(f"Std: {np.std(samples):.4f} (expected ~0.12)")

    except Exception as e:
        print(f"ERROR: {e}")


if __name__ == "__main__":
    test_beta_transform()
    test_transform_boundaries()
    analyze_stuck_samples()
