"""Comprehensive NUTS debugging with detailed tracing enabled.

This script runs NUTS sampling with full logging to identify:
1. Gradient computation issues
2. Step size adaptation problems  
3. Energy conservation and geometry issues
"""

import numpy as np
import os
import logging

# Set up comprehensive tracing/logging
os.environ['RUST_LOG'] = 'debug'  # Enable debug-level Rust tracing

import aleator as al
from aleator.lazy_distributions import Beta, Bernoulli
from aleator.recording_context import RecordingContext


def debug_beta_bernoulli_nuts():
    """Debug Beta-Bernoulli NUTS sampling with comprehensive logging."""
    print("=" * 80)
    print("NUTS DEBUG SESSION: Beta-Bernoulli Model")
    print("=" * 80)
    
    # Simple Beta-Bernoulli model
    alpha_prior, beta_prior = 2.0, 2.0
    data = [1, 1, 0, 1, 0, 1, 1, 0, 1, 1]  # 7 successes, 3 failures
    
    print(f"Model: theta ~ Beta({alpha_prior}, {beta_prior})")
    print(f"Data: {data} (n_success={sum(data)}, n_total={len(data)})")
    print(f"Analytical posterior: Beta({alpha_prior + sum(data)}, {beta_prior + len(data) - sum(data)})")
    print(f"Expected mean: {(alpha_prior + sum(data)) / (alpha_prior + beta_prior + len(data)):.4f}")
    print()

    def model(ctx):
        theta = ctx.sample("theta", Beta(alpha_prior, beta_prior))
        ctx.observe("y", Bernoulli(theta), data)

    # Record model
    recording_ctx = RecordingContext()
    model(recording_ctx)
    json_spec = recording_ctx.to_json()
    lazy_program = al.LazyProgram.from_json(json_spec)
    
    print("Model recorded and compiled successfully")
    print()

    # Configure NUTS with moderate settings for debugging
    config = al.NUTSConfig(
        target_accept_prob=0.8,
        max_tree_depth=8,  # Smaller tree depth for detailed logging
        adapt_steps=50,    # Fewer adaptation steps for clearer logging
    )
    nuts = al.NUTS.from_lazy_program(lazy_program, config)
    
    print("NUTS sampler configured:")
    print(f"  target_accept_prob: {config.target_accept_prob}")
    print(f"  max_tree_depth: {config.max_tree_depth}")
    print(f"  adapt_steps: {config.adapt_steps}")
    print()
    
    print("Starting NUTS sampling with comprehensive logging...")
    print("Watch for:")
    print("  - Gradient computation details")
    print("  - Step size adaptation")
    print("  - Energy conservation warnings")
    print("  - Parameter transform logs")
    print()
    
    # Run short sampling session with detailed logging
    results = nuts.sample(warmup=100, samples=50)
    
    print("=" * 80)
    print("SAMPLING RESULTS SUMMARY")
    print("=" * 80)
    
    theta_samples = np.array([s[0] for s in results.samples])
    
    print(f"Number of samples: {len(theta_samples)}")
    print(f"Sample range: [{theta_samples.min():.4f}, {theta_samples.max():.4f}]")
    print(f"Sample mean: {theta_samples.mean():.4f}")
    print(f"Sample std: {theta_samples.std():.4f}")
    print(f"Unique samples: {len(np.unique(theta_samples))}/{len(theta_samples)}")
    
    print(f"\nSampling diagnostics:")
    print(f"  Divergent transitions: {results.num_divergent}")
    print(f"  Mean accept probability: {results.mean_accept_prob:.4f}")
    print(f"  Mean tree depth: {results.mean_tree_depth:.2f}")
    
    # Check for boundary clustering (our previous issue)
    boundary_samples = np.sum((theta_samples < 0.05) | (theta_samples > 0.95))
    print(f"  Boundary samples (< 0.05 or > 0.95): {boundary_samples}/{len(theta_samples)}")
    
    # Autocorrelation for mixing assessment
    if len(theta_samples) > 1:
        autocorr = np.corrcoef(theta_samples[:-1], theta_samples[1:])[0, 1]
        print(f"  Lag-1 autocorrelation: {autocorr:.4f}")
    
    # Statistical summary
    print(f"\nStatistical comparison:")
    expected_mean = (alpha_prior + sum(data)) / (alpha_prior + beta_prior + len(data))
    mean_error = abs(theta_samples.mean() - expected_mean)
    print(f"  Expected mean: {expected_mean:.4f}")
    print(f"  Empirical mean: {theta_samples.mean():.4f}")
    print(f"  Mean error: {mean_error:.4f}")
    
    if mean_error > 0.1:
        print("  ⚠️  Large bias detected!")
    elif mean_error > 0.05:
        print("  ⚠️  Moderate bias detected")
    else:
        print("  ✓ Mean is reasonably accurate")
    
    print()
    print("Check the logs above for detailed debugging information:")
    print("  - Look for gradient computation details")
    print("  - Check step size adaptation patterns")
    print("  - Watch for energy conservation warnings")
    print("  - Monitor parameter transform operations")
    
    return results


def debug_normal_comparison():
    """Compare with unconstrained Normal model for contrast."""
    print("=" * 80)
    print("COMPARISON: Unconstrained Normal Model")
    print("=" * 80)
    
    def normal_model(ctx):
        mu = ctx.sample("mu", al.lazy_distributions.Normal(0.0, 1.0))
        ctx.observe("x", al.lazy_distributions.Normal(mu, 1.0), [1.0])
    
    recording_ctx = RecordingContext()
    normal_model(recording_ctx)
    json_spec = recording_ctx.to_json()
    lazy_program = al.LazyProgram.from_json(json_spec)
    
    config = al.NUTSConfig(
        target_accept_prob=0.8,
        max_tree_depth=8,
        adapt_steps=50,
    )
    nuts = al.NUTS.from_lazy_program(lazy_program, config)
    
    print("Running Normal model for comparison...")
    results = nuts.sample(warmup=100, samples=50)
    
    mu_samples = np.array([s[0] for s in results.samples])
    
    print(f"Normal model results:")
    print(f"  Sample range: [{mu_samples.min():.4f}, {mu_samples.max():.4f}]")
    print(f"  Sample mean: {mu_samples.mean():.4f}")
    print(f"  Sample std: {mu_samples.std():.4f}")
    print(f"  Unique samples: {len(np.unique(mu_samples))}/{len(mu_samples)}")
    print(f"  Divergent transitions: {results.num_divergent}")
    print(f"  Mean accept probability: {results.mean_accept_prob:.4f}")
    
    if len(mu_samples) > 1:
        autocorr = np.corrcoef(mu_samples[:-1], mu_samples[1:])[0, 1]
        print(f"  Lag-1 autocorrelation: {autocorr:.4f}")
    
    print("Normal model should show better mixing if the issue is constraint-related")
    
    return results


if __name__ == "__main__":
    # Enable Python logging to see Rust tracing output
    logging.basicConfig(level=logging.DEBUG, format='%(levelname)s: %(message)s')
    
    print("Starting comprehensive NUTS debugging session...")
    print("RUST_LOG is set to 'debug' - expect detailed Rust tracing output")
    print()
    
    # Main debugging
    beta_results = debug_beta_bernoulli_nuts()
    
    print("\n" + "="*80 + "\n")
    
    # Comparison with unconstrained model
    normal_results = debug_normal_comparison()
    
    print("\n" + "="*80)
    print("DEBUGGING SESSION COMPLETE")
    print("="*80)
    print("Review the detailed logs above to identify:")
    print("1. Gradient computation anomalies")
    print("2. Step size adaptation issues") 
    print("3. Energy conservation problems")
    print("4. Parameter transform difficulties")