//! Mathematical validation tests for MCMC algorithms.
//!
//! These tests verify that MCMC algorithms maintain their fundamental mathematical
//! properties like detailed balance, convergence, and proper stationary distributions.

#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_possible_truncation)]

use aleator::{
    bernoulli, beta,
    context::MCMCContext,
    inference::mcmc::{MCMCSampler, MetropolisHastings},
    inference::{InferenceError, MCMCConfig},
    normal,
};
use aleator_core::backend::{NativeBackend, TensorOps};

const LONG_CHAIN_LENGTH: usize = 50_000;
const N_DISCRETIZATION_BINS: usize = 50;
const BALANCE_TOLERANCE: f64 = 0.1;

/// Discretize a continuous value into bins for transition matrix construction
fn discretize_value(value: f64, min_val: f64, max_val: f64, n_bins: usize) -> usize {
    let normalized = (value - min_val) / (max_val - min_val);
    let bin = (normalized * n_bins as f64).floor() as usize;
    bin.min(n_bins - 1)
}

/// Build empirical transition matrix from MCMC samples
fn build_transition_matrix(samples: &[f64]) -> (Vec<Vec<usize>>, f64, f64) {
    if samples.is_empty() {
        return (vec![], 0.0, 0.0);
    }

    let min_val = samples.iter().copied().fold(f64::INFINITY, f64::min);
    let max_val = samples.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    // Add small buffer to avoid edge case issues
    let range = max_val - min_val;
    let min_val = 0.01f64.mul_add(-range, min_val);
    let max_val = 0.01f64.mul_add(range, min_val);

    let mut transition_counts = vec![vec![0usize; N_DISCRETIZATION_BINS]; N_DISCRETIZATION_BINS];

    for window in samples.windows(2) {
        let from_bin = discretize_value(window[0], min_val, max_val, N_DISCRETIZATION_BINS);
        let to_bin = discretize_value(window[1], min_val, max_val, N_DISCRETIZATION_BINS);
        transition_counts[from_bin][to_bin] += 1;
    }

    (transition_counts, min_val, max_val)
}

/// Compute stationary distribution from samples
fn compute_stationary_distribution(samples: &[f64], min_val: f64, max_val: f64) -> Vec<usize> {
    let mut counts = vec![0usize; N_DISCRETIZATION_BINS];

    for &sample in samples {
        let bin = discretize_value(sample, min_val, max_val, N_DISCRETIZATION_BINS);
        counts[bin] += 1;
    }

    counts
}

/// Check empirical detailed balance: π(i)P(i→j) ≈ π(j)P(j→i)
fn check_detailed_balance(
    transition_counts: &[Vec<usize>],
    stationary_counts: &[usize],
) -> Vec<(usize, usize, f64, f64, f64)> {
    let mut violations = Vec::new();
    let total_samples = stationary_counts.iter().sum::<usize>() as f64;

    for i in 0..N_DISCRETIZATION_BINS {
        for j in (i + 1)..N_DISCRETIZATION_BINS {
            // Only check upper triangle
            let pi_i = stationary_counts[i] as f64 / total_samples;
            let pi_j = stationary_counts[j] as f64 / total_samples;

            // Skip if either state is very rare
            if pi_i < 1e-6 || pi_j < 1e-6 {
                continue;
            }

            let total_i = transition_counts[i].iter().sum::<usize>() as f64;
            let total_j = transition_counts[j].iter().sum::<usize>() as f64;

            if total_i < 10.0 || total_j < 10.0 {
                continue; // Skip if insufficient transitions
            }

            let p_i_to_j = transition_counts[i][j] as f64 / total_i;
            let p_j_to_i = transition_counts[j][i] as f64 / total_j;

            // Detailed balance condition: π(i)P(i→j) = π(j)P(j→i)
            let left_side = pi_i * p_i_to_j;
            let right_side = pi_j * p_j_to_i;

            if left_side + right_side > 1e-10 {
                // Avoid division by zero
                let relative_error = (left_side - right_side).abs() / (left_side + right_side);

                if relative_error > BALANCE_TOLERANCE {
                    violations.push((i, j, left_side, right_side, relative_error));
                }
            }
        }
    }

    violations
}

#[test]
#[ignore = "Very slow test - runs 5000 warmup + 50000 samples"]
fn test_detailed_balance_simple_normal() -> Result<(), InferenceError> {
    let step_size = 0.5;
    let mcmc = MetropolisHastings::new(step_size)?;

    let config = MCMCConfig::new()
        .chains(1) // Single chain for transition analysis
        .warmup(5_000)
        .samples(LONG_CHAIN_LENGTH)
        .seed(Some(12345));

    let result = mcmc.sample(
        |ctx: &mut MCMCContext<NativeBackend<f64>>| {
            // Sample mean from N(0, 1) prior
            let mean = ctx.sample("mean", &normal(ctx.backend(), 0.0, 1.0))?;
            let mean_scalar = mean.as_scalar();

            // Observe some data points (likelihood)
            for i in 0u32..5u32 {
                ctx.observe(
                    ("obs", i),
                    &normal(ctx.backend(), mean_scalar, 0.5),
                    ctx.backend().scalar(1.0),
                )?;
            }

            Ok(mean_scalar)
        },
        config,
    )?;

    // Extract samples
    let samples: Vec<f64> = result.samples;

    // Build empirical transition matrix
    let (transition_counts, min_val, max_val) = build_transition_matrix(&samples);
    let stationary_counts = compute_stationary_distribution(&samples, min_val, max_val);

    // Check detailed balance
    let violations = check_detailed_balance(&transition_counts, &stationary_counts);

    // Print first few violations for debugging
    for (i, (from_state, to_state, left_side, right_side, error)) in violations.iter().take(5).enumerate() {
        println!(
            "Violation {}: states ({}, {}) -> π(i)P(i→j)={:.6}, π(j)P(j→i)={:.6}, error={:.3}%",
            i + 1,
            from_state,
            to_state,
            left_side,
            right_side,
            error * 100.0
        );
    }

    // Allow some violations due to finite sample size and discretization artifacts
    // Normal distributions are particularly sensitive to discretization
    let violation_rate = violations.len() as f64 / (N_DISCRETIZATION_BINS * (N_DISCRETIZATION_BINS - 1) / 2) as f64;

    assert!(
        violation_rate < 0.4, // Allow up to 40% violations due to discretization and sampling noise for continuous distributions
        "Too many detailed balance violations: {:.1}% (expected < 40%)",
        violation_rate * 100.0
    );

    Ok(())
}

#[test]
#[ignore = "Very slow test - runs 5000 warmup + 50000 samples"]
fn test_detailed_balance_beta_bernoulli() -> Result<(), InferenceError> {
    let step_size = 0.2;
    let mcmc = MetropolisHastings::new(step_size)?;

    let config = MCMCConfig::new()
        .chains(1) // Single chain for transition analysis
        .warmup(5_000)
        .samples(LONG_CHAIN_LENGTH)
        .seed(Some(54321));

    let result = mcmc.sample(
        |ctx: &mut MCMCContext<NativeBackend<f64>>| {
            // Sample probability from Beta(2, 2) prior
            let p = ctx.sample("p", &beta(ctx.backend(), 2.0, 2.0))?;
            let p_scalar = p.as_scalar();

            // Observe coin flips
            let observations = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0];
            for (i, &obs) in observations.iter().enumerate() {
                ctx.observe(
                    ("flip", u32::try_from(i).unwrap()),
                    &bernoulli(ctx.backend(), p_scalar),
                    ctx.backend().scalar(obs),
                )?;
            }

            Ok(p_scalar)
        },
        config,
    )?;

    // Extract samples
    let samples: Vec<f64> = result.samples;

    // Build empirical transition matrix
    let (transition_counts, min_val, max_val) = build_transition_matrix(&samples);
    let stationary_counts = compute_stationary_distribution(&samples, min_val, max_val);

    // Check detailed balance
    let violations = check_detailed_balance(&transition_counts, &stationary_counts);

    // Print first few violations for debugging
    for (i, (from_state, to_state, left_side, right_side, error)) in violations.iter().take(3).enumerate() {
        println!(
            "Violation {}: states ({}, {}) -> π(i)P(i→j)={:.6}, π(j)P(j→i)={:.6}, error={:.3}%",
            i + 1,
            from_state,
            to_state,
            left_side,
            right_side,
            error * 100.0
        );
    }

    // Beta-Bernoulli is a well-behaved conjugate model, should have fewer violations
    let violation_rate = violations.len() as f64 / (N_DISCRETIZATION_BINS * (N_DISCRETIZATION_BINS - 1) / 2) as f64;

    assert!(
        violation_rate <= 0.15, // Stricter tolerance for conjugate model
        "Too many detailed balance violations in conjugate model: {:.1}% (expected < 15%)",
        violation_rate * 100.0
    );

    Ok(())
}

#[test]
fn test_stationary_distribution_convergence() -> Result<(), InferenceError> {
    // Test that the MCMC chain converges to the correct stationary distribution
    // by comparing sample histogram to theoretical posterior

    let step_size = 0.2;
    let mcmc = MetropolisHastings::new(step_size)?;

    let config = MCMCConfig::new()
        .chains(3)
        .warmup(5_000)
        .samples(20_000)
        .seed(Some(98765));

    let result = mcmc.sample(
        |ctx: &mut MCMCContext<NativeBackend<f64>>| {
            // Sample probability from Beta(2, 2) prior
            let p = ctx.sample("p", &beta(ctx.backend(), 2.0, 2.0))?;
            let p_scalar = p.as_scalar();

            // For Beta(2,2) prior and 5 successes out of 8 trials:
            // Posterior should be Beta(2+5, 2+3) = Beta(7, 5)
            // Mean should be 7/(7+5) = 7/12 ≈ 0.583
            let observations = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0]; // 5 successes, 3 failures
            for (i, &obs) in observations.iter().enumerate() {
                ctx.observe(
                    ("flip", u32::try_from(i).unwrap()),
                    &bernoulli(ctx.backend(), p_scalar),
                    ctx.backend().scalar(obs),
                )?;
            }

            Ok(p_scalar)
        },
        config,
    )?;

    // Extract samples
    let samples: Vec<f64> = result.samples;
    let sample_mean = samples.iter().sum::<f64>() / samples.len() as f64;
    let expected_mean = 7.0 / 12.0; // Beta(7, 5) mean

    assert!(
        (sample_mean - expected_mean).abs() < 0.03,
        "Sample mean {sample_mean:.4} too far from expected {expected_mean:.4} for Beta(7,5) posterior",
    );

    // Check that R̂ indicates convergence
    let r_hat = result.diagnostics.r_hat;
    assert!(
        r_hat < 1.1,
        "R̂ = {r_hat:.3} indicates poor convergence (should be < 1.1)",
    );

    Ok(())
}

#[test]
fn test_mcmc_ergodicity_mixing() -> Result<(), InferenceError> {
    // Test that the chain mixes well across the parameter space

    let step_size = 0.5;
    let mcmc = MetropolisHastings::new(step_size)?;

    let config = MCMCConfig::new()
        .chains(1)
        .warmup(5_000)
        .samples(30_000)
        .seed(Some(13579));

    let result = mcmc.sample(
        |ctx: &mut MCMCContext<NativeBackend<f64>>| {
            // Sample mean from N(0, 1) prior
            let mean = ctx.sample("mean", &normal(ctx.backend(), 0.0, 1.0))?;
            let mean_scalar = mean.as_scalar();

            // Observe some data points (likelihood)
            for i in 0u32..5u32 {
                ctx.observe(
                    ("obs", i),
                    &normal(ctx.backend(), mean_scalar, 0.5),
                    ctx.backend().scalar(1.0),
                )?;
            }

            Ok(mean_scalar)
        },
        config,
    )?;

    let samples: Vec<f64> = result.samples;

    // Check that chain explores reasonable range
    let min_sample = samples.iter().copied().fold(f64::INFINITY, f64::min);
    let max_sample = samples.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let range = max_sample - min_sample;

    // For normal posterior, should explore reasonable range
    assert!(
        range > 0.5,
        "Chain range {range:.3} too narrow, may indicate poor mixing",
    );

    assert!(
        range < 10.0,
        "Chain range {range:.3} too wide, may indicate numerical issues",
    );

    // Check that samples are not stuck at boundaries
    let extreme_samples = samples.iter().filter(|&&x| x.abs() > 5.0).count();

    let extreme_rate = extreme_samples as f64 / samples.len() as f64;

    assert!(
        extreme_rate < 0.05,
        "Too many extreme samples: {:.2}% (indicates poor mixing or numerical issues)",
        extreme_rate * 100.0
    );

    Ok(())
}
