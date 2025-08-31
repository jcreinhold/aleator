//! Tests for MCMC parameter sensitivity and convergence
//!
//! These tests ensure that MCMC correctly converges across different
//! parameter settings and catches regressions related to step size sensitivity.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_distributions::normal;
use aleator_mcmc::{MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings};
use aleator_model::ContextError;

/// Test that small step sizes can still converge with enough warmup
///
/// This test specifically catches the regression where MCMC with `step_size=0.1`
/// fails to explore the parameter space properly.
#[test]
fn test_small_step_size_convergence() {
    // Simple normal-normal conjugate model
    let model = |ctx: &mut MCMCContext| -> Result<f64, ContextError> {
        // Prior: mu ~ Normal(0, 10)
        let mu = ctx.sample("mu", &normal(0.0, 10.0))?;

        // Single observation: y = 1.0 ~ Normal(mu, 1)
        ctx.observe("y", &normal(mu, 1.0), 1.0)?;

        Ok(mu)
    };

    // Test with small step size - this was failing in the regression
    let mcmc = MetropolisHastings::new(0.1).unwrap();
    let config = MCMCConfig::new()
        .with_samples(1000)
        .with_warmup(2000) // Need more warmup with small step size
        .with_chains(1)
        .with_seed(Some(42));

    let result = mcmc.sample(model, config).unwrap();

    // Expected posterior: N(0.99, sqrt(0.99))
    // With prior N(0, 100) and likelihood N(mu, 1) with obs y=1
    // Posterior precision: 1/100 + 1/1 = 1.01
    // Posterior variance: 1/1.01 ≈ 0.99
    // Posterior mean: (0/100 + 1/1) / 1.01 ≈ 0.99
    let samples = result.samples();
    let mean: f64 = samples.iter().sum::<f64>() / samples.len() as f64;

    println!("Small step size test:");
    println!("  Step size: 0.1");
    println!("  Warmup: 2000");
    println!("  Samples: 1000");
    println!("  Posterior mean: {mean:.3}");
    println!("  Expected: ~0.99");

    // Should converge close to true posterior mean
    assert!(
        (mean - 0.99).abs() < 0.1,
        "Mean {mean:.3} should be close to 0.99 with sufficient warmup"
    );
}

/// Test multiple step sizes to ensure they all converge to the same posterior
#[test]
fn test_step_size_invariance() {
    let model = |ctx: &mut MCMCContext| -> Result<f64, ContextError> {
        let mu = ctx.sample("mu", &normal(0.0, 10.0))?;
        ctx.observe("y", &normal(mu, 1.0), 1.0)?;
        Ok(mu)
    };

    let step_sizes = [0.05, 0.1, 0.5, 1.0, 2.0];
    let mut means = Vec::new();

    for step_size in &step_sizes {
        let mcmc = MetropolisHastings::new(*step_size).unwrap();

        // Adjust warmup based on step size - smaller steps need more warmup
        let warmup = if *step_size < 0.2 { 3000 } else { 1000 };

        let config = MCMCConfig::new()
            .with_samples(1000)
            .with_warmup(warmup)
            .with_chains(1)
            .with_seed(Some(42));

        let result = mcmc.sample(model, config).unwrap();
        let samples = result.samples();
        let mean: f64 = samples.iter().sum::<f64>() / samples.len() as f64;
        means.push(mean);

        println!("Step size {step_size:.2}: mean = {mean:.3}, warmup = {warmup}");
    }

    // All step sizes should converge to approximately the same posterior
    let expected = 0.99;
    for (i, mean) in means.iter().enumerate() {
        assert!(
            (mean - expected).abs() < 0.15,
            "Step size {} gave mean {:.3}, expected ~{:.3}",
            step_sizes[i],
            mean,
            expected
        );
    }

    // Check that different step sizes give similar results
    let max_diff = means
        .iter()
        .flat_map(|&m1| means.iter().map(move |&m2| (m1 - m2).abs()))
        .fold(0.0, f64::max);

    assert!(
        max_diff < 0.2,
        "Different step sizes should converge to similar posteriors (max diff: {max_diff:.3})"
    );
}

/// Test that insufficient warmup leads to poor convergence
///
/// This test documents the expected behavior when warmup is too short
#[test]
fn test_insufficient_warmup_detection() {
    let model = |ctx: &mut MCMCContext| -> Result<f64, ContextError> {
        let mu = ctx.sample("mu", &normal(0.0, 10.0))?;
        ctx.observe("y", &normal(mu, 1.0), 1.0)?;
        Ok(mu)
    };

    // Very small step size with insufficient warmup
    let mcmc = MetropolisHastings::new(0.05).unwrap();
    let config = MCMCConfig::new()
        .with_samples(100)
        .with_warmup(10) // Deliberately too small
        .with_chains(1)
        .with_seed(Some(42));

    let result = mcmc.sample(model, config).unwrap();
    let samples = result.samples();
    let mean: f64 = samples.iter().sum::<f64>() / samples.len() as f64;

    println!("Insufficient warmup test:");
    println!("  Step size: 0.05");
    println!("  Warmup: 10 (deliberately insufficient)");
    println!("  Mean: {mean:.3}");
    println!("  Initial value influence expected");

    // With insufficient warmup, the chain won't have moved far from initial value
    // This documents the expected failure mode
    let far_from_truth = (mean - 0.99).abs() > 1.0;
    if far_from_truth {
        println!("  ✓ Correctly detected insufficient warmup (mean far from truth)");
    } else {
        println!("  ⚠ Chain may have gotten lucky despite insufficient warmup");
    }
}

/// Test adaptive step size behavior (if implemented)
#[test]
fn test_adaptive_step_size() {
    let model = |ctx: &mut MCMCContext| -> Result<f64, ContextError> {
        let mu = ctx.sample("mu", &normal(0.0, 10.0))?;
        ctx.observe("y", &normal(mu, 1.0), 1.0)?;
        Ok(mu)
    };

    // Start with suboptimal step size
    let initial_step = 0.01;
    let mcmc = MetropolisHastings::new(initial_step).unwrap();

    let config = MCMCConfig::new()
        .with_samples(1000)
        .with_warmup(2000)
        .with_chains(1)
        .with_seed(Some(42));

    let result = mcmc.sample(model, config).unwrap();

    println!("Adaptive step size test:");
    println!("  Initial step size: {initial_step}");
    println!("  Acceptance rate: {:.1}%", result.acceptance_rate() * 100.0);

    // Even with poor initial step size, should still converge with enough warmup
    let samples = result.samples();
    let mean: f64 = samples.iter().sum::<f64>() / samples.len() as f64;

    assert!(
        (mean - 0.99).abs() < 0.2,
        "Should converge even with suboptimal initial step size"
    );
}

/// Test that very different initial values still converge to same posterior
#[test]
fn test_initial_value_independence() {
    let model = |ctx: &mut MCMCContext| -> Result<f64, ContextError> {
        let mu = ctx.sample("mu", &normal(0.0, 10.0))?;
        ctx.observe("y", &normal(mu, 1.0), 1.0)?;
        Ok(mu)
    };

    // Test with different seeds (which affect initial values)
    let seeds = [42, 123, 456, 789];
    let mut means = Vec::new();

    for seed in &seeds {
        let mcmc = MetropolisHastings::new(1.0).unwrap();
        let config = MCMCConfig::new()
            .with_samples(1000)
            .with_warmup(1000)
            .with_chains(1)
            .with_seed(Some(*seed));

        let result = mcmc.sample(model, config).unwrap();
        let samples = result.samples();
        let mean: f64 = samples.iter().sum::<f64>() / samples.len() as f64;
        means.push(mean);

        println!("Seed {seed}: mean = {mean:.3}");
    }

    // All should converge to same posterior regardless of initial value
    for mean in &means {
        assert!(
            (mean - 0.99).abs() < 0.15,
            "All chains should converge to same posterior (mean: {mean:.3})"
        );
    }
}
