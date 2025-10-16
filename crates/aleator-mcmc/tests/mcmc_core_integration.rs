//! Integration tests for MCMC core functionality.
//!
//! This module tests the fundamental MCMC operations including:
//! - Single parameter convergence
//! - Multi-parameter models
//! - Convergence diagnostics

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_core::distributions::{bernoulli, beta, normal};
use aleator_mcmc::{MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings};
use tracing::{debug, info};

// ==============================================================================
// Single Parameter Convergence Tests
// ==============================================================================

/// Simple Beta-Bernoulli model for testing convergence.
fn beta_bernoulli_model(_theta: f64) -> impl Fn(&mut MCMCContext) -> Result<f64, aleator_core::ContextError> {
    move |ctx: &mut MCMCContext| {
        let sampled_theta = ctx.sample("theta", &beta(2.0, 2.0))?;

        // Multiple observations to provide stronger likelihood
        for i in 0..10 {
            ctx.observe(("obs", i), &bernoulli(sampled_theta), if i < 7 { 1.0 } else { 0.0 })?;
        }

        Ok(sampled_theta)
    }
}

#[test]
fn test_mcmc_convergence_diagnostics() {
    let mcmc = MetropolisHastings::new(0.3).unwrap();

    // Configure MCMC with multiple chains for convergence testing
    let config = MCMCConfig::new()
        .with_chains(4)
        .with_warmup(100)
        .with_samples(1000)
        .with_seed(Some(42));

    info!("Running MCMC sampling");
    let result = mcmc.sample(beta_bernoulli_model(0.7), config).unwrap();

    // Verify we got the expected number of samples
    let actual_samples = result.samples().len();
    info!("Completed with {} samples", actual_samples);

    assert_eq!(
        actual_samples,
        4000, // 4 chains × 1000 samples
        "Expected 4000 samples, got {actual_samples}"
    );

    // Verify convergence was achieved
    assert!(
        result.r_hat() < 1.1,
        "R-hat should indicate convergence: {}",
        result.r_hat()
    );

    // Check that we got reasonable parameter estimates
    let mean_theta = result.samples().iter().sum::<f64>() / actual_samples as f64;
    debug!("Mean theta estimate: {}", mean_theta);

    // With Beta(2,2) prior and 7/10 successes, posterior should be around 0.64
    assert!(
        (mean_theta - 0.64).abs() < 0.05,
        "Mean theta {mean_theta} should be close to 0.64"
    );
}

#[test]
fn test_mcmc_fixed_sampling() {
    let mcmc = MetropolisHastings::new(0.3).unwrap();

    // Configure without early stopping
    let config = MCMCConfig::new()
        .with_chains(2)
        .with_warmup(50)
        .with_samples(200)
        .with_seed(Some(123));

    let result = mcmc.sample(beta_bernoulli_model(0.7), config).unwrap();

    // Should have exactly the requested number of samples per chain
    assert_eq!(
        result.samples().len(),
        200 * 2, // 2 chains × 200 samples each
        "Should have exactly 400 samples (2 chains × 200)"
    );
}

#[test]
fn test_mcmc_convergence_quality() {
    let mcmc = MetropolisHastings::new(0.3).unwrap();

    // Use longer runs to ensure good convergence
    let config = MCMCConfig::new()
        .with_chains(4)
        .with_warmup(500)
        .with_samples(1000)
        .with_seed(Some(789));

    info!("Running MCMC with longer warmup for better convergence");
    let result = mcmc.sample(beta_bernoulli_model(0.7), config).unwrap();

    let actual_samples = result.samples().len();
    info!("Completed with {} samples", actual_samples);

    // Should have exactly the requested samples
    assert_eq!(
        actual_samples,
        4000, // 4 chains × 1000 samples
        "Expected 4000 samples, got {actual_samples}"
    );

    // With longer warmup, should achieve good convergence
    assert!(result.r_hat() < 1.05, "Should achieve R-hat < 1.05: {}", result.r_hat());
}

// ==============================================================================
// Multi-Parameter Models
// ==============================================================================

#[test]
fn test_two_parameter_mcmc() {
    // Two-parameter model with observations
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        let theta1 = ctx.sample("theta1", &normal(0.0, 1.0))?;
        let theta2 = ctx.sample("theta2", &normal(5.0, 1.0))?;

        // Observations push theta1 towards 1.0 and theta2 towards 4.0
        ctx.observe("obs1", &normal(theta1, 0.1), 1.0)?;
        ctx.observe("obs2", &normal(theta2, 0.1), 4.0)?;

        // Return first parameter (this is what gets collected as samples)
        Ok(theta1)
    };

    let mcmc = MetropolisHastings::new(0.5).unwrap();
    let config = MCMCConfig::new()
        .with_chains(1)
        .with_warmup(500)
        .with_samples(1000)
        .with_seed(Some(12345));

    let result = mcmc.sample(model, config).unwrap();

    // Check we got the right number of samples
    assert_eq!(result.samples().len(), 1000);

    // Mean should be close to 1.0 (the observed value)
    let mean = result.samples().iter().sum::<f64>() / result.samples().len() as f64;
    assert!((mean - 1.0).abs() < 0.2, "Mean should be close to 1.0, got {mean}");

    // Should have reasonable acceptance rate (not 0 or 100%)
    let acceptance_rate = result.acceptance_rate();
    assert!(acceptance_rate > 0.1, "Acceptance rate too low: {acceptance_rate}");
    assert!(acceptance_rate < 0.9, "Acceptance rate too high: {acceptance_rate}");
}

#[test]
fn test_three_parameter_hierarchical_model() {
    // Hierarchical model with group mean and individual effects
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        // Group mean
        let mu = ctx.sample("mu", &normal(0.0, 2.0))?;

        // Individual effects
        let theta1 = ctx.sample("theta1", &normal(mu, 1.0))?;
        let theta2 = ctx.sample("theta2", &normal(mu, 1.0))?;

        // Observations
        ctx.observe("obs1", &normal(theta1, 0.5), 2.0)?;
        ctx.observe("obs2", &normal(theta2, 0.5), 2.5)?;

        // Return group mean
        Ok(mu)
    };

    let mcmc = MetropolisHastings::new(0.3).unwrap();
    let config = MCMCConfig::new()
        .with_chains(2)
        .with_warmup(1000)
        .with_samples(2000)
        .with_seed(Some(42));

    let result = mcmc.sample(model, config).unwrap();

    // Check we got samples from both chains
    assert_eq!(result.samples().len(), 4000); // 2 chains × 2000 samples

    // Mean should be pulled toward observations (2.0, 2.5) but shrunk toward prior (0)
    // The actual posterior mean depends on the relative precisions
    let mean = result.samples().iter().sum::<f64>() / result.samples().len() as f64;
    assert!((mean - 2.25).abs() < 0.7, "Mean should be close to 2.25, got {mean}");
}
