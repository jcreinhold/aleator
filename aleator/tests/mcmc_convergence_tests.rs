//! Tests for MCMC convergence diagnostics.

#![allow(clippy::unwrap_used)]

use aleator::context::Context;
use aleator::inference::{MCMCConfig, MCMCSampler, MetropolisHastings};
use aleator_core::distributions::{bernoulli, beta};
use tracing::{debug, info};

/// Simple Beta-Bernoulli model for testing convergence.
fn beta_bernoulli_model(_theta: f64) -> impl Fn(&mut Context) -> Result<f64, aleator::ContextError> {
    move |ctx: &mut Context| {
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
    // Initialize tracing for debugging
    let _ = tracing_subscriber::fmt().with_env_filter("aleator=debug").try_init();

    let mcmc = MetropolisHastings::new(0.3).unwrap();

    // Configure MCMC with multiple chains for convergence testing
    let config = MCMCConfig::new().chains(4).warmup(100).samples(1000).seed(Some(42));

    info!("Running MCMC sampling");
    let result = mcmc.sample(beta_bernoulli_model(0.7), config).unwrap();

    // Verify we got the expected number of samples
    let actual_samples = result.samples.len();
    info!("Completed with {} samples", actual_samples);

    assert_eq!(
        actual_samples,
        4000, // 4 chains × 1000 samples
        "Expected 4000 samples, got {actual_samples}"
    );

    // Verify convergence was achieved
    assert!(
        result.diagnostics.r_hat < 1.1,
        "R-hat should indicate convergence: {}",
        result.diagnostics.r_hat
    );

    // Check that we got reasonable parameter estimates
    let mean_theta = result.samples.iter().sum::<f64>() / actual_samples as f64;
    debug!("Mean theta estimate: {}", mean_theta);

    // With Beta(2,2) prior and 7/10 successes, posterior should be around 0.64
    assert!(
        (mean_theta - 0.64).abs() < 0.05,
        "Mean theta {mean_theta} should be close to 0.64"
    );
}

#[test]
fn test_mcmc_fixed_sampling() {
    let _ = tracing_subscriber::fmt().with_env_filter("aleator=warn").try_init();

    let mcmc = MetropolisHastings::new(0.3).unwrap();

    // Configure without early stopping
    let config = MCMCConfig::new().chains(2).warmup(50).samples(200).seed(Some(123));

    let result = mcmc.sample(beta_bernoulli_model(0.7), config).unwrap();

    // Should have exactly the requested number of samples per chain
    assert_eq!(
        result.samples.len(),
        200 * 2, // 2 chains × 200 samples each
        "Should have exactly 400 samples (2 chains × 200)"
    );
}

#[test]
fn test_mcmc_convergence_quality() {
    let _ = tracing_subscriber::fmt().with_env_filter("aleator=debug").try_init();

    let mcmc = MetropolisHastings::new(0.3).unwrap();

    // Use longer runs to ensure good convergence
    let config = MCMCConfig::new().chains(4).warmup(500).samples(1000).seed(Some(789));

    info!("Running MCMC with longer warmup for better convergence");
    let result = mcmc.sample(beta_bernoulli_model(0.7), config).unwrap();

    let actual_samples = result.samples.len();
    info!("Completed with {} samples", actual_samples);

    // Should have exactly the requested samples
    assert_eq!(
        actual_samples,
        4000, // 4 chains × 1000 samples
        "Expected 4000 samples, got {actual_samples}"
    );

    // With longer warmup, should achieve good convergence
    assert!(
        result.diagnostics.r_hat < 1.05,
        "Should achieve R-hat < 1.05: {}",
        result.diagnostics.r_hat
    );
}
