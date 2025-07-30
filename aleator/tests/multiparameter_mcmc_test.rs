//! Integration test for multi-parameter MCMC.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use aleator::context::MCMCContext;
use aleator::inference::MCMCConfig;
use aleator::inference::mcmc::{MCMCSampler, MetropolisHastings};
use aleator_core::distributions::normal;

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
    let config = MCMCConfig::new().chains(1).warmup(500).samples(1000).seed(Some(12345));

    let result = mcmc.sample(model, config).unwrap();

    // Check we got the right number of samples
    assert_eq!(result.samples.len(), 1000);

    // Mean should be close to 1.0 (the observed value)
    let mean = result.samples.iter().sum::<f64>() / result.samples.len() as f64;
    assert!((mean - 1.0).abs() < 0.2, "Mean should be close to 1.0, got {mean}");

    // Should have reasonable acceptance rate (not 0 or 100%)
    let acceptance_rate = result.diagnostics.acceptance_rate;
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
    let config = MCMCConfig::new().chains(2).warmup(1000).samples(2000).seed(Some(42));

    let result = mcmc.sample(model, config).unwrap();

    // Check we got samples from both chains
    assert_eq!(result.samples.len(), 4000); // 2 chains × 2000 samples

    // Mean should be pulled toward observations (2.0, 2.5) but shrunk toward prior (0)
    // The actual posterior mean depends on the relative precisions
    let mean = result.samples.iter().sum::<f64>() / result.samples.len() as f64;
    assert!((mean - 2.25).abs() < 0.7, "Mean should be close to 2.25, got {mean}");
}
