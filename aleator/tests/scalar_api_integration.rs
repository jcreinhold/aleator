//! Integration tests for the scalar-first API.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use aleator::metropolis_hastings::{MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings};
// use aleator::forward_sampling::{ForwardSampling, Config as ForwardSamplingConfig};
// use aleator::inference::infer;
use aleator_core::distributions::{bernoulli, beta, normal};
use approx::assert_relative_eq;

#[test]
fn test_context_basic_sampling() {
    let mut ctx = MCMCContext::new();

    // Sample from normal distribution
    let x = ctx.sample("x", &normal(0.0, 1.0)).unwrap();
    assert!(x.is_finite());

    // Check log probability
    let log_prob = ctx.log_prob();
    assert!(log_prob.is_finite());
}

#[test]
fn test_context_with_observation() {
    let mut ctx = MCMCContext::new();

    // Sample and observe
    let theta = ctx.sample("theta", &beta(2.0, 2.0)).unwrap();
    ctx.observe("obs", &bernoulli(theta), 1.0).unwrap();

    // Check log probability includes both prior and likelihood
    let log_prob = ctx.log_prob();
    assert!(log_prob < 0.0); // Should be negative
}

#[test]
#[ignore = "Forward sampling API is being redesigned"]
#[allow(clippy::unimplemented)]
fn test_forward_sampling() {
    // This test will be re-enabled once the forward sampling API is finalized
    unimplemented!("Forward sampling API is being redesigned");
}

#[test]
#[ignore = "Inference helper API is being redesigned"]
#[allow(clippy::unimplemented)]
fn test_infer_helper() {
    // This test will be re-enabled once the inference helper API is finalized
    unimplemented!("Inference helper API is being redesigned");
}

#[test]
fn test_mcmc_basic() {
    let mcmc = MetropolisHastings::new(0.1).unwrap();
    let config = MCMCConfig::new().chains(2).warmup(100).samples(200).seed(Some(42));

    let result = mcmc
        .sample(
            |ctx: &mut MCMCContext| {
                let theta = ctx.sample("theta", &normal(0.0, 1.0))?;
                Ok(theta)
            },
            config,
        )
        .unwrap();

    // Check we got the right number of samples (2 chains × 200 samples each)
    assert_eq!(result.samples.len(), 400);

    // Check diagnostics
    assert!(result.diagnostics.r_hat > 0.0);
    assert!(result.diagnostics.ess > 0.0);
}

#[test]
fn test_mcmc_with_observation() {
    let mcmc = MetropolisHastings::new(0.5).unwrap();
    let config = MCMCConfig::new().chains(2).warmup(1000).samples(2000).seed(Some(12345));

    // Simple Normal-Normal conjugate model
    let result = mcmc
        .sample(
            |ctx: &mut MCMCContext| {
                let theta = ctx.sample("theta", &normal(0.0, 2.0))?;
                ctx.observe("data", &normal(theta, 1.0), 2.0)?;
                Ok(theta)
            },
            config,
        )
        .unwrap();

    // With prior N(0, 2) and observation N(theta, 1) = 2,
    // the posterior should be approximately N(1.6, sqrt(0.8))
    let mean = result.samples.iter().sum::<f64>() / result.samples.len() as f64;
    assert_relative_eq!(mean, 1.6, epsilon = 0.15);
}

#[test]
fn test_hierarchical_addresses() {
    let mut ctx = MCMCContext::new();

    // Use hierarchical addresses
    ctx.enter_scope("group1");
    let x1 = ctx.sample("x", &normal(0.0, 1.0)).unwrap();
    ctx.exit_scope();

    ctx.enter_scope("group2");
    let x2 = ctx.sample("x", &normal(0.0, 1.0)).unwrap();
    ctx.exit_scope();

    // Should be different samples despite same name
    assert!((x1 - x2).abs() > 1e-10);
}

#[test]
fn test_reproducibility_with_seed() {
    let mut ctx1 = MCMCContext::with_seed(42);
    let mut ctx2 = MCMCContext::with_seed(42);

    let x1 = ctx1.sample("x", &normal(0.0, 1.0)).unwrap();
    let x2 = ctx2.sample("x", &normal(0.0, 1.0)).unwrap();

    assert_relative_eq!(x1, x2, epsilon = 1e-15);
}
