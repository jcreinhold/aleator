//! Integration tests for Context API functionality.
//!
//! This module tests the Context API including:
//! - Basic context operations and sampling
//! - Bulk observation operations (`observe_many`)
//! - Hierarchical addressing and scoping

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_address::IntoAddress;
use aleator_distributions::{bernoulli, beta, gamma, normal};
use aleator_mcmc::{MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings};
use approx::assert_relative_eq;

// ==============================================================================
// Basic Context API Tests
// ==============================================================================

#[test]
fn test_context_basic_sampling() {
    let mut ctx = MCMCContext::with_seed(0);

    // Sample from normal distribution
    let x = ctx.sample("x", &normal(0.0, 1.0)).unwrap();
    assert!(x.is_finite());

    // Check log probability
    let log_prob = ctx.log_prob();
    assert!(log_prob.is_finite());
}

#[test]
fn test_context_with_observation() {
    let mut ctx = MCMCContext::with_seed(1);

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
    let config = MCMCConfig::new()
        .with_chains(2)
        .with_warmup(100)
        .with_samples(200)
        .with_seed(Some(42));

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
    assert_eq!(result.samples().len(), 400);

    // Check diagnostics
    assert!(result.r_hat() > 0.0);
    assert!(result.ess() > 0.0);
}

#[test]
fn test_mcmc_with_observation() {
    let mcmc = MetropolisHastings::new(0.5).unwrap();
    let config = MCMCConfig::new()
        .with_chains(2)
        .with_warmup(1000)
        .with_samples(2000)
        .with_seed(Some(12345));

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
    let mean = result.samples().iter().sum::<f64>() / result.samples().len() as f64;
    assert_relative_eq!(mean, 1.6, epsilon = 0.15);
}

#[test]
fn test_hierarchical_addresses() {
    let mut ctx = MCMCContext::with_seed(2);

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

// ==============================================================================
// Bulk Observation Tests (observe_many)
// ==============================================================================

/// Test that `observe_many` produces the same results as individual observations.
#[test]
fn test_observe_many_correctness() {
    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let distribution = normal(3.0, 1.0);

    // Individual observations
    let mut ctx1 = MCMCContext::with_seed(42);
    for (i, &value) in data.iter().enumerate() {
        ctx1.observe(format!("obs_{i}"), &distribution, value).unwrap();
    }
    let individual_log_prob = ctx1.log_prob();

    // Many observations
    let mut ctx2 = MCMCContext::with_seed(42);
    ctx2.observe_many("obs", &distribution, &data).unwrap();
    let many_log_prob = ctx2.log_prob();

    // Should produce identical results
    assert!(
        (individual_log_prob - many_log_prob).abs() < 1e-10,
        "Individual: {individual_log_prob}, Many: {many_log_prob}"
    );
}

/// Test `observe_many` with in-place replay.
#[test]
fn test_observe_many_replay() {
    let data = vec![1.5, 2.5, 3.5, 4.5, 5.5];

    // Initial run
    let mut ctx = MCMCContext::with_seed(123);
    let mu = ctx.sample("mu", &normal(0.0, 10.0)).unwrap();
    ctx.observe_many("obs", &normal(mu, 1.0), &data).unwrap();

    let initial_log_prob = ctx.log_prob();
    let mut trace = ctx.clone_trace();

    // Replay with different mu
    trace.update_value(&"mu".into_address(), 3.0, 0.0).unwrap(); // dummy log_prob

    let mut replay_ctx = MCMCContext::with_seed(321);

    // Use the new safe replay API
    let (updated_trace, ()) = replay_ctx
        .replay_with_trace_inplace(trace, |ctx| {
            // Re-run the model
            let mu = ctx.sample("mu", &normal(0.0, 10.0))?;
            assert!((mu - 3.0).abs() < 1e-10);
            ctx.observe_many("obs", &normal(mu, 1.0), &data)?;
            Ok(())
        })
        .unwrap();

    // Check that log prob was updated
    let new_log_prob = updated_trace.total_log_prob();
    assert!(
        (initial_log_prob - new_log_prob).abs() > 0.1,
        "Log prob should have changed"
    );
}

/// Test `observe_many` with large dataset.
#[test]
fn test_observe_many_performance() {
    use std::time::Instant;

    // Generate large dataset
    let n = 10_000;
    let data: Vec<f64> = (0..n).map(|i| f64::from(i) / 100.0).collect();
    let distribution = normal(50.0, 10.0);

    // Time individual observations
    let mut ctx1 = MCMCContext::with_seed(9);
    let start = Instant::now();
    for (i, &value) in data.iter().enumerate() {
        ctx1.observe(format!("obs_{i}"), &distribution, value).unwrap();
    }
    let individual_time = start.elapsed();

    // Time many observations
    let mut ctx2 = MCMCContext::with_seed(8);
    let start = Instant::now();
    ctx2.observe_many("obs", &distribution, &data).unwrap();
    let many_time = start.elapsed();

    // Verify correctness
    assert!((ctx1.log_prob() - ctx2.log_prob()).abs() < 1e-6, "Results should match");

    // Many should be faster (though in tests this might not always be true due to overhead)
    println!(
        "Individual: {:?}, Many: {:?}, Speedup: {:.2}x",
        individual_time,
        many_time,
        individual_time.as_secs_f64() / many_time.as_secs_f64()
    );
}

/// Test empty `observe_many`.
#[test]
fn test_empty_observe_many() {
    let mut ctx = MCMCContext::with_seed(7);
    let empty_data: Vec<f64> = vec![];

    // Should handle empty data gracefully
    ctx.observe_many("obs", &normal(0.0, 1.0), &empty_data).unwrap();

    // Log prob should be 0 (no observations)
    assert!((ctx.log_prob() - 0.0).abs() < 1e-10);
}

/// Test `observe_many` with hierarchical model.
#[test]
fn test_observe_many_hierarchical() {
    // Group data
    let group1 = vec![1.0, 1.5, 2.0];
    let group2 = vec![4.0, 4.5, 5.0];
    let group3 = vec![7.0, 7.5, 8.0];

    let mut ctx = MCMCContext::with_seed(456);

    // Hyperprior
    let global_mu = ctx.sample("global_mu", &normal(0.0, 10.0)).unwrap();
    let global_sigma = ctx.sample("global_sigma", &gamma(2.0, 2.0)).unwrap();

    // Group parameters
    let mu1 = ctx.sample("mu1", &normal(global_mu, global_sigma)).unwrap();
    let mu2 = ctx.sample("mu2", &normal(global_mu, global_sigma)).unwrap();
    let mu3 = ctx.sample("mu3", &normal(global_mu, global_sigma)).unwrap();

    // Many observations per group
    ctx.observe_many("group1", &normal(mu1, 1.0), &group1).unwrap();
    ctx.observe_many("group2", &normal(mu2, 1.0), &group2).unwrap();
    ctx.observe_many("group3", &normal(mu3, 1.0), &group3).unwrap();

    // Should have valid log probability
    let log_prob = ctx.log_prob();
    assert!(log_prob.is_finite());
    assert!(log_prob < 0.0); // Should be negative for typical data
}
