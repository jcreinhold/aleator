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

use aleator_distributions::distribution::{bernoulli, beta, gamma, normal};
use aleator_mcmc::prelude::*;
use aleator_model::Context;
use approx::assert_relative_eq;

// ==============================================================================
// Basic Context API Tests
// ==============================================================================

#[test]
fn test_context_basic_sampling() {
    let mut ctx = MCMCContext::with_seed(0);

    // Sample from normal distribution
    let x = ctx.sample(&normal(0.0, 1.0)).unwrap();
    assert!(x.is_finite());

    // Check log probability
    let log_prob = ctx.log_prob();
    assert!(log_prob.is_finite());
}

#[test]
fn test_context_with_observation() {
    let mut ctx = MCMCContext::with_seed(1);

    // Sample and observe
    let theta = ctx.sample(&beta(2.0, 2.0)).unwrap();
    ctx.observe(&bernoulli(theta), 1.0).unwrap();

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
    let config = MCMCConfig::new()
        .with_chains(2)
        .with_warmup(100)
        .with_samples(200)
        .with_seed(Some(42));

    let result = mcmc(
        |ctx: &mut MCMCContext| {
            let _theta = ctx.sample(&normal(0.0, 1.0))?;
            Ok(())
        },
        config,
    )
    .expect("MCMC failed");

    // Check we got the right number of samples (2 chains × 200 samples each)
    assert_eq!(result.parameter_at(0).unwrap_or(&[]).len(), 400);

    // Check diagnostics
    assert!(result.r_hat() > 0.0);
    assert!(result.ess() > 0.0);
}

#[test]
fn test_mcmc_with_observation() {
    let config = MCMCConfig::new()
        .with_chains(2)
        .with_warmup(1000)
        .with_samples(2000)
        .with_seed(Some(12345));

    // Simple Normal-Normal conjugate model
    let result = mcmc(
        |ctx: &mut MCMCContext| {
            let theta = ctx.sample(&normal(0.0, 2.0))?;
            ctx.observe(&normal(theta, 1.0), 2.0)?;
            Ok(())
        },
        config,
    )
    .unwrap();

    // With prior N(0, 2) and observation N(theta, 1) = 2,
    // the posterior should be approximately N(1.6, sqrt(0.8))
    let params = result.parameter_at(0).unwrap_or(&[]);
    let mean = params.iter().sum::<f64>() / params.len() as f64;
    assert_relative_eq!(mean, 1.6, epsilon = 0.15);
}

#[test]
fn test_indexed_addresses() {
    let mut ctx = MCMCContext::with_seed(2);

    // Use indexed addresses instead of hierarchical
    let x1 = ctx.sample(&normal(0.0, 1.0)).unwrap();
    let x2 = ctx.sample(&normal(0.0, 1.0)).unwrap();

    // Should be different samples with different indices
    assert!((x1 - x2).abs() > 1e-10);
}

#[test]
fn test_reproducibility_with_seed() {
    let mut ctx1 = MCMCContext::with_seed(42);
    let mut ctx2 = MCMCContext::with_seed(42);

    let x1 = ctx1.sample(&normal(0.0, 1.0)).unwrap();
    let x2 = ctx2.sample(&normal(0.0, 1.0)).unwrap();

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
    for &value in &data {
        ctx1.observe(&distribution, value).unwrap();
    }
    let individual_log_prob = ctx1.log_prob();

    // Many observations
    let mut ctx2 = MCMCContext::with_seed(42);
    ctx2.observe_many(&distribution, &data).unwrap();
    let many_log_prob = ctx2.log_prob();

    // Should produce identical results
    assert!(
        (individual_log_prob - many_log_prob).abs() < 1e-10,
        "Individual: {individual_log_prob}, Many: {many_log_prob}"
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
    for &value in &data {
        ctx1.observe(&distribution, value).unwrap();
    }
    let individual_time = start.elapsed();

    // Time many observations
    let mut ctx2 = MCMCContext::with_seed(8);
    let start = Instant::now();
    ctx2.observe_many(&distribution, &data).unwrap();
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
    ctx.observe_many(&normal(0.0, 1.0), &empty_data).unwrap();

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
    let global_mu = ctx.sample(&normal(0.0, 10.0)).unwrap();
    let global_sigma = ctx.sample(&gamma(2.0, 2.0)).unwrap();

    // Group parameters
    let mu1 = ctx.sample(&normal(global_mu, global_sigma)).unwrap();
    let mu2 = ctx.sample(&normal(global_mu, global_sigma)).unwrap();
    let mu3 = ctx.sample(&normal(global_mu, global_sigma)).unwrap();

    // Many observations per group
    ctx.observe_many(&normal(mu1, 1.0), &group1).unwrap();
    ctx.observe_many(&normal(mu2, 1.0), &group2).unwrap();
    ctx.observe_many(&normal(mu3, 1.0), &group3).unwrap();

    // Should have valid log probability
    let log_prob = ctx.log_prob();
    assert!(log_prob.is_finite());
    assert!(log_prob < 0.0); // Should be negative for typical data
}
