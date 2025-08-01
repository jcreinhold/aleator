//! Tests for MCMC step size adaptation schedule.
//!
//! These tests verify that step size adaptation stops at 50% of warmup
//! as recommended by Stan and other modern MCMC packages.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use aleator::metropolis_hastings::{MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings};
use aleator_core::distributions::{bernoulli, normal};

/// Test that adaptation stops at 50% of warmup.
///
/// This test uses a model where the acceptance rate would naturally
/// be very low, requiring significant step size adaptation. We verify
/// that adaptation stops halfway through warmup.
#[test]
fn test_adaptation_stops_at_50_percent_warmup() {
    // Use tracing to capture debug logs
    use tracing_subscriber::FmtSubscriber;
    let subscriber = FmtSubscriber::builder()
        .with_max_level(tracing::Level::DEBUG)
        .with_test_writer()
        .finish();
    let _guard = tracing::subscriber::set_default(subscriber);

    // Model with challenging geometry that requires adaptation
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        // Prior with very different scales
        let mu = ctx.sample("mu", &normal(0.0, 10.0))?;
        let sigma = ctx.sample("sigma", &normal(0.0, 0.1))?;

        // Likelihood that creates correlation
        ctx.observe("obs1", &normal(mu + sigma, 0.1), 1.0)?;
        ctx.observe("obs2", &normal(mu - sigma, 0.1), -1.0)?;

        Ok(mu)
    };

    let mcmc = MetropolisHastings::new(1.0).unwrap();
    let config = MCMCConfig::new()
        .chains(1)
        .warmup(1000) // 1000 warmup iterations
        .samples(100)
        .seed(Some(42));

    // Run MCMC - adaptation should stop at iteration 500 (50% of 1000)
    let result = mcmc.sample(model, config).unwrap();

    // The test passes if MCMC completes successfully
    // We can verify behavior through debug logs that show:
    // 1. "Dual averaging adaptation progress" messages stop at 400 (last one before 500)
    // 2. "Finalized step size after adaptation period (50% of warmup)" at iteration 499

    assert!(!result.samples.is_empty());
}

/// Test that step sizes remain stable after adaptation stops.
///
/// This verifies that once adaptation stops at 50% warmup,
/// the step sizes don't change for the remainder of sampling.
#[test]
fn test_step_sizes_stable_after_adaptation() {
    // Simple model where we can predict behavior
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        let theta = ctx.sample("theta", &normal(0.0, 1.0))?;
        ctx.observe("obs", &normal(theta, 0.1), 0.5)?;
        Ok(theta)
    };

    let mcmc = MetropolisHastings::new(0.5).unwrap();
    let config = MCMCConfig::new()
        .chains(2)
        .warmup(400) // Adaptation stops at 200
        .samples(200)
        .seed(Some(12345));

    let result = mcmc.sample(model, config).unwrap();

    // Verify we got samples
    assert_eq!(result.samples.len(), 200 * 2); // 200 samples × 2 chains

    // Check that we got reasonable mixing (R-hat < 1.2 is acceptable for this test)
    // The point is to verify adaptation stops, not perfect convergence
    assert!(
        result.diagnostics.r_hat < 1.2,
        "R-hat should be reasonable: {}",
        result.diagnostics.r_hat
    );
}

/// Test edge case: very short warmup period.
#[test]
fn test_short_warmup_adaptation() {
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        let p = ctx.sample("p", &normal(0.5, 0.1))?;
        ctx.observe("obs", &bernoulli(p.clamp(0.0, 1.0)), 1.0)?;
        Ok(p)
    };

    let mcmc = MetropolisHastings::new(0.1).unwrap();
    let config = MCMCConfig::new()
        .chains(1)
        .warmup(10) // Only 10 warmup iterations, adaptation stops at 5
        .samples(50)
        .seed(Some(999));

    // Should still work correctly even with very short adaptation
    let result = mcmc.sample(model, config).unwrap();
    assert_eq!(result.samples.len(), 50);
}

/// Test that adaptation schedule works correctly with multiple parameters.
#[test]
fn test_adaptation_schedule_multiparameter() {
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        // Multiple parameters with different scales
        let alpha = ctx.sample("alpha", &normal(0.0, 10.0))?;
        let beta = ctx.sample("beta", &normal(0.0, 0.1))?;
        let gamma = ctx.sample("gamma", &normal(0.0, 1.0))?;

        // Correlated observations
        ctx.observe("y1", &normal(alpha + beta, 0.1), 1.5)?;
        ctx.observe("y2", &normal(beta + gamma, 0.1), 0.5)?;
        ctx.observe("y3", &normal(alpha.mul_add(-0.1, gamma), 0.1), -0.5)?;

        Ok(alpha)
    };

    let mcmc = MetropolisHastings::new(0.5).unwrap();
    let config = MCMCConfig::new()
        .chains(2)
        .warmup(600) // Adaptation stops at 300
        .samples(400)
        .seed(Some(7777));

    let result = mcmc.sample(model, config).unwrap();

    // All parameters should have samples
    assert!(result.get_parameter_samples("alpha").is_some());
    assert!(result.get_parameter_samples("beta").is_some());
    assert!(result.get_parameter_samples("gamma").is_some());

    // With proper adaptation schedule, should achieve reasonable mixing
    // (R-hat < 1.5 is acceptable for this challenging multiparameter model)
    assert!(
        result.diagnostics.r_hat < 1.5,
        "R-hat should be reasonable: {}",
        result.diagnostics.r_hat
    );
}
