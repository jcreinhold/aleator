//! Basic SMC tests that don't require sequential state handling
//!
//! These tests verify core SMC functionality without the complexity
//! of state-space models.

#![allow(clippy::unwrap_used, clippy::trivially_copy_pass_by_ref)]

use aleator::smc::{SMC, SMCConfig, SMCContext};
use aleator::{Context, ContextError, auto};
use aleator_core::distributions::{bernoulli, beta, normal};

/// Test SMC on independent observations (no sequential dependency)
#[test]
fn test_smc_independent_observations() {
    // Model: x ~ N(mu, 1), y ~ N(x, 0.1)
    // This is like estimating a mean from noisy observations
    fn model(
        ctx: &mut SMCContext,
        observation: &f64,
        _prev_state: Option<&f64>,
        _t: usize,
    ) -> Result<f64, ContextError> {
        // Prior on mean (same parameter estimated at each time step)
        let mean = ctx.sample(auto(), &normal(0.0, 2.0))?;

        // Each observation is independent given the mean
        ctx.observe(auto(), &normal(mean, 0.5), *observation)?;

        Ok(mean)
    }

    // Generate observations around true mean of 3.0
    let true_mean = 3.0;
    let observations: Vec<f64> = (0..10)
        .map(|_| 0.5f64.mul_add(fastrand::f64() - 0.5, true_mean))
        .collect();

    println!("True mean: {true_mean}");
    println!("Observations: {observations:?}");

    let config = SMCConfig::new(1000).resampling_threshold(0.5).seed(42);

    let smc = SMC::new();
    let result = smc.run(model, &observations, &config).unwrap();

    let estimated_mean = result.mean();
    println!("Estimated mean: {estimated_mean:.3}");

    // With 10 observations, should be quite accurate
    assert!(
        (estimated_mean - true_mean).abs() < 0.5,
        "Mean estimate error too large: {estimated_mean} vs {true_mean}"
    );
}

/// Test SMC on a simple Beta-Bernoulli model
#[test]
fn test_smc_beta_bernoulli() {
    fn model(
        ctx: &mut SMCContext,
        observation: &f64,
        _prev_state: Option<&f64>,
        _t: usize,
    ) -> Result<f64, ContextError> {
        // Prior on coin bias (same parameter at each time step)
        let bias = ctx.sample(auto(), &beta(2.0, 2.0))?;

        // Observe coin flip
        ctx.observe(auto(), &bernoulli(bias), *observation)?;

        Ok(bias)
    }

    // 6 heads, 4 tails
    let observations = vec![1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0];

    // Analytical posterior: Beta(2+6, 2+4) = Beta(8, 6)
    // Mean = 8/(8+6) = 8/14 = 0.571...
    let true_mean = 8.0 / 14.0;

    let config = SMCConfig::new(5000).resampling_threshold(0.5).seed(123);

    let smc = SMC::new();
    let result = smc.run(model, &observations, &config).unwrap();

    let estimated_mean = result.mean();
    println!("True posterior mean: {true_mean:.4}");
    println!("SMC estimate: {estimated_mean:.4}");

    assert!(
        (estimated_mean - true_mean).abs() < 0.05,
        "Posterior mean error too large: {estimated_mean} vs {true_mean}"
    );
}

/// Test that marginal likelihood is computed correctly
#[test]
fn test_smc_marginal_likelihood_simple() {
    // Model with known marginal likelihood
    // x ~ N(0, 1), y ~ N(x, 1)
    // Marginal: y ~ N(0, sqrt(2))
    fn model(
        ctx: &mut SMCContext,
        observation: &f64,
        _prev_state: Option<&f64>,
        _t: usize,
    ) -> Result<f64, ContextError> {
        let x = ctx.sample(auto(), &normal(0.0, 1.0))?;
        ctx.observe(auto(), &normal(x, 1.0), *observation)?;
        Ok(x)
    }

    let y = 1.0;
    let observations = vec![y];

    // Log p(y) = -0.5 * log(2π) - 0.5 * log(2) - y²/4
    let true_log_ml = (-0.5f64).mul_add((2.0 * std::f64::consts::PI).ln(), -(0.5 * 2.0_f64.ln())) - y * y / 4.0;

    // Run multiple times and average
    let mut estimates = Vec::new();
    for seed in 0..5 {
        let config = SMCConfig::new(10000).resampling_threshold(0.5).seed(seed);

        let smc = SMC::new();
        let result = smc.run(model, &observations, &config).unwrap();
        estimates.push(result.log_marginal_likelihood);
    }

    let mean_estimate = estimates.iter().sum::<f64>() / estimates.len() as f64;

    println!("True log ML: {true_log_ml:.4}");
    println!("SMC estimate: {mean_estimate:.4}");
    println!("Individual estimates: {estimates:?}");

    // Should be approximately unbiased (allowing for Monte Carlo error)
    assert!(
        (mean_estimate - true_log_ml).abs() < 0.2,
        "Log ML estimate biased: {mean_estimate} vs {true_log_ml}"
    );
}

/// Test weight normalization and ESS calculation
#[test]
fn test_smc_weight_normalization() {
    fn model(
        ctx: &mut SMCContext,
        observation: &f64,
        _prev_state: Option<&f64>,
        _t: usize,
    ) -> Result<f64, ContextError> {
        let x = ctx.sample(auto(), &normal(0.0, 1.0))?;

        // Very narrow observation model to create weight imbalance
        ctx.observe(auto(), &normal(x, 0.01), *observation)?;

        Ok(x)
    }

    // Observation far from prior mean
    let observations = vec![3.0];

    let config = SMCConfig::new(100).resampling_threshold(0.5).seed(42);

    let smc = SMC::new();
    let result = smc.run(model, &observations, &config).unwrap();

    // Check that weights sum to 1 (in non-log space)
    let weight_sum: f64 = result.weights().iter().sum();

    println!("Weight sum: {weight_sum}");
    println!("ESS: {}", result.final_ess());

    // Weights should be normalized
    assert!((weight_sum - 1.0).abs() < 0.01, "Weights not normalized: {weight_sum}");

    // ESS should be between 1 and N
    assert!(
        result.final_ess() >= 1.0 && result.final_ess() <= 100.0,
        "Invalid ESS: {}",
        result.final_ess()
    );
}
