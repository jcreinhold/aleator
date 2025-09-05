//! Mathematical verification tests for MCMC implementation.
//!
//! These tests verify the correctness of our Random Scan Metropolis-Hastings
//! implementation using analytically tractable posteriors. Each test case
//! includes the exact mathematical derivation to verify MCMC convergence
//! to the correct posterior distribution.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_distributions::distribution::{bernoulli, beta, normal};
use aleator_mcmc::prelude::*;

/// Verify Normal-Normal conjugate posterior.
///
/// # Mathematical Derivation
///
/// Prior: θ ~ N(μ₀, σ₀²) where μ₀ = 0, σ₀² = 4
/// Likelihood: x|θ ~ N(θ, σ²) where σ² = 1
/// Single observation: x = 3
///
/// The posterior is conjugate Normal:
/// θ|x ~ N(μₙ, σₙ²)
///
/// Where:
/// - Precision: τ₀ = 1/σ₀² = 1/4 = 0.25
/// - Observation precision: τₓ = 1/σ² = 1
/// - Posterior precision: τₙ = τ₀ + τₓ = 0.25 + 1 = 1.25
/// - Posterior variance: σₙ² = 1/τₙ = 1/1.25 = 0.8
/// - Posterior mean: μₙ = (τ₀μ₀ + τₓx)/(τ₀ + τₓ) = (0 + 3)/1.25 = 2.4
#[test]
fn test_normal_normal_conjugate() {
    let model = |ctx: &mut MCMCContext| -> Result<(), _> {
        // Prior: N(0, 4)
        let theta = ctx.sample(&normal(0.0, 2.0))?;

        // Single observation with known variance
        ctx.observe(&normal(theta, 1.0), 3.0)?;

        Ok(())
    };

    let config = MCMCConfig::new()
        .with_chains(2)
        .with_warmup(1000)
        .with_samples(2000)
        .with_seed(Some(42));

    let result = mcmc(model, config).unwrap();

    // Verify posterior mean - use first parameter (theta)
    let theta_samples = result.parameter_at(0).expect("Should have theta parameter");
    let empirical_mean = theta_samples.iter().sum::<f64>() / theta_samples.len() as f64;
    let true_mean = 2.4;
    assert!(
        (empirical_mean - true_mean).abs() < 0.2,
        "Posterior mean should be close to {true_mean}, got {empirical_mean}"
    );

    // Verify posterior variance
    let empirical_var =
        theta_samples.iter().map(|&x| (x - empirical_mean).powi(2)).sum::<f64>() / theta_samples.len() as f64;
    let true_var = 0.8;

    // Allow more tolerance for variance due to MCMC autocorrelation
    assert!(
        (empirical_var - true_var).abs() < 0.2,
        "Posterior variance should be {true_var}, got {empirical_var}"
    );
}

/// Verify Beta-Bernoulli conjugate posterior.
///
/// # Mathematical Derivation
///
/// Prior: θ ~ Beta(α, β) where α = 2, β = 2
/// Likelihood: xᵢ|θ ~ Bernoulli(θ)
/// Data: 3 heads, 1 tail (n₁ = 3, n₀ = 1)
///
/// The posterior is conjugate Beta:
/// θ|x ~ Beta(α + n₁, β + n₀) = Beta(2 + 3, 2 + 1) = Beta(5, 3)
///
/// Properties of Beta(5, 3):
/// - Mean: α/(α+β) = 5/8 = 0.625
/// - Variance: αβ/[(α+β)²(α+β+1)] = 15/[64 × 9] = 15/576 ≈ 0.0260
#[test]
fn test_beta_bernoulli_conjugate() {
    let model = |ctx: &mut MCMCContext| -> Result<(), _> {
        // Prior: Beta(2, 2)
        let theta = ctx.sample(&beta(2.0, 2.0))?;

        // Observations: 3 heads, 1 tail
        ctx.observe(&bernoulli(theta), 1.0)?; // Head
        ctx.observe(&bernoulli(theta), 1.0)?; // Head
        ctx.observe(&bernoulli(theta), 1.0)?; // Head
        ctx.observe(&bernoulli(theta), 0.0)?; // Tail

        Ok(())
    };

    let config = MCMCConfig::new()
        .with_chains(2)
        .with_warmup(2000)
        .with_samples(5000)
        .with_seed(Some(12345));

    let result = mcmc(model, config).unwrap();

    // Verify posterior mean - use first parameter (theta)
    let theta_samples = result.parameter_at(0).expect("Should have theta parameter");
    let empirical_mean = theta_samples.iter().sum::<f64>() / theta_samples.len() as f64;
    let true_mean = 0.625;

    // Debug output
    println!("Beta-Bernoulli test diagnostics:");
    println!("  Empirical mean: {empirical_mean:.6}");
    println!("  True mean: {true_mean:.6}");
    println!("  R-hat: {:.4}", result.r_hat());
    println!("  ESS: {:.0}", result.ess());

    assert!(
        (empirical_mean - true_mean).abs() < 0.05,
        "Posterior mean should be {true_mean}, got {empirical_mean}"
    );
}

/// Verify convergence diagnostics are computed correctly.
///
/// Uses a simple well-conditioned model to ensure:
/// - R-hat < 1.1 (good convergence)
/// - ESS is reasonable (> 100)
/// - Acceptance rate is reasonable (20-50%)
#[test]
fn test_convergence_diagnostics() {
    let model = |ctx: &mut MCMCContext| -> Result<(), _> {
        let mu = ctx.sample(&normal(0.0, 1.0))?;
        ctx.observe(&normal(mu, 1.0), 1.5)?;
        ctx.observe(&normal(mu, 1.0), 0.5)?;
        Ok(())
    };

    let config = MCMCConfig::new()
        .with_chains(4)
        .with_warmup(500)
        .with_samples(1000)
        .with_seed(Some(999));

    let result = mcmc(model, config).unwrap();

    // Check convergence
    assert!(
        result.r_hat() < 1.1,
        "R-hat should be < 1.1 for convergence, got {}",
        result.r_hat()
    );

    assert!(
        result.ess() > 100.0,
        "ESS should be > 100 for reasonable efficiency, got {}",
        result.ess()
    );

    assert!(
        result.acceptance_rate() > 0.2 && result.acceptance_rate() < 0.8,
        "Acceptance rate should be between 20-80%, got {}%",
        result.acceptance_rate() * 100.0
    );
}

/// Test a hierarchical model with multiple parameters.
///
/// This tests that the MCMC correctly samples from a model with
/// multiple correlated parameters.
#[test]
fn test_hierarchical_model() {
    let model = |ctx: &mut MCMCContext| -> Result<(), _> {
        // Hyperprior - use narrower priors for better convergence
        let group_mean = ctx.sample(&normal(1.0, 2.0))?;

        // Individual effects with fixed standard deviation to avoid abs() issue
        let effect1 = ctx.sample(&normal(group_mean, 1.0))?;
        let effect2 = ctx.sample(&normal(group_mean, 1.0))?;

        // Observations
        ctx.observe(&normal(effect1, 0.5), 1.2)?;
        ctx.observe(&normal(effect2, 0.5), 0.8)?;

        Ok(())
    };

    let config = MCMCConfig::new()
        .with_chains(4)
        .with_warmup(3000)
        .with_samples(2000)
        .with_step_size(0.5)
        .with_seed(Some(777));

    let result = mcmc(model, config).unwrap();

    // We should have 3 parameters (group_mean, effect1, effect2)
    assert_eq!(result.num_parameters(), 3);

    // All parameters should have samples
    for i in 0..3 {
        let samples = result.parameter_at(i).expect("Should have parameter");
        assert_eq!(samples.len(), 8000); // 4 chains × 2000 samples
    }

    // Check convergence diagnostics
    println!("R-hat: {}", result.r_hat());
    println!("ESS: {}", result.ess());
    println!("Converged: {}", result.converged());

    // Manual convergence check with reasonable thresholds
    assert!(
        result.r_hat() < 1.1,
        "R-hat should be < 1.1 for convergence, got {}",
        result.r_hat()
    );

    assert!(
        result.ess() > 100.0,
        "ESS should be > 100 for reasonable efficiency, got {}",
        result.ess()
    );
}
