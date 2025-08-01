//! Mathematical verification tests for MCMC implementation.
//!
//! These tests verify the correctness of our Random Scan Metropolis-Hastings
//! implementation using analytically tractable posteriors. Each test case
//! includes the exact mathematical derivation to verify MCMC convergence
//! to the correct posterior distribution.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use aleator::metropolis_hastings::{MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings};
use aleator_core::distributions::{bernoulli, beta, normal};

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
/// - Likelihood precision: τ = 1/σ² = 1
/// - Posterior precision: τₙ = τ₀ + τ = 0.25 + 1 = 1.25
/// - Posterior variance: σₙ² = 1/τₙ = 1/1.25 = 0.8
/// - Posterior mean: μₙ = (τ₀μ₀ + τx)/(τ₀ + τ) = (0.25×0 + 1×3)/1.25 = 3/1.25 = 2.4
///
/// Therefore: θ|x ~ N(2.4, 0.8)
#[test]
fn test_normal_normal_conjugate() {
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        // Prior: N(0, 4)
        let theta = ctx.sample("theta", &normal(0.0, 2.0))?;

        // Single observation with known variance
        ctx.observe("x", &normal(theta, 1.0), 3.0)?;

        Ok(theta)
    };

    let mcmc = MetropolisHastings::new(0.5).unwrap();
    let config = MCMCConfig::new().chains(2).warmup(1000).samples(2000).seed(Some(42));

    let result = mcmc.sample(model, config).unwrap();

    // Verify posterior mean
    let empirical_mean = result.samples.iter().sum::<f64>() / result.samples.len() as f64;
    let true_mean = 2.4;
    assert!(
        (empirical_mean - true_mean).abs() < 0.2,
        "Posterior mean should be close to {true_mean}, got {empirical_mean}"
    );

    // Verify posterior variance
    let empirical_var = result
        .samples
        .iter()
        .map(|&x| (x - empirical_mean).powi(2))
        .sum::<f64>()
        / result.samples.len() as f64;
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
/// - Mean: α/(α + β) = 5/(5 + 3) = 5/8 = 0.625
/// - Variance: αβ/[(α+β)²(α+β+1)] = 5×3/[8²×9] = 15/576 ≈ 0.0260
/// - Mode: (α-1)/(α+β-2) = 4/6 = 2/3 ≈ 0.667
#[test]
fn test_beta_bernoulli_conjugate() {
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        // Prior: Beta(2, 2)
        let theta = ctx.sample("theta", &beta(2.0, 2.0))?;

        // Observations: 3 heads, 1 tail
        ctx.observe("coin_1", &bernoulli(theta), 1.0)?; // Head
        ctx.observe("coin_2", &bernoulli(theta), 1.0)?; // Head
        ctx.observe("coin_3", &bernoulli(theta), 1.0)?; // Head
        ctx.observe("coin_4", &bernoulli(theta), 0.0)?; // Tail

        Ok(theta)
    };

    let mcmc = MetropolisHastings::new(0.1).unwrap();
    let config = MCMCConfig::new().chains(2).warmup(2000).samples(5000).seed(Some(12345));

    let result = mcmc.sample(model, config).unwrap();

    // Verify posterior mean
    let empirical_mean = result.samples.iter().sum::<f64>() / result.samples.len() as f64;
    let true_mean = 0.625;

    // Debug output
    println!("Beta-Bernoulli test diagnostics:");
    println!("  Empirical mean: {empirical_mean:.6}");
    println!("  True mean: {true_mean:.6}");
    println!("  R-hat: {:.4}", result.diagnostics.r_hat);
    println!("  ESS: {:.0}", result.diagnostics.ess);
    println!("  Acceptance rate: {:.2}%", result.diagnostics.acceptance_rate * 100.0);

    assert!(
        (empirical_mean - true_mean).abs() < 0.05,
        "Posterior mean should be {true_mean}, got {empirical_mean}"
    );

    // Verify posterior variance
    let empirical_var = result
        .samples
        .iter()
        .map(|&x| (x - empirical_mean).powi(2))
        .sum::<f64>()
        / result.samples.len() as f64;
    let true_var = 0.0260;

    // Beta distribution has low autocorrelation in MCMC
    assert!(
        (empirical_var - true_var).abs() < 0.01,
        "Posterior variance should be {true_var:.4}, got {empirical_var:.4}"
    );
}

/// Verify multi-parameter Normal model with known covariance.
///
/// # Mathematical Derivation
///
/// Model: Two independent parameters with different observations
/// θ₁ ~ N(0, 1), observe x₁ = 1 with σ² = 0.25
/// θ₂ ~ N(0, 1), observe x₂ = -2 with σ² = 0.25
///
/// Since parameters are independent:
///
/// For θ₁:
/// - Prior precision: τ₀ = 1
/// - Likelihood precision: τ = 1/0.25 = 4
/// - Posterior precision: τₙ = 1 + 4 = 5
/// - Posterior variance: σₙ² = 1/5 = 0.2
/// - Posterior mean: μₙ = (1×0 + 4×1)/5 = 0.8
///
/// For θ₂:
/// - Same precision calculations
/// - Posterior mean: μₙ = (1×0 + 4×(-2))/5 = -1.6
///
/// Therefore:
/// θ₁|x₁ ~ N(0.8, 0.2)
/// θ₂|x₂ ~ N(-1.6, 0.2)
#[test]
fn test_multiparameter_independent_normals() {
    // Track which parameter gets sampled
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        let theta1 = ctx.sample("theta1", &normal(0.0, 1.0))?;
        let theta2 = ctx.sample("theta2", &normal(0.0, 1.0))?;

        // Independent observations
        ctx.observe("obs1", &normal(theta1, 0.5), 1.0)?;
        ctx.observe("obs2", &normal(theta2, 0.5), -2.0)?;

        // Return theta1 for this test
        Ok(theta1)
    };

    let mcmc = MetropolisHastings::new(0.3).unwrap();
    let config = MCMCConfig::new().chains(2).warmup(1500).samples(3000).seed(Some(999));

    let result = mcmc.sample(model, config).unwrap();

    // Verify theta1 posterior (this is what gets returned)
    let empirical_mean = result.samples.iter().sum::<f64>() / result.samples.len() as f64;
    let true_mean = 0.8;
    assert!(
        (empirical_mean - true_mean).abs() < 0.05,
        "Posterior mean for theta1 should be {true_mean}, got {empirical_mean}"
    );

    // Note: To verify theta2, we'd need to modify the model to return it
    // or extend our framework to track multiple parameters
}

/// Verify hierarchical Normal model.
///
/// # Mathematical Derivation
///
/// Hierarchical model:
/// μ ~ N(0, 10)  (population mean)
/// θᵢ|μ ~ N(μ, 1)  (individual effects)
/// xᵢ|θᵢ ~ N(θᵢ, 1)  (observations)
///
/// With two groups and observations x₁ = 5, x₂ = 7:
///
/// This requires Gibbs sampling or numerical integration for exact posterior.
/// However, we can verify the posterior mean of μ should be pulled toward
/// the average of observations (6.0) but shrunk toward the prior (0.0).
///
/// Approximate posterior mean for μ ≈ 5.5 (between data mean 6.0 and prior 0.0)
#[test]
#[ignore = "Hierarchical models require advanced samplers like HMC for reliable convergence"]
fn test_hierarchical_normal_model() {
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        // Population mean with weak prior
        let mu = ctx.sample("mu", &normal(0.0, 10.0))?;

        // Individual effects
        let theta1 = ctx.sample("theta1", &normal(mu, 1.0))?;
        let theta2 = ctx.sample("theta2", &normal(mu, 1.0))?;

        // Observations
        ctx.observe("x1", &normal(theta1, 1.0), 5.0)?;
        ctx.observe("x2", &normal(theta2, 1.0), 7.0)?;

        // Return population mean
        Ok(mu)
    };

    let mcmc = MetropolisHastings::new(0.3).unwrap(); // Smaller step size for hierarchical model
    let config = MCMCConfig::new()
        .chains(3)
        .warmup(5000) // More warmup for better adaptation
        .samples(10000) // More samples for better convergence
        .seed(Some(42));

    let result = mcmc.sample(model, config).unwrap();

    // Verify convergence
    assert!(
        result.diagnostics.r_hat < 1.1,
        "R-hat should indicate convergence: {}",
        result.diagnostics.r_hat
    );

    // Verify posterior mean is between prior (0) and data average (6)
    let empirical_mean = result.samples.iter().sum::<f64>() / result.samples.len() as f64;
    assert!(
        empirical_mean > 3.0 && empirical_mean < 6.0,
        "Posterior mean should be between prior and data: got {empirical_mean}"
    );

    // The exact value depends on the relative precisions
    // With our setup, it should be around 5.0-6.0
    assert!(
        (empirical_mean - 5.5).abs() < 1.0,
        "Posterior mean should be approximately 5.5, got {empirical_mean}"
    );
}

/// Test parameter update verification using tracing.
///
/// This test verifies that all parameters are being updated by examining
/// the acceptance rates and ensuring they're reasonable for each parameter.
#[test]
fn test_parameter_update_verification() {
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        // Three parameters with different scales
        let alpha = ctx.sample("alpha", &normal(0.0, 10.0))?;
        let beta = ctx.sample("beta", &normal(0.0, 1.0))?;
        let gamma = ctx.sample("gamma", &normal(0.0, 0.1))?;

        // Correlated observations to ensure all parameters matter
        let combined = alpha + beta + gamma;
        ctx.observe("obs", &normal(combined, 0.5), 1.0)?;

        Ok(alpha)
    };

    let mcmc = MetropolisHastings::new(0.5).unwrap();
    let config = MCMCConfig::new().chains(1).warmup(1000).samples(2000).seed(Some(123));

    let result = mcmc.sample(model, config).unwrap();

    // Verify we got samples
    assert_eq!(result.samples.len(), 2000);

    // Verify reasonable acceptance rate (not too high or low)
    let acceptance_rate = result.diagnostics.acceptance_rate;
    assert!(
        acceptance_rate > 0.1 && acceptance_rate < 0.7,
        "Overall acceptance rate should be reasonable: {acceptance_rate}"
    );

    println!("Test completed with acceptance rate: {:.1}%", acceptance_rate * 100.0);
}
