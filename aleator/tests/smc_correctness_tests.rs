//! Correctness tests for Sequential Monte Carlo implementation
//!
//! These tests verify mathematical correctness by comparing SMC results
//! to known analytical solutions or other inference methods.

#![allow(clippy::unwrap_used, clippy::trivially_copy_pass_by_ref)]

use aleator::smc::{SMC, SMCConfig, SMCContext};
use aleator::{Context, ContextError, auto};
use aleator_core::distributions::{bernoulli, beta, normal};

/// Test SMC on a simple coin flip model where we can compute the exact posterior
#[test]
fn test_smc_coin_flip_posterior() {
    // Model: Beta-Bernoulli conjugate pair
    // Prior: Beta(1, 1) = Uniform(0, 1)
    // Likelihood: Bernoulli(p)
    // Posterior after observing k heads in n flips: Beta(1 + k, 1 + n - k)

    fn coin_model(
        ctx: &mut SMCContext,
        observation: &f64,
        _prev_state: Option<&f64>,
        _t: usize,
    ) -> Result<f64, ContextError> {
        // Prior on coin bias
        let bias = ctx.sample(auto(), &beta(1.0, 1.0))?;

        // Observe coin flip
        ctx.observe(auto(), &bernoulli(bias), *observation)?;

        Ok(bias)
    }

    // Generate observations: 7 heads, 3 tails
    let observations: Vec<f64> = vec![1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    let n_heads = 7.0;
    let n_total = 10.0;

    // True posterior is Beta(1 + 7, 1 + 3) = Beta(8, 4)
    // Mean = 8 / (8 + 4) = 8 / 12 = 2/3
    let true_posterior_mean = (1.0 + n_heads) / (2.0 + n_total);
    let true_posterior_var = (8.0 * 4.0) / ((12.0 * 12.0) * 13.0); // Beta variance formula

    // Run SMC with many particles for accuracy
    let config = SMCConfig::new(5000).resampling_threshold(0.5).seed(42);

    let smc = SMC::new();
    let result = smc.run(coin_model, &observations, &config).unwrap();

    // Check posterior mean estimate
    let estimated_mean = result.mean();
    let mean_error = (estimated_mean - true_posterior_mean).abs();

    println!("True posterior mean: {true_posterior_mean:.6}");
    println!("Estimated mean: {estimated_mean:.6}");
    println!("Error: {mean_error:.6}");

    // Should be within 2% with 5000 particles
    assert!(mean_error < 0.02, "Mean estimate error too large: {mean_error}");

    // Check variance estimate
    let estimated_var = result.variance();
    let var_error = (estimated_var - true_posterior_var).abs();

    println!("True posterior variance: {true_posterior_var:.6}");
    println!("Estimated variance: {estimated_var:.6}");
    println!("Variance error: {var_error:.6}");

    // Variance estimates are noisier, allow 20% error
    assert!(
        var_error < 0.2 * true_posterior_var,
        "Variance estimate error too large: {var_error}"
    );

    // Check that we got reasonable ESS and resampling behavior
    assert!(result.final_ess() > 1000.0, "ESS too low: {}", result.final_ess());
    assert!(!result.resampling_times.is_empty(), "No resampling occurred");
}

/// Test SMC on a linear Gaussian model where we can compare to analytical solution
#[test]
fn test_smc_linear_gaussian() {
    // Model: x ~ N(0, 1), y = x + noise where noise ~ N(0, 0.1)
    // This has analytical posterior: x | y ~ N(y * var_post / var_obs, var_post)
    // where var_post = 1 / (1/var_prior + 1/var_obs)

    fn linear_model(
        ctx: &mut SMCContext,
        observation: &f64,
        _prev_state: Option<&f64>,
        _t: usize,
    ) -> Result<f64, ContextError> {
        // Prior on state
        let state = ctx.sample(auto(), &normal(0.0, 1.0))?;

        // Observe with noise
        ctx.observe(auto(), &normal(state, 0.1), *observation)?;

        Ok(state)
    }

    let observation = 2.0;
    let observations = vec![observation];

    // Analytical posterior calculation
    let var_prior = 1.0;
    let var_obs = 0.1 * 0.1; // std = 0.1, var = 0.01
    let var_post: f64 = 1.0 / (1.0 / var_prior + 1.0 / var_obs);
    let mean_post = observation * var_post / var_obs;

    println!("Analytical posterior: N({:.6}, {:.6})", mean_post, var_post.sqrt());

    // Run SMC
    let config = SMCConfig::new(10000).resampling_threshold(0.5).seed(123);

    let smc = SMC::new();
    let result = smc.run(linear_model, &observations, &config).unwrap();

    let estimated_mean = result.mean();
    let estimated_var = result.variance();

    println!("SMC estimate: N({:.6}, {:.6})", estimated_mean, estimated_var.sqrt());

    // Check accuracy
    assert!(
        (estimated_mean - mean_post).abs() < 0.05,
        "Mean error too large: {estimated_mean} vs {mean_post}"
    );
    assert!(
        (estimated_var - var_post).abs() < 0.01,
        "Variance error too large: {estimated_var} vs {var_post}"
    );
}

/// Test that weights are calculated correctly by checking marginal likelihood
#[test]
fn test_smc_marginal_likelihood() {
    // Use a simple model where we can compute marginal likelihood analytically
    // Model: x ~ N(0, 1), y ~ N(x, 1)
    // Marginal: y ~ N(0, 2) so log p(y) = -0.5 * log(2π) - 0.5 * log(2) - y²/4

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

    let observations = vec![1.0];
    let y = 1.0;

    // Analytical log marginal likelihood
    let log_ml_true = (-0.5f64).mul_add((2.0 * std::f64::consts::PI).ln(), -(0.5 * 2.0_f64.ln())) - y * y / 4.0;

    println!("True log marginal likelihood: {log_ml_true:.6}");

    // Run SMC multiple times to check consistency
    let mut log_ml_estimates = Vec::new();

    for seed in 0..10 {
        let config = SMCConfig::new(5000).resampling_threshold(0.5).seed(seed);

        let smc = SMC::new();
        let result = smc.run(model, &observations, &config).unwrap();

        log_ml_estimates.push(result.log_marginal_likelihood);
    }

    // Compute mean estimate
    let mean_log_ml: f64 = log_ml_estimates.iter().sum::<f64>() / log_ml_estimates.len() as f64;
    println!("Mean SMC estimate: {mean_log_ml:.6}");

    // Check that estimate is unbiased (within Monte Carlo error)
    assert!(
        (mean_log_ml - log_ml_true).abs() < 0.1,
        "Log marginal likelihood estimate biased: {mean_log_ml} vs {log_ml_true}"
    );

    // Check that individual estimates are reasonable
    for estimate in &log_ml_estimates {
        assert!(
            (estimate - log_ml_true).abs() < 0.5,
            "Individual estimate too far off: {estimate} vs {log_ml_true}"
        );
    }
}

/// Test ESS calculation and resampling behavior
#[test]
fn test_smc_ess_and_resampling() {
    // Model with varying observation likelihoods to trigger resampling
    fn model(
        ctx: &mut SMCContext,
        observation: &f64,
        _prev_state: Option<&f64>,
        _t: usize,
    ) -> Result<f64, ContextError> {
        let x = ctx.sample(auto(), &normal(0.0, 1.0))?;

        // Use small observation noise so particles have very different weights
        ctx.observe(auto(), &normal(x, 0.01), *observation)?;

        Ok(x)
    }

    // Observations far from prior mean should cause weight degeneracy
    let observations = vec![5.0, 5.1, 5.2];

    let config = SMCConfig::new(1000).resampling_threshold(0.5).seed(42);

    let smc = SMC::new();
    let result = smc.run(model, &observations, &config).unwrap();

    // Check that resampling occurred
    assert!(
        !result.resampling_times.is_empty(),
        "Expected resampling with extreme observations"
    );

    // Check ESS history
    for (t, &ess) in result.effective_sample_sizes.iter().enumerate() {
        println!("Time {t}: ESS = {ess:.1}");
        // Allow for floating point precision - ESS should be in [1, N] with small tolerance
        assert!(
            (1.0..=1000.0 + 1e-6).contains(&ess),
            "Invalid ESS at time {t}: {ess} (should be in [1.0, 1000.0])"
        );
    }

    // Final ESS should be reasonable after resampling
    assert!(result.final_ess() > 100.0, "Final ESS too low: {}", result.final_ess());
}

/// Test that particle diversity is maintained through resampling
#[test]
fn test_smc_particle_diversity() {
    fn model(
        ctx: &mut SMCContext,
        _observation: &f64,
        _prev_state: Option<&f64>,
        _t: usize,
    ) -> Result<f64, ContextError> {
        // Just return a sample from prior - no observation update
        ctx.sample(auto(), &normal(0.0, 1.0))
    }

    let observations = vec![0.0; 5]; // Multiple time steps

    let config = SMCConfig::new(100).resampling_threshold(0.5).seed(42);

    let smc = SMC::new();
    let result = smc.run(model, &observations, &config).unwrap();

    // Extract unique particle values
    let values = result.values();
    let mut unique_values = values.clone();
    unique_values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    unique_values.dedup_by(|a, b| (*a - *b).abs() < 1e-10);

    println!("Unique particles: {} out of {}", unique_values.len(), values.len());

    // Even with resampling, should maintain some diversity
    assert!(
        unique_values.len() > 20,
        "Too few unique particles: {}",
        unique_values.len()
    );
}
