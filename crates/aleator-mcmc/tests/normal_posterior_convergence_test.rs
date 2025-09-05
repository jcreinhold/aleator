//! Minimal regression test for Normal-Normal conjugate posterior convergence.
//!
//! This test isolates the exact failure mode discovered in `analytical_benchmarks_test.rs`
//! and provides detailed diagnostics to identify where the bias is introduced.

#![allow(clippy::clone_on_ref_ptr)]
#![allow(clippy::unwrap_used)]

use aleator_distributions::normal;
use aleator_mcmc::prelude::*;
use aleator_model::ContextError;

/// Test Normal-Normal conjugate with single observation
/// This is the simplest possible case to isolate the bug
#[test]
fn test_single_observation_convergence() {
    // Single observation case for simplicity
    let observed_value = 1.0f64;

    // Prior: N(0, √10) => precision = 1/10 = 0.1
    let prior_mean = 0.0f64;
    let prior_variance = 10.0_f64;
    let prior_std = prior_variance.sqrt();

    // Likelihood: N(μ, 1) => precision = 1
    let likelihood_variance = 1.0f64;

    // Analytical posterior via Bayes theorem
    // Posterior precision = prior_precision + likelihood_precision
    let prior_precision = 1.0f64 / prior_variance;
    let likelihood_precision = 1.0f64 / likelihood_variance;
    let posterior_precision = prior_precision + likelihood_precision;
    let posterior_variance = 1.0_f64 / posterior_precision;

    // Posterior mean = weighted average by precisions
    let posterior_mean =
        prior_mean.mul_add(prior_precision, observed_value * likelihood_precision) / posterior_precision;

    println!("=== Single Observation Test ===");
    println!("Prior: N({prior_mean}, {prior_std})");
    println!("Observation: {observed_value}");
    println!(
        "Analytical posterior: N({:.6}, {:.6})",
        posterior_mean,
        posterior_variance.sqrt()
    );

    let model = |ctx: &mut MCMCContext| -> Result<(), ContextError> {
        let mu = ctx.sample(&normal(prior_mean, prior_std))?;
        ctx.observe(&normal(mu, likelihood_variance.sqrt()), observed_value)?;
        Ok(())
    };

    let config = MCMCConfig::new()
        .with_chains(4)
        .with_warmup(1000)
        .with_samples(2000)
        .with_seed(Some(42));

    let result = mcmc(model, config).unwrap();
    let samples = result.parameter_at(0).unwrap_or(&[]);

    let empirical_mean = samples.iter().sum::<f64>() / samples.len() as f64;
    let empirical_variance = samples.iter().map(|&x| (x - empirical_mean).powi(2)).sum::<f64>() / samples.len() as f64;

    println!("Empirical: N({:.6}, {:.6})", empirical_mean, empirical_variance.sqrt());

    let mean_error = (empirical_mean - posterior_mean).abs();
    let relative_error = mean_error / posterior_mean.abs();

    println!(
        "Mean error: {:.6} (relative: {:.2}%)",
        mean_error,
        relative_error * 100.0
    );

    // This should pass - single observation case
    assert!(
        relative_error < 0.03,
        "Single observation: Mean should converge within 3%, got {:.2}%",
        relative_error * 100.0
    );
}

/// Test with multiple observations - this is where the bug appears
#[test]
fn test_multiple_observations_convergence() {
    // Use same data as failing test
    let data = vec![1.2f64, 0.8, 1.5, 0.9, 1.1];
    let data_len = data.len();
    let n = data_len as f64;
    let data_mean = data.iter().sum::<f64>() / n;

    // Prior: N(0, √10)
    let prior_mean = 0.0f64;
    let prior_variance = 10.0_f64;
    let prior_std = prior_variance.sqrt();

    // Likelihood: each observation ~ N(μ, 1)
    let likelihood_variance = 1.0f64;

    // Analytical posterior
    let prior_precision = 1.0 / prior_variance;
    let likelihood_precision = n / likelihood_variance; // n observations
    let posterior_precision = prior_precision + likelihood_precision;
    let posterior_variance = 1.0_f64 / posterior_precision;
    let posterior_mean =
        prior_mean.mul_add(prior_precision, data_mean * n * (1.0f64 / likelihood_variance)) / posterior_precision;

    println!("\n=== Multiple Observations Test ===");
    println!("Data: {data:?} (mean: {data_mean:.4})");
    println!(
        "Analytical posterior: N({:.6}, {:.6})",
        posterior_mean,
        posterior_variance.sqrt()
    );

    // Track how many times each observation is processed
    let observation_counter = std::sync::Arc::new(std::sync::Mutex::new(0));
    let obs_counter_clone = observation_counter.clone();

    let model = move |ctx: &mut MCMCContext| -> Result<(), ContextError> {
        let mu = ctx.sample(&normal(prior_mean, prior_std))?;

        // Count observations
        let mut counter = obs_counter_clone.lock().unwrap();
        *counter += data_len;
        drop(counter);

        for &x in &data {
            ctx.observe(&normal(mu, likelihood_variance.sqrt()), x)?;
        }
        Ok(())
    };

    let config = MCMCConfig::new()
        .with_chains(4)
        .with_warmup(1500)
        .with_samples(3000)
        .with_seed(Some(123));

    let result = mcmc(model, config).unwrap();
    let samples = result.parameter_at(0).unwrap_or(&[]);

    let empirical_mean = samples.iter().sum::<f64>() / samples.len() as f64;
    let empirical_variance = samples.iter().map(|&x| (x - empirical_mean).powi(2)).sum::<f64>() / samples.len() as f64;

    println!("Empirical: N({:.6}, {:.6})", empirical_mean, empirical_variance.sqrt());

    // Check observation count
    let total_obs = *observation_counter.lock().unwrap();
    let expected_obs = data_len * 4 * (1500 + 3000); // chains * iterations * obs_per_iter
    println!("Total observations processed: {total_obs} (expected: {expected_obs})");

    let mean_error = (empirical_mean - posterior_mean).abs();
    let relative_error = mean_error / posterior_mean.abs();

    println!(
        "Mean error: {:.6} (relative: {:.2}%)",
        mean_error,
        relative_error * 100.0
    );

    assert!(
        relative_error < 0.03,
        "Multiple observations: Mean should converge within 3%, got {:.2}%",
        relative_error * 100.0
    );
}
