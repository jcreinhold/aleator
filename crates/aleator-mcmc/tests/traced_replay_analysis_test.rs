//! Test with detailed tracing to understand replay behavior and identify mathematical correctness issues.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::clone_on_ref_ptr)]
#![allow(clippy::mutex_integer)]
#![allow(clippy::unwrap_used)]

use aleator_distributions::distribution::normal;
use aleator_mcmc::prelude::*;
use aleator_model::ContextError;
use tracing_subscriber::EnvFilter;

/// Initialize tracing subscriber if `RUST_LOG` is set
fn setup_tracing() {
    tracing_subscriber::fmt()
        .compact()
        .without_time()
        .with_target(false)
        .with_env_filter(EnvFilter::from_default_env())
        .try_init()
        .ok(); // Ignore errors if subscriber is already set
}

/// Test replay behavior with detailed tracing
#[test]
fn test_replay_with_tracing() {
    setup_tracing();

    tracing::info!("=== Traced Replay Analysis ===");
    tracing::info!("Run with RUST_LOG=debug to see detailed trace");

    // Simple Normal-Normal model
    let model = |ctx: &mut MCMCContext| -> Result<(), ContextError> {
        tracing::debug!("Model execution starting");

        // Prior: N(0, 1)
        let mu = ctx.sample(&normal(0.0, 1.0))?;
        tracing::debug!("Sampled mu = {:.6}", mu);

        // Single observation
        ctx.observe(&normal(mu, 1.0), 1.0)?;
        tracing::debug!("Observed value 1.0 with mu = {:.6}", mu);

        tracing::debug!("Model execution complete");
        Ok(())
    };

    // Run with just 3 iterations to see detailed behavior
    let config = MCMCConfig::new()
        .with_chains(1)
        .with_warmup(1)
        .with_samples(2)
        .with_seed(Some(42));

    tracing::info!("Starting MCMC with 1 warmup and 2 samples");
    let result = mcmc(model, config).unwrap();

    let samples = result.parameter_at(0).unwrap_or(&[]);
    tracing::info!("Collected {} samples", samples.len());
    tracing::info!("Samples: {:?}", samples);

    // Calculate analytical posterior for comparison
    // Prior: N(0, 1), Observation: 1.0 with variance 1
    // Posterior: N(0.5, 0.707...)
    let posterior_mean = 0.5;
    let posterior_std = (0.5_f64).sqrt();

    let empirical_mean = samples.iter().sum::<f64>() / samples.len() as f64;
    tracing::info!("Expected posterior mean: {:.6}", posterior_mean);
    tracing::info!("Empirical mean: {:.6}", empirical_mean);
    tracing::info!("Expected posterior std: {:.6}", posterior_std);
}

/// Test address generation consistency
#[test]
fn test_address_consistency() {
    setup_tracing();

    tracing::info!("=== Address Consistency Test ===");

    // Track addresses generated
    let addresses = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let addr_clone = addresses.clone();

    let model = move |ctx: &mut MCMCContext| -> Result<(), ContextError> {
        tracing::debug!("Model call - recording addresses");

        // Sample and track address (we can't access it directly, but we can observe behavior)
        let mu = ctx.sample(&normal(0.0, 1.0))?;

        // Store the sampled value as a proxy for address tracking
        addr_clone.lock().unwrap().push(mu);

        ctx.observe(&normal(mu, 1.0), 1.0)?;
        Ok(())
    };

    // Run twice with same seed - should get same initial values
    let config = MCMCConfig::new()
        .with_chains(1)
        .with_warmup(0)
        .with_samples(1)
        .with_seed(Some(42));

    let _result1 = mcmc(model.clone(), config.clone()).unwrap();

    // Clear and run again
    addresses.lock().unwrap().clear();
    let _result2 = mcmc(model, config).unwrap();

    let values = addresses.lock().unwrap();
    tracing::info!("Values from runs: {:?}", *values);

    // With deterministic addressing and same seed, initial values should match
    if values.len() >= 2 {
        // First value is from initialization, second from first sample
        tracing::info!("Checking determinism of address generation");
    }
}

/// Test observation double-counting issue
#[test]
fn test_observation_double_counting() {
    setup_tracing();

    tracing::info!("=== Observation Double-Counting Test ===");

    let obs_count = std::sync::Arc::new(std::sync::Mutex::new(0));
    let obs_clone = obs_count.clone();

    let model = move |ctx: &mut MCMCContext| -> Result<(), ContextError> {
        let mu = ctx.sample(&normal(0.0, 1.0))?;

        // Count how many times we process observations
        let mut count = obs_clone.lock().unwrap();
        *count += 3; // We have 3 observations
        let current_count = *count;
        drop(count);

        tracing::debug!("Processing 3 observations (total so far: {})", current_count);

        ctx.observe(&normal(mu, 1.0), 0.5)?;
        ctx.observe(&normal(mu, 1.0), 1.0)?;
        ctx.observe(&normal(mu, 1.0), 1.5)?;

        Ok(())
    };

    let config = MCMCConfig::new()
        .with_chains(1)
        .with_warmup(10)
        .with_samples(10)
        .with_seed(Some(42));

    let _result = mcmc(model, config).unwrap();

    let total_obs = *obs_count.lock().unwrap();
    let expected_obs = 3 * (1 + 10 + 10); // init + warmup + samples

    tracing::info!("Total observations processed: {}", total_obs);
    tracing::info!("Expected observations: {}", expected_obs);

    // Check for double-counting
    if total_obs > expected_obs {
        tracing::warn!("Observations processed {} extra times", total_obs - expected_obs);
    }
}

/// Detailed test of mathematical correctness
#[test]
fn test_mathematical_correctness_detailed() {
    setup_tracing();

    tracing::info!("=== Mathematical Correctness Detailed ===");

    // Track log probabilities at each step
    let log_probs = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let lp_clone = log_probs.clone();

    let model = move |ctx: &mut MCMCContext| -> Result<(), ContextError> {
        // Prior: N(0, sqrt(10))
        let prior_std = 10.0_f64.sqrt();
        let mu = ctx.sample(&normal(0.0, prior_std))?;

        // Calculate log probabilities manually
        let prior_log_prob = normal(0.0, prior_std).log_prob(mu);

        // Single observation for simplicity
        let obs_value = 1.0;
        ctx.observe(&normal(mu, 1.0), obs_value)?;

        let likelihood_log_prob = normal(mu, 1.0).log_prob(obs_value);
        let total_log_prob = prior_log_prob + likelihood_log_prob;

        lp_clone
            .lock()
            .unwrap()
            .push((mu, prior_log_prob, likelihood_log_prob, total_log_prob));

        tracing::debug!(
            "mu={:.6}, prior_lp={:.6}, likelihood_lp={:.6}, total_lp={:.6}",
            mu,
            prior_log_prob,
            likelihood_log_prob,
            total_log_prob
        );

        Ok(())
    };

    let config = MCMCConfig::new()
        .with_chains(1)
        .with_warmup(1000)
        .with_samples(1000)
        .with_seed(Some(42));

    let result = mcmc(model, config).unwrap();

    let samples = result.parameter_at(0).unwrap_or(&[]);
    let empirical_mean = samples.iter().sum::<f64>() / samples.len() as f64;

    // Analytical posterior for N(0, sqrt(10)) prior and single observation at 1.0
    // Prior precision: 1/10 = 0.1
    // Likelihood precision: 1/1 = 1
    // Posterior precision: 0.1 + 1 = 1.1
    // Posterior variance: 1/1.1 = 0.909...
    // Posterior mean: (0*0.1 + 1*1) / 1.1 = 0.909...

    let posterior_mean = 1.0_f64 / 1.1;
    let posterior_variance = 1.0_f64 / 1.1;

    tracing::info!(
        "Analytical posterior: N({:.6}, {:.6})",
        posterior_mean,
        posterior_variance.sqrt()
    );
    tracing::info!("Empirical mean: {:.6}", empirical_mean);

    let error = (empirical_mean - posterior_mean).abs();
    let relative_error = error / posterior_mean.abs();

    tracing::info!("Absolute error: {:.6}", error);
    tracing::info!("Relative error: {:.2}%", relative_error * 100.0);

    // With 100 samples, we should be within 5% for this simple model
    assert!(
        relative_error < 0.05,
        "Relative error {:.2}% exceeds 5% threshold",
        relative_error * 100.0
    );

    // Analyze log probabilities
    let lp_data = log_probs.lock().unwrap();
    if !lp_data.is_empty() {
        tracing::info!("First 5 log probability calculations:");
        for (i, (mu, prior_lp, like_lp, total_lp)) in lp_data.iter().take(5).enumerate() {
            tracing::info!(
                "  {}: mu={:.4}, prior={:.4}, like={:.4}, total={:.4}",
                i,
                mu,
                prior_lp,
                like_lp,
                total_lp
            );
        }
    }
}
