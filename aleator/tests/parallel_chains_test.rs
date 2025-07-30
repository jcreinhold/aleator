//! Tests for parallel chain execution in MCMC.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use aleator::context::MCMCContext;
use aleator::inference::MCMCConfig;
use aleator::inference::mcmc::{MCMCSampler, MetropolisHastings};
use aleator_core::distributions::{bernoulli, beta, gamma, normal};
use std::time::Instant;

/// Test that parallel chains use different seeds and produce different results.
#[test]
fn test_parallel_chains_different_seeds() {
    // Simple model for testing
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        let theta = ctx.sample("theta", &normal(0.0, 1.0))?;
        ctx.observe("obs", &normal(theta, 0.1), 1.0)?;
        Ok(theta)
    };

    let mcmc = MetropolisHastings::new(0.5).unwrap();

    // Run with 4 chains
    let config = MCMCConfig::new()
        .chains(4)
        .warmup(100)
        .samples(100)
        .seed(Some(42))
        .compute_diagnostics(true);

    let result = mcmc.sample(model, config).unwrap();

    // Verify we got the right number of total samples
    assert_eq!(result.samples.len(), 400); // 4 chains × 100 samples

    // Extract per-chain results
    assert_eq!(result.chains.len(), 4);

    // Verify chains are different (they should have different means due to different seeds)
    let chain_means: Vec<f64> = result
        .chains
        .iter()
        .map(|chain| chain.iter().sum::<f64>() / chain.len() as f64)
        .collect();

    // Check that not all chains have exactly the same mean
    // (This would be extremely unlikely with different seeds)
    let first_mean = chain_means[0];
    let all_same = chain_means.iter().all(|&mean| (mean - first_mean).abs() < 1e-10);
    assert!(
        !all_same,
        "All chains produced identical results - seeds may not be different"
    );

    // Verify diagnostics were computed
    assert!(result.diagnostics.r_hat > 0.0);
}

/// Test performance improvement from parallel chains.
#[test]
fn test_parallel_chains_speedup() {
    // Model with some computational cost
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        let mu = ctx.sample("mu", &normal(0.0, 10.0))?;
        let sigma = ctx.sample("sigma", &gamma(1.0, 0.5))?;

        // Multiple observations to increase computational cost
        for i in 0..20 {
            ctx.observe(("obs", i), &normal(mu, sigma.abs()), f64::from(i) * 0.1)?;
        }

        Ok(mu)
    };

    let mcmc = MetropolisHastings::new(0.3).unwrap();

    // First, time single chain
    let config_single = MCMCConfig::new().chains(1).warmup(200).samples(400).seed(Some(123));

    let start = Instant::now();
    let _result_single = mcmc.sample(model, config_single).unwrap();
    let time_single = start.elapsed();

    // Then, time 4 parallel chains (same total work)
    let config_parallel = MCMCConfig::new().chains(4).warmup(50).samples(100).seed(Some(123));

    let start = Instant::now();
    let _result_parallel = mcmc.sample(model, config_parallel).unwrap();
    let time_parallel = start.elapsed();

    // Calculate speedup
    let speedup = time_single.as_secs_f64() / time_parallel.as_secs_f64();

    println!("Single chain time: {:.3}s", time_single.as_secs_f64());
    println!("Parallel chains time: {:.3}s", time_parallel.as_secs_f64());
    println!("Speedup: {speedup:.2}x");

    // Should see at least some speedup (allowing for overhead)
    // On a multi-core system, we should see >1.5x speedup for 4 chains
    assert!(speedup > 1.2, "Expected speedup > 1.2, got {speedup:.2}x");
}

/// Test that parallel chains maintain mathematical correctness.
#[test]
fn test_parallel_chains_correctness() {
    // Beta-Bernoulli conjugate model
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        let theta = ctx.sample("theta", &beta(2.0, 2.0))?;

        // 7 successes, 3 failures - use unique addresses
        for i in 0..7 {
            ctx.observe(("success", i), &bernoulli(theta), 1.0)?;
        }
        for i in 0..3 {
            ctx.observe(("failure", i), &bernoulli(theta), 0.0)?;
        }

        Ok(theta)
    };

    let mcmc = MetropolisHastings::new(0.1).unwrap();

    // Run with multiple chains - more samples for better convergence
    let config = MCMCConfig::new()
        .chains(3)
        .warmup(2000)
        .samples(3000)
        .seed(Some(456))
        .compute_diagnostics(true);

    let result = mcmc.sample(model, config).unwrap();

    // Verify convergence
    assert!(
        result.diagnostics.r_hat < 1.1,
        "R-hat should indicate convergence: {}",
        result.diagnostics.r_hat
    );

    // Verify posterior mean (should be close to 9/14 ≈ 0.643)
    let mean = result.samples.iter().sum::<f64>() / result.samples.len() as f64;
    assert!(
        (mean - 0.643).abs() < 0.05,
        "Posterior mean should be close to 0.643, got {mean}"
    );
}

/// Test that progress reporting works correctly.
#[test]
fn test_parallel_chains_progress() {
    // Enable debug logging to see progress reports
    let _guard = tracing::subscriber::set_default(
        tracing_subscriber::FmtSubscriber::builder()
            .with_max_level(tracing::Level::DEBUG)
            .finish(),
    );

    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        let theta = ctx.sample("theta", &normal(0.0, 1.0))?;
        Ok(theta)
    };

    let mcmc = MetropolisHastings::new(0.5).unwrap();

    // Run with multiple chains and enough iterations to see progress
    let config = MCMCConfig::new().chains(4).warmup(500).samples(1000).seed(Some(789));

    let result = mcmc.sample(model, config).unwrap();

    // Just verify it completes successfully
    assert_eq!(result.samples.len(), 4000);
    println!(
        "Completed with acceptance rate: {:.1}%",
        result.diagnostics.acceptance_rate * 100.0
    );
}
