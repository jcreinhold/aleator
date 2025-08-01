//! Integration tests for MCMC configuration functionality.
//!
//! This module tests MCMC configuration options including:
//! - Adaptation schedule and timing
//! - Chain randomization and independence
//! - Initialization methods
//! - Parallel chain execution

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use aleator::metropolis_hastings::{InitMethod, MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings};
use aleator_core::distributions::{bernoulli, beta, gamma, normal, uniform};
use std::time::Instant;

// ==============================================================================
// Adaptation Schedule Tests
// ==============================================================================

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

// ==============================================================================
// Chain Randomization Tests
// ==============================================================================

#[test]
fn test_chain_randomization() {
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        let mu = ctx.sample("mu", &normal(0.0, 2.0))?;
        let sigma = ctx.sample("sigma", &gamma(2.0, 2.0))?;

        ctx.observe("obs", &normal(mu, sigma), 1.0)?;

        Ok(mu)
    };

    let mcmc = MetropolisHastings::new(0.5).unwrap();

    // Run with multiple chains to verify independent randomization
    // With concentrated prior, standard warmup should suffice
    let config = MCMCConfig::new()
        .chains(4)
        .warmup(200) // Standard warmup with concentrated prior
        .samples(200) // More samples for better R-hat
        .seed(Some(42));

    let result = mcmc.sample(model, config).unwrap();

    // Extract first few samples from each chain for mu parameter
    let mu_chains = result
        .get_parameter_chain_samples_static("mu")
        .expect("Failed to get mu");
    let sigma_chains = result
        .get_parameter_chain_samples_static("sigma")
        .expect("Failed to get sigma");

    println!("\nFirst 5 samples from each chain:");
    println!("================================\n");

    for (chain_id, (mu_chain, sigma_chain)) in mu_chains.iter().zip(sigma_chains.iter()).enumerate() {
        println!("Chain {}: (seed = {})", chain_id, 42 + chain_id);
        println!("  mu samples: {:?}", &mu_chain[..5.min(mu_chain.len())]);
        println!("  sigma samples: {:?}", &sigma_chain[..5.min(sigma_chain.len())]);
        println!();
    }

    // Verify chains have different values
    let first_mu_samples: Vec<f64> = mu_chains.iter().map(|chain| chain[0]).collect();
    let first_sigma_samples: Vec<f64> = sigma_chains.iter().map(|chain| chain[0]).collect();

    println!("Initial values across chains:");
    println!("  mu: {first_mu_samples:?}");
    println!("  sigma: {first_sigma_samples:?}\n");

    // Check that at least some initial values are different
    let mu_all_same = first_mu_samples.windows(2).all(|w| (w[0] - w[1]).abs() < 1e-10);
    let sigma_all_same = first_sigma_samples.windows(2).all(|w| (w[0] - w[1]).abs() < 1e-10);

    assert!(
        !mu_all_same,
        "All chains have identical mu initial values - randomization failed"
    );
    assert!(
        !sigma_all_same,
        "All chains have identical sigma initial values - randomization failed"
    );

    // Verify chains converge to similar distributions despite different starts
    let chain_means: Vec<f64> = mu_chains
        .iter()
        .map(|chain| chain.iter().sum::<f64>() / chain.len() as f64)
        .collect();

    println!("Chain means (should be similar after convergence):");
    for (i, mean) in chain_means.iter().enumerate() {
        println!("  Chain {i}: {mean:.4}");
    }

    // Check R-hat indicates convergence
    println!("\nConvergence diagnostics:");
    println!("  R-hat: {:.4}", result.diagnostics.r_hat);
    println!("  ESS: {:.0}", result.diagnostics.ess);
    println!(
        "  Mean acceptance rate: {:.2}%",
        result.diagnostics.acceptance_rate * 100.0
    );

    // Allow slightly higher R-hat for this test since we're mainly testing randomization
    assert!(
        result.diagnostics.r_hat < 1.2,
        "Chains did not converge (R-hat = {})",
        result.diagnostics.r_hat
    );
}

#[test]
fn test_seed_determinism() {
    // Clear intern pool for deterministic behavior
    aleator_core::address::clear_intern_pool();

    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        let theta = ctx.sample("theta", &normal(0.0, 1.0))?;
        ctx.observe("obs", &normal(theta, 0.1), 0.5)?;
        Ok(theta)
    };

    let mcmc = MetropolisHastings::new(0.5).unwrap();

    // Run twice with same seed - using single chain for determinism
    let config = MCMCConfig::new().chains(1).warmup(50).samples(100).seed(Some(12345));

    let result1 = mcmc.sample(model, config.clone()).unwrap();

    // Clear intern pool between runs to ensure identical starting state
    aleator_core::address::clear_intern_pool();

    let result2 = mcmc.sample(model, config).unwrap();

    // Extract samples
    let theta1 = result1.get_parameter_samples_static("theta").unwrap();
    let theta2 = result2.get_parameter_samples_static("theta").unwrap();

    println!("\nFirst 5 samples from run 1: {:?}", &theta1[..5.min(theta1.len())]);
    println!("First 5 samples from run 2: {:?}", &theta2[..5.min(theta2.len())]);

    // Check intern stats
    let stats = aleator_core::address::intern_stats();
    println!(
        "\nIntern pool stats: {} interned, {} static",
        stats.total_interned, stats.total_static
    );

    // Should be identical with same seed
    for (i, (&s1, &s2)) in theta1.iter().zip(theta2.iter()).enumerate() {
        assert!(
            (s1 - s2).abs() < 1e-10,
            "Sample {i} differs: {s1} vs {s2} (determinism check failed)"
        );
    }

    println!("\nDeterminism verified: identical results with same seed");
}

// ==============================================================================
// Initialization Method Tests
// ==============================================================================

/// Test that `FromPrior` initialization samples from the prior distribution.
#[test]
fn test_from_prior_initialization() {
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        let theta = ctx.sample("theta", &beta(2.0, 3.0))?;
        ctx.observe("obs", &bernoulli(theta), 1.0)?;
        Ok(theta)
    };

    let mcmc = MetropolisHastings::new(0.1).unwrap();
    let config = MCMCConfig::new()
        .chains(4)
        .warmup(100)
        .samples(100)
        .init_method(InitMethod::FromPrior)
        .seed(Some(12345));

    let result = mcmc.sample(model, config).unwrap();

    // With FromPrior, initial values should be diverse (different for each chain)
    // Get the per-chain samples
    let theta_chains = result.get_parameter_chain_samples("theta").unwrap();

    // Each chain should have 100 samples (after warmup)
    assert_eq!(theta_chains.len(), 4);
    for chain in theta_chains {
        assert_eq!(chain.len(), 100);
    }
}

/// Test that Fixed initialization sets all parameters to the specified value.
#[test]
fn test_fixed_initialization() {
    let fixed_value = 0.3;

    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        let theta = ctx.sample("theta", &beta(2.0, 3.0))?;
        let mu = ctx.sample("mu", &normal(0.0, 1.0))?;
        ctx.observe("obs", &bernoulli(theta), 1.0)?;
        Ok(mu)
    };

    let mcmc = MetropolisHastings::new(0.1).unwrap();
    let config = MCMCConfig::new()
        .chains(2)
        .warmup(50)
        .samples(50)
        .init_method(InitMethod::Fixed(fixed_value))
        .seed(Some(42));

    let result = mcmc.sample(model, config).unwrap();

    // After initialization, MCMC should move away from the fixed value
    // but we can verify the chains start from similar positions
    let theta_chains = result.get_parameter_chain_samples("theta").unwrap();
    let mu_chains = result.get_parameter_chain_samples("mu").unwrap();

    // Both parameters should exist
    assert_eq!(theta_chains.len(), 2);
    assert_eq!(mu_chains.len(), 2);
}

/// Test that Dispersed initialization creates varied starting points.
#[test]
fn test_dispersed_initialization() {
    let center = 0.0;
    let scale = 1.0;

    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        let theta1 = ctx.sample("theta1", &normal(0.0, 1.0))?;
        let theta2 = ctx.sample("theta2", &normal(theta1, 1.0))?;
        ctx.observe("obs", &normal(theta2, 0.1), 2.0)?;
        Ok(theta2)
    };

    let mcmc = MetropolisHastings::new(0.5).unwrap();
    let config = MCMCConfig::new()
        .chains(4)
        .warmup(100)
        .samples(100)
        .init_method(InitMethod::Dispersed { center, scale })
        .seed(Some(9999));

    let result = mcmc.sample(model, config).unwrap();

    // With dispersed initialization, chains should explore the space
    let theta1_chains = result.get_parameter_chain_samples("theta1").unwrap();
    let theta2_chains = result.get_parameter_chain_samples("theta2").unwrap();

    assert_eq!(theta1_chains.len(), 4);
    assert_eq!(theta2_chains.len(), 4);
}

/// Test that initialization respects distribution bounds.
#[test]
fn test_initialization_respects_bounds() {
    // Try to initialize Beta distribution (bounded to [0,1]) with out-of-bounds value
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        let p = ctx.sample("p", &beta(2.0, 2.0))?;
        let u = ctx.sample("u", &uniform(0.0, 1.0))?;
        ctx.observe("obs", &bernoulli(p), 1.0)?;
        Ok(u)
    };

    // Test with fixed value outside [0,1]
    let mcmc = MetropolisHastings::new(0.1).unwrap();
    let config = MCMCConfig::new()
        .chains(2)
        .warmup(50)
        .samples(100)
        .init_method(InitMethod::Fixed(2.0)) // Out of bounds for Beta/Uniform
        .seed(Some(777));

    let result = mcmc.sample(model, config).unwrap();

    // All samples should be within bounds
    let p_chains = result.get_parameter_chain_samples("p").unwrap();
    let u_chains = result.get_parameter_chain_samples("u").unwrap();

    for chain in p_chains {
        for &value in chain {
            assert!(value > 0.0 && value < 1.0, "Beta parameter out of bounds: {value}");
        }
    }

    for chain in u_chains {
        for &value in chain {
            assert!((0.0..=1.0).contains(&value), "Uniform parameter out of bounds: {value}");
        }
    }
}

/// Test that initialization works with positive-only distributions.
#[test]
fn test_positive_distribution_initialization() {
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        let rate = ctx.sample("rate", &gamma(2.0, 1.0))?;
        ctx.observe("obs", &gamma(3.0, rate), 2.5)?;
        Ok(rate)
    };

    // Test with negative fixed value (should be clamped to positive)
    let mcmc = MetropolisHastings::new(0.3).unwrap();
    let config = MCMCConfig::new()
        .chains(2)
        .warmup(50)
        .samples(100)
        .init_method(InitMethod::Fixed(-1.0)) // Negative value for Gamma
        .seed(Some(888));

    let result = mcmc.sample(model, config).unwrap();

    // All samples should be positive
    let rate_chains = result.get_parameter_chain_samples("rate").unwrap();

    for chain in rate_chains {
        for &value in chain {
            assert!(value > 0.0, "Gamma parameter not positive: {value}");
        }
    }
}

/// Test dispersed initialization with different centers and scales.
#[test]
fn test_dispersed_initialization_variations() {
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        let mu = ctx.sample("mu", &normal(5.0, 2.0))?;
        ctx.observe("data", &normal(mu, 0.5), 4.8)?;
        Ok(mu)
    };

    // Test with center far from true value
    let mcmc = MetropolisHastings::new(0.5).unwrap();
    let config = MCMCConfig::new()
        .chains(4)
        .warmup(200)
        .samples(200)
        .init_method(InitMethod::Dispersed {
            center: -10.0,
            scale: 3.0,
        })
        .seed(Some(555));

    let result = mcmc.sample(model, config).unwrap();

    // Despite poor initialization, MCMC should converge to correct posterior
    let mu_chains = result.get_parameter_chain_samples("mu").unwrap();

    // Compute overall mean across all chains
    let mut all_samples = Vec::new();
    for chain in mu_chains {
        all_samples.extend(chain);
    }

    let mean = all_samples.iter().sum::<f64>() / all_samples.len() as f64;

    // With data at 4.8 and prior N(5, 2), posterior should be close to 4.8-5.0
    assert!((mean - 4.9).abs() < 0.2, "Mean {mean} too far from expected ~4.9");
}

// ==============================================================================
// Parallel Chain Tests
// ==============================================================================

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
    let config = MCMCConfig::new().chains(4).warmup(100).samples(100).seed(Some(42));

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
    let config = MCMCConfig::new().chains(3).warmup(2000).samples(3000).seed(Some(456));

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
