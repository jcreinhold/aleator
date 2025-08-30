//! Integration tests for MCMC parameter management.
//!
//! This module tests parameter collection and results access including:
//! - Multi-parameter sample collection
//! - Results access methods and performance
//! - Parameter metadata handling

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_core::IntoAddress;
use aleator_core::distributions::{bernoulli, beta, gamma, normal};
use aleator_mcmc::{MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings};

// ==============================================================================
// Parameter Collection Tests
// ==============================================================================

/// Test that all parameters are collected correctly.
#[test]
fn test_multi_parameter_collection() {
    // Simple model to debug
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        let mu = ctx.sample("mu", &normal(0.0, 2.0))?;
        let _tau = ctx.sample("tau", &gamma(2.0, 2.0))?;

        // Direct observation of mu to ensure it moves
        ctx.observe("obs1", &normal(mu, 1.0), 1.5)?;
        ctx.observe("obs2", &normal(mu, 1.0), -0.5)?;

        Ok(mu)
    };

    // Use larger step size for this hierarchical model
    let mcmc = MetropolisHastings::new(1.0).unwrap();

    // Run with single chain for simplicity
    // Need more warmup for dual averaging to adapt properly
    let config = MCMCConfig::new()
        .with_chains(1)
        .with_warmup(500)
        .with_samples(500)
        .with_seed(Some(42));

    let result = mcmc.sample(model, config).unwrap();

    // Check that we have samples for all parameters
    let addresses = result.parameter_addresses();
    let address_names: Vec<String> = addresses.iter().map(|a| format!("{a}")).collect();

    // Should have 2 parameters: mu, tau
    assert_eq!(addresses.len(), 2, "Should have 2 parameters, got: {address_names:?}");

    // Check that each parameter has the correct number of samples
    for address in &addresses {
        let samples = result.get_parameter_samples_by_address(address);
        assert!(samples.is_some(), "Should have samples for {address:?}");
        assert_eq!(samples.unwrap().len(), 500, "Should have 500 samples for {address:?}");
    }

    // Check specific parameters using static addresses
    let mu_samples = result.get_parameter_samples_static("mu").unwrap();
    let tau_samples = result.get_parameter_samples_static("tau").unwrap();

    assert_eq!(mu_samples.len(), 500);
    assert_eq!(tau_samples.len(), 500);

    // Verify that primary samples match mu samples
    assert_eq!(result.samples().len(), 500);
    for (i, &primary) in result.samples().iter().enumerate() {
        assert!(
            (primary - mu_samples[i]).abs() < 1e-6,
            "Primary sample {i} mismatch: primary={primary}, mu={}",
            mu_samples[i]
        );
    }

    // Check metadata
    let mu_meta = result.get_parameter_metadata_static("mu").unwrap();
    assert_eq!(mu_meta.distribution_type, "Normal");
    assert_eq!(mu_meta.transform_type, "identity");

    let tau_meta = result.get_parameter_metadata_static("tau").unwrap();
    assert_eq!(tau_meta.distribution_type, "Gamma");
    assert_eq!(tau_meta.transform_type, "identity");

    // Debug: print first few mu samples
    println!("First 10 mu samples: {:?}", &mu_samples[..10.min(mu_samples.len())]);
    println!("Unique mu values: {}", count_unique(mu_samples));

    // Verify samples are changing (not stuck)
    let mu_variance = statistical_variance(mu_samples);
    assert!(mu_variance > 0.01, "Mu samples should have variance, got {mu_variance}",);

    let tau_variance = statistical_variance(tau_samples);
    assert!(
        tau_variance > 0.004, // Adjusted after fixing observation double-counting
        "Tau samples should have variance, got {tau_variance}",
    );
}

/// Test multi-chain parameter collection.
#[test]
fn test_multi_chain_parameter_collection() {
    // Simple model for testing
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        let alpha = ctx.sample("alpha", &beta(2.0, 2.0))?;
        let theta = ctx.sample("theta", &bernoulli(alpha))?;
        ctx.observe("obs", &bernoulli(alpha), 1.0)?;
        Ok(theta)
    };

    let mcmc = MetropolisHastings::new(0.1).unwrap();

    // Run with multiple chains
    let config = MCMCConfig::new()
        .with_chains(3)
        .with_warmup(50)
        .with_samples(100)
        .with_seed(Some(123));

    let result = mcmc.sample(model, config).unwrap();

    // Check chain structure
    assert_eq!(result.chains().len(), 3, "Should have 3 chains");
    assert_eq!(result.samples().len(), 300, "Should have 300 total samples (3×100)");

    // Check per-chain parameter samples
    let alpha_chains = result.get_parameter_chain_samples_static("alpha").unwrap();
    assert_eq!(alpha_chains.len(), 3, "Should have 3 chains for alpha");

    for (i, chain) in alpha_chains.iter().enumerate() {
        assert_eq!(chain.len(), 100, "Chain {i} should have 100 samples");
    }

    // Verify combined samples match chain samples
    let alpha_all = result.get_parameter_samples_static("alpha").unwrap();
    assert_eq!(alpha_all.len(), 300, "Should have 300 total alpha samples");

    // Check that samples from chains are properly combined
    let mut combined_idx = 0;
    for chain in alpha_chains {
        for &sample in chain {
            assert!(
                (sample - alpha_all[combined_idx]).abs() < 1e-6,
                "Sample mismatch at index {combined_idx}"
            );
            combined_idx += 1;
        }
    }
}

/// Test indexed address parameters.
#[test]
fn test_indexed_parameter_collection() {
    // Model with indexed parameters
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        let mut sum = 0.0;

        for i in 0..3 {
            let w_i = ctx.sample(("weight", i), &normal(0.0, 1.0))?;
            sum += w_i;
        }

        ctx.observe("obs", &normal(sum, 0.1), 1.0)?;
        Ok(sum)
    };

    let mcmc = MetropolisHastings::new(0.5).unwrap();

    let config = MCMCConfig::new()
        .with_chains(1)
        .with_warmup(50)
        .with_samples(100)
        .with_seed(Some(456));

    let result = mcmc.sample(model, config).unwrap();

    // Check that we have all indexed parameters
    let addresses = result.parameter_addresses();
    assert_eq!(addresses.len(), 3, "Should have 3 weight parameters");

    // Verify each weight parameter
    for i in 0..3 {
        let weight_addr = ("weight", i).into_address();
        let samples = result.get_parameter_samples_by_address(&weight_addr).unwrap();
        assert_eq!(samples.len(), 100, "Weight[{i}] should have 100 samples");
    }
}

/// Test performance with many parameters.
#[test]
fn test_many_parameter_collection() {
    use std::time::Instant;

    // Model with many parameters
    let num_params = 20;
    let model = move |ctx: &mut MCMCContext| -> Result<f64, _> {
        let mut sum = 0.0;

        for i in 0..num_params {
            let p = ctx.sample(("param", i), &normal(0.0, 1.0))?;
            sum += p;
        }

        Ok(sum / num_params as f64)
    };

    let mcmc = MetropolisHastings::new(0.5).unwrap();

    let config = MCMCConfig::new()
        .with_chains(2)
        .with_warmup(100)
        .with_samples(500)
        .with_seed(Some(789));

    let start = Instant::now();
    let result = mcmc.sample(model, config).unwrap();
    let elapsed = start.elapsed();

    println!("Time for {} parameters: {:.3}s", num_params, elapsed.as_secs_f64());

    // Verify all parameters collected
    assert_eq!(result.parameter_addresses().len(), num_params);

    // Check memory efficiency
    let total_samples = 2 * 500 * num_params; // chains × samples × params
    let expected_memory = total_samples * 8; // 8 bytes per f64
    println!("Expected memory for samples: {} KB", expected_memory / 1024);

    // Performance should be reasonable
    assert!(elapsed.as_secs_f64() < 5.0, "Should complete in under 5 seconds");
}

// ==============================================================================
// Helper Functions
// ==============================================================================

// Helper function for variance calculation
fn statistical_variance(samples: &[f64]) -> f64 {
    let n = samples.len() as f64;
    let mean = samples.iter().sum::<f64>() / n;
    samples.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)
}

fn count_unique(samples: &[f64]) -> usize {
    let mut unique = std::collections::HashSet::new();
    for &s in samples {
        unique.insert(s.to_bits());
    }
    unique.len()
}
