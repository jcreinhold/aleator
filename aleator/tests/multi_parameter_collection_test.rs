//! Tests for multi-parameter sample collection in MCMC.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use aleator::context::MCMCContext;
use aleator::inference::MCMCConfig;
use aleator::inference::mcmc::{MCMCSampler, MetropolisHastings};
use aleator_core::distributions::{bernoulli, beta, gamma, normal};

/// Test that all parameters are collected correctly.
#[test]
fn test_multi_parameter_collection() {
    // Hierarchical model with multiple parameters
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        let mu = ctx.sample("mu", &normal(0.0, 10.0))?;
        let tau = ctx.sample("tau", &gamma(2.0, 2.0))?;
        let sigma = ctx.sample("sigma", &gamma(1.0, 0.5))?;

        let theta1 = ctx.sample("theta1", &normal(mu, tau))?;
        let theta2 = ctx.sample("theta2", &normal(mu, tau))?;

        ctx.observe("obs1", &normal(theta1, sigma), 1.5)?;
        ctx.observe("obs2", &normal(theta2, sigma), -0.5)?;

        Ok(mu)
    };

    let mcmc = MetropolisHastings::new(0.3).unwrap();

    // Run with single chain for simplicity
    let config = MCMCConfig::new().chains(1).warmup(100).samples(200).seed(Some(42));

    let result = mcmc.sample(model, config).unwrap();

    // Check that we have samples for all parameters
    let addresses = result.parameter_addresses();
    let address_names: Vec<String> = addresses.iter().map(|a| format!("{a}")).collect();

    // Should have 5 parameters: mu, tau, sigma, theta1, theta2
    assert_eq!(addresses.len(), 5, "Should have 5 parameters, got: {address_names:?}");

    // Check that each parameter has the correct number of samples
    for address in &addresses {
        let samples = result.get_parameter_samples_by_address(address);
        assert!(samples.is_some(), "Should have samples for {address:?}");
        assert_eq!(samples.unwrap().len(), 200, "Should have 200 samples for {address:?}");
    }

    // Check specific parameters using static addresses
    let mu_samples = result.get_parameter_samples_static("mu").unwrap();
    let tau_samples = result.get_parameter_samples_static("tau").unwrap();
    let sigma_samples = result.get_parameter_samples_static("sigma").unwrap();
    let theta1_samples = result.get_parameter_samples_static("theta1").unwrap();
    let theta2_samples = result.get_parameter_samples_static("theta2").unwrap();

    assert_eq!(mu_samples.len(), 200);
    assert_eq!(tau_samples.len(), 200);
    assert_eq!(sigma_samples.len(), 200);
    assert_eq!(theta1_samples.len(), 200);
    assert_eq!(theta2_samples.len(), 200);

    // Verify that primary samples match mu samples
    assert_eq!(result.samples.len(), 200);
    for (i, &primary) in result.samples.iter().enumerate() {
        assert!(
            (primary - mu_samples[i]).abs() < 1e-6,
            "Primary sample should match mu at index {i}"
        );
    }

    // Check metadata
    let mu_meta = result.get_parameter_metadata_static("mu").unwrap();
    assert_eq!(mu_meta.distribution_type, "Normal");
    assert_eq!(mu_meta.transform_type, "identity");

    let tau_meta = result.get_parameter_metadata_static("tau").unwrap();
    assert_eq!(tau_meta.distribution_type, "Gamma");
    assert_eq!(tau_meta.transform_type, "identity");

    // Verify samples are changing (not stuck)
    let mu_variance = statistical_variance(mu_samples);
    assert!(mu_variance > 0.01, "Mu samples should have variance, got {mu_variance}",);

    let tau_variance = statistical_variance(tau_samples);
    assert!(
        tau_variance > 0.01,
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
        .chains(3)
        .warmup(50)
        .samples(100)
        .seed(Some(123))
        .compute_diagnostics(true);

    let result = mcmc.sample(model, config).unwrap();

    // Check chain structure
    assert_eq!(result.chains.len(), 3, "Should have 3 chains");
    assert_eq!(result.samples.len(), 300, "Should have 300 total samples (3×100)");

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
    use aleator::address::IntoAddress;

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

    let config = MCMCConfig::new().chains(1).warmup(50).samples(100).seed(Some(456));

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

    let config = MCMCConfig::new().chains(2).warmup(100).samples(500).seed(Some(789));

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

// Helper function for variance calculation
fn statistical_variance(samples: &[f64]) -> f64 {
    let n = samples.len() as f64;
    let mean = samples.iter().sum::<f64>() / n;
    samples.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)
}
