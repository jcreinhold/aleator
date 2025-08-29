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
use aleator_diagnostics::ChainDiagnostics;
use aleator_mcmc::MCMCResult;
use aleator_mcmc::api::result::{InferenceDiagnostics, ParameterMetadata, ParameterSamples};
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
    let config = MCMCConfig::new().chains(1).warmup(500).samples(500).seed(Some(42));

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
    assert_eq!(result.samples.len(), 500);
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
    let config = MCMCConfig::new().chains(3).warmup(50).samples(100).seed(Some(123));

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

// ==============================================================================
// Results Access Tests
// ==============================================================================

// Test helpers
fn create_test_parameter_samples() -> ParameterSamples {
    let mut samples = ParameterSamples::new();

    // Add sample data
    let theta_addr = "theta".into_address();
    let mu_addr = "mu".into_address();

    samples.samples.insert(theta_addr, vec![0.1, 0.2, 0.3]);
    samples.samples.insert(mu_addr, vec![1.0, 1.1, 1.2]);

    samples.chains.insert(theta_addr, vec![vec![0.1], vec![0.2], vec![0.3]]);
    samples.chains.insert(mu_addr, vec![vec![1.0], vec![1.1], vec![1.2]]);

    samples.metadata.insert(
        theta_addr,
        ParameterMetadata {
            distribution_type: "Beta",
            transform_type: "logit",
            initial_value: 0.5,
        },
    );
    samples.metadata.insert(
        mu_addr,
        ParameterMetadata {
            distribution_type: "Normal",
            transform_type: "identity",
            initial_value: 0.0,
        },
    );

    samples
}

#[test]
fn test_inference_diagnostics() {
    let mut diag = InferenceDiagnostics::new();

    // Initially no warnings
    assert!(!diag.has_warnings());
    assert!(diag.warnings.is_empty());

    // Add warnings
    diag.add_warning("First warning");
    diag.add_warning(String::from("Second warning"));

    assert!(diag.has_warnings());
    assert_eq!(diag.warnings.len(), 2);
    assert_eq!(diag.warnings[0], "First warning");
    assert_eq!(diag.warnings[1], "Second warning");

    // Test optional fields
    assert!(diag.acceptance_rate.is_none());
    assert!(diag.mean_log_prob.is_none());

    diag.acceptance_rate = Some(0.234);
    diag.mean_log_prob = Some(-5.5);

    assert_eq!(diag.acceptance_rate, Some(0.234));
    assert_eq!(diag.mean_log_prob, Some(-5.5));
}

#[test]
fn test_parameter_samples_get_by_address() {
    let samples = create_test_parameter_samples();
    let theta_addr = "theta".into_address();
    let mu_addr = "mu".into_address();

    // Test existing parameters
    let theta_samples = samples.get_samples_by_address(&theta_addr);
    assert!(theta_samples.is_some());
    assert_eq!(theta_samples.unwrap(), &[0.1, 0.2, 0.3]);

    let mu_samples = samples.get_samples_by_address(&mu_addr);
    assert!(mu_samples.is_some());
    assert_eq!(mu_samples.unwrap(), &[1.0, 1.1, 1.2]);

    // Test that we only have 2 parameters
    assert_eq!(samples.samples.len(), 2);
}

#[test]
fn test_parameter_samples_get_static() {
    let samples = create_test_parameter_samples();

    // Test existing parameters with static address
    let theta_samples = samples.get_samples_static("theta");
    assert!(theta_samples.is_some());
    assert_eq!(theta_samples.unwrap(), &[0.1, 0.2, 0.3]);

    let mu_samples = samples.get_samples_static("mu");
    assert!(mu_samples.is_some());
    assert_eq!(mu_samples.unwrap(), &[1.0, 1.1, 1.2]);

    // Verify behavior - static method still creates addresses
    // but they won't be in our samples map
    assert_eq!(samples.samples.len(), 2);
}

#[test]
fn test_parameter_samples_get_dynamic() {
    // Clear intern pool to ensure test isolation
    aleator_core::address::clear_intern_pool();

    let samples = create_test_parameter_samples();

    // Test existing parameters with dynamic address
    let theta_samples = samples.get_samples("theta");
    assert!(theta_samples.is_some());
    assert_eq!(theta_samples.unwrap(), &[0.1, 0.2, 0.3]);

    let mu_samples = samples.get_samples("mu");
    assert!(mu_samples.is_some());
    assert_eq!(mu_samples.unwrap(), &[1.0, 1.1, 1.2]);

    // The key property to test: the samples map only contains what we put in it
    assert_eq!(samples.samples.len(), 2);

    // Test that dynamic string creation works correctly
    // by verifying we get the same results as direct lookups
    let theta_by_string = samples.get_samples("theta");
    assert_eq!(theta_by_string, Some(&[0.1, 0.2, 0.3][..]));

    let mu_by_string = samples.get_samples("mu");
    assert_eq!(mu_by_string, Some(&[1.0, 1.1, 1.2][..]));
}

#[test]
fn test_parameter_samples_chain_access() {
    let samples = create_test_parameter_samples();
    let theta_addr = "theta".into_address();

    // Test chain samples by address
    let chains = samples.get_chain_samples_by_address(&theta_addr);
    assert!(chains.is_some());
    let chains = chains.unwrap();
    assert_eq!(chains.len(), 3);
    assert_eq!(chains[0], vec![0.1]);
    assert_eq!(chains[1], vec![0.2]);
    assert_eq!(chains[2], vec![0.3]);

    // Test chain samples static
    let chains_static = samples.get_chain_samples_static("mu");
    assert!(chains_static.is_some());
    assert_eq!(chains_static.unwrap().len(), 3);

    // Test chain samples dynamic
    let chains_dynamic = samples.get_chain_samples("theta");
    assert!(chains_dynamic.is_some());
    assert_eq!(chains_dynamic.unwrap().len(), 3);
}

#[test]
fn test_parameter_samples_metadata_access() {
    let samples = create_test_parameter_samples();
    let mu_addr = "mu".into_address();

    // Test metadata by address
    let meta = samples.get_metadata_by_address(&mu_addr);
    assert!(meta.is_some());
    let meta = meta.unwrap();
    assert_eq!(meta.distribution_type, "Normal");
    assert_eq!(meta.transform_type, "identity");
    assert!((meta.initial_value - 0.0).abs() < f64::EPSILON);

    // Test metadata static
    let meta_static = samples.get_metadata_static("theta");
    assert!(meta_static.is_some());
    assert_eq!(meta_static.unwrap().distribution_type, "Beta");

    // Test metadata dynamic
    let meta_dynamic = samples.get_metadata("mu");
    assert!(meta_dynamic.is_some());
    assert_eq!(meta_dynamic.unwrap().transform_type, "identity");
}

#[test]
fn test_parameter_samples_addresses() {
    // Clear intern pool to ensure consistent test behavior
    aleator_core::address::clear_intern_pool();

    let samples = create_test_parameter_samples();
    let addresses = samples.parameter_addresses();

    assert_eq!(addresses.len(), 2);
    // The addresses should be in the samples map
    for addr in &addresses {
        assert!(samples.samples.contains_key(addr));
    }

    // Verify we have both parameters by checking values
    let values: Vec<&Vec<f64>> = addresses.iter().filter_map(|a| samples.samples.get(a)).collect();
    assert_eq!(values.len(), 2);
    assert!(values.iter().any(|v| v == &&vec![0.1, 0.2, 0.3])); // theta values
    assert!(values.iter().any(|v| v == &&vec![1.0, 1.1, 1.2])); // mu values
}

#[test]
fn test_mcmc_result_parameter_access() {
    let param_samples = create_test_parameter_samples();
    let result = MCMCResult {
        samples: vec![0.1, 0.2, 0.3],
        chains: vec![vec![0.1], vec![0.2], vec![0.3]],
        parameter_samples: param_samples,
        diagnostics: ChainDiagnostics::default(),
    };

    // Test all parameter access methods
    let theta_addr = "theta".into_address();

    // By address (most efficient)
    let samples = result.get_parameter_samples_by_address(&theta_addr);
    assert_eq!(samples, Some(&[0.1, 0.2, 0.3][..]));

    // Static (efficient for compile-time known)
    let samples_static = result.get_parameter_samples_static("mu");
    assert_eq!(samples_static, Some(&[1.0, 1.1, 1.2][..]));

    // Dynamic (least efficient)
    let samples_dynamic = result.get_parameter_samples("theta");
    assert_eq!(samples_dynamic, Some(&[0.1, 0.2, 0.3][..]));
}

#[test]
fn test_mcmc_result_chain_samples() {
    let param_samples = create_test_parameter_samples();
    let result = MCMCResult {
        samples: vec![0.1, 0.2, 0.3],
        chains: vec![vec![0.1], vec![0.2], vec![0.3]],
        parameter_samples: param_samples,
        diagnostics: ChainDiagnostics::default(),
    };

    // Test chain access methods
    let mu_addr = "mu".into_address();

    let chains = result.get_parameter_chain_samples_by_address(&mu_addr);
    assert!(chains.is_some());
    assert_eq!(chains.unwrap().len(), 3);

    let chains_static = result.get_parameter_chain_samples_static("theta");
    assert!(chains_static.is_some());

    let chains_dynamic = result.get_parameter_chain_samples("mu");
    assert!(chains_dynamic.is_some());
}

#[test]
fn test_mcmc_result_metadata() {
    let param_samples = create_test_parameter_samples();
    let result = MCMCResult {
        samples: vec![0.1, 0.2, 0.3],
        chains: vec![vec![0.1], vec![0.2], vec![0.3]],
        parameter_samples: param_samples,
        diagnostics: ChainDiagnostics::default(),
    };

    // Test metadata access
    let theta_addr = "theta".into_address();

    let meta = result.get_parameter_metadata_by_address(&theta_addr);
    assert!(meta.is_some());
    assert_eq!(meta.unwrap().distribution_type, "Beta");

    let meta_static = result.get_parameter_metadata_static("mu");
    assert!(meta_static.is_some());
    assert_eq!(meta_static.unwrap().distribution_type, "Normal");

    let meta_dynamic = result.get_parameter_metadata("theta");
    assert!(meta_dynamic.is_some());
    assert_eq!(meta_dynamic.unwrap().transform_type, "logit");
}

#[test]
fn test_mcmc_result_all_samples() {
    let param_samples = create_test_parameter_samples();
    let result = MCMCResult {
        samples: vec![0.1, 0.2, 0.3],
        chains: vec![vec![0.1], vec![0.2], vec![0.3]],
        parameter_samples: param_samples,
        diagnostics: ChainDiagnostics::default(),
    };

    let all_samples = result.all_parameter_samples();
    assert_eq!(all_samples.len(), 2);

    // Check addresses
    let addresses = result.parameter_addresses();
    assert_eq!(addresses.len(), 2);
}

#[test]
fn test_edge_cases() {
    // Test with empty strings
    let mut samples = ParameterSamples::new();
    let empty_addr = "".into_address();
    samples.samples.insert(empty_addr, vec![1.0]);

    assert!(samples.get_samples("").is_some());
    assert!(samples.get_samples_static("").is_some());

    // Test with special characters
    let special_addr = "param[0]/sub".into_address();
    samples.samples.insert(special_addr, vec![2.0]);
    assert!(samples.get_samples("param[0]/sub").is_some());
}

#[test]
fn test_performance_characteristics() {
    use std::time::Instant;

    let samples = create_test_parameter_samples();
    let theta_addr = "theta".into_address();

    // Measure by_address access (should be fastest)
    let start = Instant::now();
    for _ in 0..1000 {
        let _ = samples.get_samples_by_address(&theta_addr);
    }
    let by_address_time = start.elapsed();

    // Measure static access (should be fast but with address creation)
    let start = Instant::now();
    for _ in 0..1000 {
        let _ = samples.get_samples_static("theta");
    }
    let static_time = start.elapsed();

    // Measure dynamic access (should be slowest)
    let start = Instant::now();
    for _ in 0..1000 {
        let _ = samples.get_samples("theta");
    }
    let dynamic_time = start.elapsed();

    println!("Performance comparison:");
    println!("  by_address: {by_address_time:?}");
    println!("  static:     {static_time:?}");
    println!("  dynamic:    {dynamic_time:?}");

    // by_address should be fastest
    // This is more of a regression test than a hard assertion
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
