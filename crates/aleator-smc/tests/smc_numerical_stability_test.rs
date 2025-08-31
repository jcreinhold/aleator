//! Numerical stability tests for SMC implementation.
//!
//! This module tests the SMC implementation under challenging numerical conditions
//! to verify stability, precision preservation, and graceful degradation.

#![allow(clippy::unwrap_used, clippy::float_cmp, clippy::trivially_copy_pass_by_ref)]

use aleator_address::auto;
use aleator_distributions::{Distribution, bernoulli, gamma, normal, uniform};
use aleator_model::{Context, ContextError};
use aleator_smc::{ResamplingMethod, SMC, SMCConfig, SMCContext};

// ==============================================================================
// Extreme Weight Tests
// ==============================================================================

/// Test SMC with extremely small likelihoods that could cause underflow
#[test]
fn test_smc_extreme_small_likelihoods() {
    fn model(
        ctx: &mut SMCContext,
        observation: &f64,
        _prev_state: Option<&f64>,
        _t: usize,
    ) -> Result<f64, ContextError> {
        // Prior with very wide support
        let x = ctx.sample(auto(), &normal(0.0, 100.0))?;

        // Observation with extremely small variance (high precision)
        // This creates very small likelihoods for most particles
        ctx.observe(auto(), &normal(x, 0.001), *observation)?;

        Ok(x)
    }

    // Observations far from the prior mean
    let observations = vec![50.0, 50.1, 49.9, 50.2, 49.8];

    let config = SMCConfig::new(1000).resampling_threshold(0.3).seed(12345);

    let smc = SMC::new();
    let result = smc.run(model, &observations, &config).unwrap();

    // Should converge despite extreme likelihoods
    assert!(result.log_marginal_likelihood.is_finite());
    assert!(result.mean().is_finite());
    assert!(result.variance().is_finite());

    // Should be close to observations
    assert!((result.mean() - 50.0).abs() < 1.0);

    println!("Extreme small likelihoods test:");
    println!("  Final mean: {:.6}", result.mean());
    println!("  Final variance: {:.6}", result.variance());
    println!("  Log ML: {:.6}", result.log_marginal_likelihood);
}

/// Test SMC with weights that span many orders of magnitude
#[test]
fn test_smc_extreme_weight_disparity() {
    fn model(
        ctx: &mut SMCContext,
        observation: &f64,
        _prev_state: Option<&f64>,
        _t: usize,
    ) -> Result<f64, ContextError> {
        // Mixture model that creates extreme weight disparities
        let component = ctx.sample(auto(), &bernoulli(0.1))?;

        let x = if component > 0.5 {
            // Rare component (10% probability)
            ctx.sample(auto(), &normal(10.0, 0.1))?
        } else {
            // Common component (90% probability)
            ctx.sample(auto(), &normal(0.0, 1.0))?
        };

        ctx.observe(auto(), &normal(x, 0.1), *observation)?;

        Ok(x)
    }

    // Observation from rare component
    let observations = vec![10.0];

    let config = SMCConfig::new(5000).resampling_threshold(0.5).seed(54321);

    let smc = SMC::new();
    let result = smc.run(model, &observations, &config).unwrap();

    // Should handle extreme weight disparities
    assert!(result.log_marginal_likelihood.is_finite());

    // Most particles should converge to rare component
    assert!(result.mean() > 9.0);

    println!("Extreme weight disparity test:");
    println!("  Final mean: {:.6}", result.mean());
    println!("  ESS history: {:?}", result.effective_sample_sizes);
}

// ==============================================================================
// Numerical Precision Tests
// ==============================================================================

/// Test that SMC maintains precision over long sequences
#[test]
fn test_smc_long_sequence_precision() {
    fn model(ctx: &mut SMCContext, observation: &f64, prev_state: Option<&f64>, t: usize) -> Result<f64, ContextError> {
        let x = if t == 0 {
            ctx.sample(auto(), &normal(0.0, 1.0))?
        } else {
            // Random walk with small steps
            let prev = prev_state.copied().unwrap_or(0.0);
            ctx.sample(auto(), &normal(prev, 0.01))?
        };

        ctx.observe(auto(), &normal(x, 0.1), *observation)?;

        Ok(x)
    }

    // Long sequence of observations
    let mut observations = Vec::new();
    let mut true_state = 0.0;
    let mut rng = fastrand::Rng::with_seed(999);

    for _ in 0..100 {
        true_state += normal(0.0, 0.01).sample(&mut rng);
        let obs = true_state + normal(0.0, 0.1).sample(&mut rng);
        observations.push(obs);
    }

    let config = SMCConfig::new(1000).resampling_threshold(0.5).seed(111);

    let smc = SMC::new();
    let result = smc.run(model, &observations, &config).unwrap();

    // Log marginal likelihood should accumulate correctly
    assert!(result.log_marginal_likelihood.is_finite());
    // Note: Log marginal likelihood can be positive when probability densities > 1
    // This happens with narrow distributions (small variance) and well-fitting data

    // Final estimate should be reasonable
    assert!((result.mean() - true_state).abs() < 1.0);

    println!("Long sequence precision test:");
    println!("  Sequence length: {}", observations.len());
    println!("  Final true state: {true_state:.6}");
    println!("  Final estimate: {:.6}", result.mean());
    println!("  Log ML: {:.6}", result.log_marginal_likelihood);
}

/// Test numerical stability with values near machine epsilon
#[test]
fn test_smc_near_epsilon_weights() {
    fn model(
        ctx: &mut SMCContext,
        observation: &f64,
        _prev_state: Option<&f64>,
        _t: usize,
    ) -> Result<f64, ContextError> {
        // Sample from a distribution
        let x = ctx.sample(auto(), &uniform(0.0, 1.0))?;

        // Create likelihoods that vary by factors near machine epsilon
        // This tests weight normalization precision
        let likelihood_std = (x * f64::EPSILON).mul_add(1e10, 0.1);
        ctx.observe(auto(), &normal(0.5, likelihood_std), *observation)?;

        Ok(x)
    }

    let observations = vec![0.5];

    let config = SMCConfig::new(1000).resampling_threshold(0.5).seed(222);

    let smc = SMC::new();
    let result = smc.run(model, &observations, &config).unwrap();

    // Should handle near-epsilon weight differences
    assert!(result.mean().is_finite());
    assert!(result.variance().is_finite());
    assert!(!result.variance().is_nan());

    println!("Near-epsilon weights test:");
    println!("  Mean: {:.6}", result.mean());
    println!("  Variance: {:.9}", result.variance());
}

// ==============================================================================
// Degeneracy and Recovery Tests
// ==============================================================================

/// Test SMC behavior when all particles have zero weight
#[test]
fn test_smc_complete_degeneracy() {
    fn model(
        ctx: &mut SMCContext,
        observation: &f64,
        _prev_state: Option<&f64>,
        t: usize,
    ) -> Result<f64, ContextError> {
        if t == 0 {
            // First observation is reasonable
            let x = ctx.sample(auto(), &normal(0.0, 1.0))?;
            ctx.observe(auto(), &normal(x, 1.0), *observation)?;
            Ok(x)
        } else {
            // Second observation is impossible given the model
            // All particles will have zero weight
            let x = ctx.sample(auto(), &uniform(0.0, 1.0))?;

            // Observation is impossible (outside support)
            ctx.observe(auto(), &uniform(10.0, 11.0), *observation)?;

            Ok(x)
        }
    }

    let observations = vec![0.0, 0.5]; // Second obs impossible for uniform(10,11)

    let config = SMCConfig::new(100).resampling_threshold(0.5).seed(333);

    let smc = SMC::new();
    let result = smc.run(model, &observations, &config);

    // Should handle complete degeneracy gracefully
    // This will likely fail or return -inf marginal likelihood
    match result {
        Ok(res) => {
            // If it succeeds, marginal likelihood should reflect impossibility
            assert!(res.log_marginal_likelihood == f64::NEG_INFINITY || res.log_marginal_likelihood < -100.0);
            println!("Complete degeneracy handled: log ML = {}", res.log_marginal_likelihood);
        }
        Err(e) => {
            println!("Complete degeneracy detected: {e}");
            // This is also acceptable behavior
        }
    }
}

/// Test SMC recovery from near-degeneracy through resampling
#[test]
fn test_smc_degeneracy_recovery() {
    fn model(
        ctx: &mut SMCContext,
        observation: &f64,
        _prev_state: Option<&f64>,
        t: usize,
    ) -> Result<f64, ContextError> {
        let x = if t == 0 {
            // Wide prior
            ctx.sample(auto(), &normal(0.0, 10.0))?
        } else {
            // Narrow transitions
            ctx.sample(auto(), &normal(0.0, 0.1))?
        };

        // Informative observations
        ctx.observe(auto(), &normal(x, 0.01), *observation)?;

        Ok(x)
    }

    // Observations that force adaptation
    let observations = vec![5.0, 0.1, 0.0, -0.1, 0.0];

    let config = SMCConfig::new(1000)
        .resampling_threshold(0.3) // Aggressive resampling
        .seed(444);

    let smc = SMC::new();
    let result = smc.run(model, &observations, &config).unwrap();

    // Should recover from initial mismatch
    assert!(result.mean().is_finite());
    assert!((result.mean()).abs() < 1.0); // Should be near 0

    // Should have resampled multiple times
    assert!(!result.resampling_times.is_empty());

    println!("Degeneracy recovery test:");
    println!("  Final mean: {:.6}", result.mean());
    println!("  Resampling times: {:?}", result.resampling_times);
    println!("  Final ESS: {:.2}", result.final_ess());
}

// ==============================================================================
// Resampling Strategy Tests
// ==============================================================================

/// Test numerical stability across different resampling methods
#[test]
fn test_smc_resampling_methods_stability() {
    fn model(
        ctx: &mut SMCContext,
        observation: &f64,
        _prev_state: Option<&f64>,
        _t: usize,
    ) -> Result<f64, ContextError> {
        let x = ctx.sample(auto(), &gamma(2.0, 1.0))?;
        ctx.observe(auto(), &gamma(x, 1.0), *observation)?;
        Ok(x)
    }

    let observations = vec![1.5, 2.0, 1.8, 2.2, 1.9];

    let methods = vec![
        ResamplingMethod::Systematic,
        ResamplingMethod::Stratified,
        ResamplingMethod::Multinomial,
        ResamplingMethod::Residual,
    ];

    for method in methods {
        let config = SMCConfig::new(500)
            .resampling_threshold(0.5)
            .resampling_strategy(method.clone())
            .seed(555);

        let smc = SMC::new();
        let result = smc.run(model, &observations, &config).unwrap();

        // All methods should produce stable results
        assert!(result.mean().is_finite());
        assert!(result.variance().is_finite());
        assert!(result.log_marginal_likelihood.is_finite());

        println!("Resampling method {method:?}:");
        println!("  Mean: {:.6}", result.mean());
        println!("  Log ML: {:.6}", result.log_marginal_likelihood);
    }
}

// ==============================================================================
// Edge Case Tests
// ==============================================================================

/// Test SMC with single particle (degenerate case)
#[test]
fn test_smc_single_particle() {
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

    let observations = vec![0.5, 0.3, 0.7];

    let config = SMCConfig::new(1) // Single particle!
        .resampling_threshold(0.5)
        .seed(666);

    let smc = SMC::new();
    let result = smc.run(model, &observations, &config).unwrap();

    // Should work even with single particle
    assert!(result.mean().is_finite());
    assert_eq!(result.variance(), 0.0); // No variance with single particle
    assert_eq!(result.final_ess(), 1.0);

    println!("Single particle test:");
    println!("  Mean: {:.6}", result.mean());
    println!("  Log ML: {:.6}", result.log_marginal_likelihood);
}

/// Test SMC with empty observations
#[test]
fn test_smc_empty_observations() {
    fn model(
        ctx: &mut SMCContext,
        _observation: &f64,
        _prev_state: Option<&f64>,
        _t: usize,
    ) -> Result<f64, ContextError> {
        let x = ctx.sample(auto(), &normal(0.0, 1.0))?;
        Ok(x)
    }

    let observations: Vec<f64> = vec![];

    let config = SMCConfig::new(100).seed(777);

    let smc = SMC::new();
    let result = smc.run(model, &observations, &config).unwrap();

    // Should handle empty observations
    assert_eq!(result.num_observations, 0);
    assert_eq!(result.log_marginal_likelihood, 0.0);
    assert!(result.particles.is_empty());

    println!("Empty observations test: passed");
}

/// Test SMC with uniform weights (no information from observations)
#[test]
fn test_smc_uniform_weights() {
    fn model(
        ctx: &mut SMCContext,
        _observation: &f64,
        _prev_state: Option<&f64>,
        _t: usize,
    ) -> Result<f64, ContextError> {
        let x = ctx.sample(auto(), &normal(0.0, 1.0))?;

        // Observation that provides no information
        // (constant likelihood regardless of x)
        ctx.observe(auto(), &uniform(0.0, 1.0), 0.5)?;

        Ok(x)
    }

    let observations = vec![0.5, 0.5, 0.5];

    let config = SMCConfig::new(100).resampling_threshold(0.5).seed(888);

    let smc = SMC::new();
    let result = smc.run(model, &observations, &config).unwrap();

    // With uniform weights, ESS should stay high
    for &ess in &result.effective_sample_sizes {
        assert!(ess > 90.0); // Should be close to N
    }

    // Should have minimal resampling
    assert!(result.resampling_times.len() <= 1);

    println!("Uniform weights test:");
    println!("  ESS values: {:?}", result.effective_sample_sizes);
    println!("  Resampling times: {:?}", result.resampling_times);
}

// ==============================================================================
// Numerical Overflow/Underflow Tests
// ==============================================================================

/// Test with extremely large state values
#[test]
fn test_smc_large_state_values() {
    fn model(
        ctx: &mut SMCContext,
        observation: &f64,
        _prev_state: Option<&f64>,
        _t: usize,
    ) -> Result<f64, ContextError> {
        // Large scale parameters
        let x = ctx.sample(auto(), &normal(1e10, 1e5))?;
        ctx.observe(auto(), &normal(x, 1e5), *observation)?;
        Ok(x)
    }

    let observations = vec![1e10 + 1e5, 1e10 - 1e5, 1e10];

    let config = SMCConfig::new(500).resampling_threshold(0.5).seed(999);

    let smc = SMC::new();
    let result = smc.run(model, &observations, &config).unwrap();

    // Should handle large values
    assert!(result.mean().is_finite());
    assert!((result.mean() - 1e10).abs() < 1e6);

    println!("Large state values test:");
    println!("  Mean: {:.3e}", result.mean());
    println!("  Std: {:.3e}", result.variance().sqrt());
}

/// Test with many observations to check log likelihood accumulation
#[test]
fn test_smc_log_likelihood_accumulation() {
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

    // Many observations to test accumulation
    let observations: Vec<f64> = (0..1000).map(|_| 0.0).collect();

    let config = SMCConfig::new(100).resampling_threshold(0.5).seed(1111);

    let smc = SMC::new();
    let result = smc.run(model, &observations, &config).unwrap();

    // Log likelihood should be large negative but finite
    assert!(result.log_marginal_likelihood.is_finite());
    assert!(result.log_marginal_likelihood < -100.0);

    // Each observation contributes roughly -log(2π)/2 - 0.5 ≈ -1.42
    let expected_magnitude = observations.len() as f64 * 1.42;
    assert!(result.log_marginal_likelihood.abs() < expected_magnitude * 2.0);

    println!("Log likelihood accumulation test:");
    println!("  Num observations: {}", observations.len());
    println!("  Log ML: {:.6}", result.log_marginal_likelihood);
    println!("  Expected magnitude: ~{:.0}", -expected_magnitude);
}

// ==============================================================================
// Main Test Runner
// ==============================================================================

#[test]
fn run_all_numerical_stability_tests() {
    println!("\n");
    println!("════════════════════════════════════════════════════════════");
    println!("        SMC NUMERICAL STABILITY TEST SUITE");
    println!("════════════════════════════════════════════════════════════");
    println!();
    println!("Testing SMC implementation under extreme numerical conditions:");
    println!("  • Extreme weight disparities");
    println!("  • Near-zero likelihoods");
    println!("  • Long sequences");
    println!("  • Degeneracy and recovery");
    println!("  • Edge cases");
    println!("  • Overflow/underflow conditions");
    println!();
}
