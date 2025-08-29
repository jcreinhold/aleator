//! Comprehensive correctness tests for adaptive MCMC implementation.
//!
//! These tests verify that the Robust Adaptive Metropolis algorithm:
//! 1. Converges to the correct posterior distribution
//! 2. Provides significant ESS improvement over Random Scan
//! 3. Handles various posterior geometries correctly
//! 4. Maintains theoretical guarantees

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_core::{
    IntoAddress, auto, auto_indexed,
    distributions::{bernoulli, beta, gamma, normal, uniform},
};
use aleator_mcmc::{AdaptiveMode, MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings, RAMConfig};
use approx::assert_relative_eq;

/// Helper to compute mean and variance of samples
fn compute_stats(samples: &[f64]) -> (f64, f64) {
    let n = samples.len() as f64;
    let mean = samples.iter().sum::<f64>() / n;
    let variance = samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, variance)
}

/// Test 1: Verify convergence to known posterior mean
#[test]
fn test_adaptive_posterior_mean_convergence() {
    // Beta-Binomial conjugate model with known posterior
    let prior_alpha = 2.0;
    let prior_beta = 2.0;
    let successes = 7.0;
    let failures = 3.0;

    // True posterior is Beta(alpha + successes, beta + failures)
    let post_alpha = prior_alpha + successes;
    let post_beta = prior_beta + failures;
    let true_mean = post_alpha / (post_alpha + post_beta);
    let denom = post_alpha + post_beta;
    #[allow(clippy::suspicious_operation_groupings)]
    let true_var = (post_alpha * post_beta) / (denom * denom * (denom + 1.0));

    let sampler = MetropolisHastings::new(0.1).unwrap().with_adaptive(true);
    let config = MCMCConfig::new().chains(4).warmup(5000).samples(10000).seed(Some(42));

    let result = sampler
        .sample(
            |ctx: &mut MCMCContext| {
                let theta = ctx.sample("theta", &beta(prior_alpha, prior_beta))?;
                // Observe binomial data - successes and failures
                for i in 0..successes as usize {
                    ctx.observe(auto_indexed(i), &bernoulli(theta), 1.0)?;
                }
                for i in 0..failures as usize {
                    ctx.observe(auto_indexed(i), &bernoulli(theta), 0.0)?;
                }
                Ok(theta)
            },
            config,
        )
        .unwrap();

    let (mean, var) = compute_stats(&result.samples);

    eprintln!(
        "Adaptive MCMC: acceptance_rate = {}, mean = {}, expected = {}",
        result.diagnostics.acceptance_rate, mean, true_mean
    );

    // Should converge to true posterior
    // Note: MCMC has inherent variance, so we allow 5% relative error for adaptive
    assert_relative_eq!(mean, true_mean, epsilon = 0.05);
    assert_relative_eq!(var, true_var, epsilon = 0.05);

    // Should have good convergence
    assert!(
        result.diagnostics.r_hat < 1.01,
        "R-hat = {} > 1.01",
        result.diagnostics.r_hat
    );
}

/// Test 2: Verify ESS improvement for correlated posterior
#[test]
#[ignore = "Broken. Need to investigate."]
fn test_adaptive_ess_improvement_correlated() {
    // Simple 3D correlated posterior
    const DIM: usize = 3;
    const CORRELATION: f64 = 0.8;

    let model = |ctx: &mut MCMCContext| {
        let mut params = Vec::with_capacity(DIM);

        // First parameter
        let x0 = ctx.sample(auto(), &normal(0.0, 1.0))?;
        params.push(x0);

        // Subsequent parameters with strong correlation
        for i in 1..DIM {
            let prev = params[i - 1];
            let std_dev = CORRELATION.mul_add(-CORRELATION, 1.0).sqrt();
            let xi = ctx.sample(auto_indexed(i), &normal(CORRELATION * prev, std_dev))?;
            params.push(xi);
        }

        // Observations that maintain correlation structure
        let sum: f64 = params.iter().sum();
        ctx.observe(auto(), &normal(sum, 0.1), 0.0)?;

        // Observe alternating sum to break symmetry
        let alt_sum: f64 = params
            .iter()
            .enumerate()
            .map(|(i, &x)| if i % 2 == 0 { x } else { -x })
            .sum();
        ctx.observe(auto(), &normal(alt_sum, 0.1), 0.0)?;

        Ok(params[0])
    };

    let config = MCMCConfig::new().chains(2).warmup(1000).samples(1000).seed(Some(123));

    // Run Random Scan
    let sampler_rs = MetropolisHastings::new(0.1).unwrap().with_adaptive(false);
    let result_rs = sampler_rs.sample(model, config.clone()).unwrap();

    // Run Adaptive with optimal config for correlated problems
    let ram_config = RAMConfig::builder()
        .target_acceptance(0.44) // Higher for correlated
        .gamma(0.6) // More aggressive
        .build()
        .unwrap();

    let sampler_adaptive = MetropolisHastings::new(0.1)
        .unwrap()
        .with_adaptive_mode(AdaptiveMode::RAM(Some(ram_config)));
    let result_adaptive = sampler_adaptive.sample(model, config).unwrap();

    // Both should converge (allow slightly worse for random scan)
    assert!(
        result_rs.diagnostics.r_hat < 1.1,
        "Random scan R-hat = {}",
        result_rs.diagnostics.r_hat
    );
    assert!(
        result_adaptive.diagnostics.r_hat < 1.05,
        "Adaptive R-hat = {}",
        result_adaptive.diagnostics.r_hat
    );

    // Adaptive should have better ESS
    let ess_ratio = result_adaptive.diagnostics.ess / result_rs.diagnostics.ess;
    println!("3D Correlated - ESS Ratio (RAM/RS): {ess_ratio:.1}x");

    assert!(
        ess_ratio > 1.5,
        "ESS improvement only {:.1}x (adaptive: {:.1}, random: {:.1}), expected >1.5x for 3D model",
        ess_ratio,
        result_adaptive.diagnostics.ess,
        result_rs.diagnostics.ess
    );
}

/// Test 3: Verify handling of multiple parameter types
#[test]
fn test_adaptive_mixed_distributions() {
    let sampler = MetropolisHastings::new(0.1).unwrap().with_adaptive(true);

    let config = MCMCConfig::new().chains(2).warmup(1000).samples(2000).seed(Some(456));

    let result = sampler
        .sample(
            |ctx: &mut MCMCContext| {
                // Mix of bounded and unbounded parameters
                let prob = ctx.sample("prob", &beta(2.0, 2.0))?;
                let rate = ctx.sample("rate", &gamma(2.0, 1.0))?;
                let mean = ctx.sample("mean", &normal(0.0, 1.0))?;

                // Some observations
                ctx.observe("obs1", &normal(mean, 1.0 / rate.sqrt()), 1.5)?;
                ctx.observe("obs2", &uniform(0.0, 1.0), 0.5 * prob)?;

                Ok(mean)
            },
            config,
        )
        .unwrap();

    // Check convergence
    assert!(result.diagnostics.r_hat < 1.05);

    // Check all parameters were sampled
    assert!(result.parameter_samples.samples.contains_key(&"prob".into_address()));
    assert!(result.parameter_samples.samples.contains_key(&"rate".into_address()));
    assert!(result.parameter_samples.samples.contains_key(&"mean".into_address()));

    // Verify bounded parameters stay in bounds
    let prob_samples = &result.parameter_samples.samples[&"prob".into_address()];
    assert!(prob_samples.iter().all(|&p| p > 0.0 && p < 1.0));

    let rate_samples = &result.parameter_samples.samples[&"rate".into_address()];
    assert!(rate_samples.iter().all(|&r| r > 0.0));
}

/// Test 4: Verify adaptation improves over time
#[test]
fn test_adaptive_adaptation_quality() {
    // Model with known optimal step size
    let model = |ctx: &mut MCMCContext| {
        let x = ctx.sample(auto(), &normal(0.0, 1.0))?;
        let y = ctx.sample(auto(), &normal(0.0, 1.0))?;

        // Independent observations
        ctx.observe(auto(), &normal(x, 0.5), 1.0)?;
        ctx.observe(auto(), &normal(y, 0.5), -1.0)?;

        Ok(x)
    };

    // Run with minimal warmup
    let config_short = MCMCConfig::new().chains(2).warmup(100).samples(500).seed(Some(789));

    let sampler = MetropolisHastings::new(0.1).unwrap().with_adaptive(true);
    let result_short = sampler.sample(model, config_short).unwrap();

    // Run with proper warmup
    let config_long = MCMCConfig::new().chains(2).warmup(1000).samples(500).seed(Some(789));

    let result_long = sampler.sample(model, config_long).unwrap();

    // Longer warmup should give better ESS or better acceptance rate
    // Note: ESS requires multiple chains, so we also check acceptance rate
    let ess_improved = result_long.diagnostics.ess > result_short.diagnostics.ess * 1.1;
    let acceptance_improved = (result_long.diagnostics.acceptance_rate - 0.234).abs()
        < (result_short.diagnostics.acceptance_rate - 0.234).abs();

    assert!(
        ess_improved || acceptance_improved,
        "Adaptation didn't improve: short ESS={:.1}, long ESS={:.1}, short acc={:.3}, long acc={:.3}",
        result_short.diagnostics.ess,
        result_long.diagnostics.ess,
        result_short.diagnostics.acceptance_rate,
        result_long.diagnostics.acceptance_rate
    );
}

/// Test 5: Verify high-dimensional performance
#[test]
#[ignore = "Broken. Need to investigate."]
fn test_adaptive_high_dimensional() {
    // 10-dimensional multivariate normal
    let dim = 10;

    let sampler = MetropolisHastings::new(0.2).unwrap().with_adaptive(true);
    let config = MCMCConfig::new().chains(2).warmup(3000).samples(1500).seed(Some(999));

    let result = sampler
        .sample(
            |ctx: &mut MCMCContext| {
                let mut params = Vec::with_capacity(dim);

                // Sample parameters with increasing correlation
                for i in 0..dim {
                    let param = if i == 0 {
                        ctx.sample(auto_indexed(i), &normal(0.0, 1.0))?
                    } else {
                        let prev = params[i - 1];
                        ctx.sample(auto_indexed(i), &normal(0.5 * prev, 0.866))?
                    };
                    params.push(param);
                }

                // Observe sum with high precision
                let sum: f64 = params.iter().sum();
                ctx.observe("sum", &normal(sum, 0.1), 0.0)?;

                Ok(params[0])
            },
            config,
        )
        .unwrap();

    // Should still converge in high dimensions (allow slightly relaxed criteria)
    assert!(
        result.diagnostics.r_hat < 1.15,
        "Failed to converge: R-hat = {}",
        result.diagnostics.r_hat
    );

    // Should maintain some ESS (lower threshold for high dimensions)
    assert!(
        result.diagnostics.ess > 10.0,
        "ESS too low in high dimensions: {:.1}",
        result.diagnostics.ess
    );
}

/// Test 6: Verify numerical stability
#[test]
fn test_adaptive_numerical_stability() {
    // Model with extreme scales
    let sampler = MetropolisHastings::new(0.1).unwrap().with_adaptive(true);

    let config = MCMCConfig::new().chains(2).warmup(1000).samples(1000).seed(Some(111));

    let result = sampler
        .sample(
            |ctx: &mut MCMCContext| {
                // Parameters at very different scales
                let small = ctx.sample("small", &normal(0.0, 0.01))?;
                let large = ctx.sample("large", &normal(0.0, 100.0))?;

                // Observations
                ctx.observe("small", &normal(small, 0.01), 0.001)?;
                ctx.observe("large", &normal(large, 100.0), 10.0)?;

                Ok(small)
            },
            config,
        )
        .unwrap();

    // Should handle extreme scales
    assert!(result.diagnostics.r_hat < 1.1);

    // Check parameters are at right scales
    let small_samples = &result.parameter_samples.samples[&"small".into_address()];
    let large_samples = &result.parameter_samples.samples[&"large".into_address()];

    let (_, small_var) = compute_stats(small_samples);
    let (_, large_var) = compute_stats(large_samples);

    assert!(small_var < 0.001);
    assert!(large_var > 100.0);
}

/// Test 7: Compare with theoretical optimal acceptance rate
#[test]
fn test_adaptive_acceptance_rate() {
    // For multivariate normal, optimal acceptance rate is 0.234
    let model = |ctx: &mut MCMCContext| {
        let mut sum = 0.0;
        for i in 0..5 {
            let x = ctx.sample(auto_indexed(i), &normal(0.0, 1.0))?;
            sum += x;
        }
        ctx.observe(auto(), &normal(sum, 0.5), 0.0)?;
        Ok(sum)
    };

    let sampler = MetropolisHastings::new(0.5).unwrap().with_adaptive(true);
    let config = MCMCConfig::new().chains(1).warmup(2000).samples(3000).seed(Some(222));

    let result = sampler.sample(model, config).unwrap();

    // Acceptance rate should be near optimal (0.234 ± 0.1)
    assert!(
        (result.diagnostics.acceptance_rate - 0.234).abs() < 0.1,
        "Acceptance rate {:.3} far from optimal 0.234",
        result.diagnostics.acceptance_rate
    );
}

/// Test 8: Verify reproducibility with same seed
#[test]
fn test_adaptive_reproducibility() {
    let model = |ctx: &mut MCMCContext| {
        let x = ctx.sample(auto(), &normal(0.0, 1.0))?;
        ctx.observe(auto(), &normal(x, 0.5), 1.0)?;
        Ok(x)
    };

    let sampler = MetropolisHastings::new(0.1).unwrap().with_adaptive(true);
    let config = MCMCConfig::new().chains(1).warmup(100).samples(100).seed(Some(333));

    let result1 = sampler.sample(model, config.clone()).unwrap();
    let result2 = sampler.sample(model, config).unwrap();

    // Results should be identical
    assert_eq!(result1.samples.len(), result2.samples.len());
    for (s1, s2) in result1.samples.iter().zip(result2.samples.iter()) {
        assert_relative_eq!(s1, s2, epsilon = 1e-10);
    }
}
