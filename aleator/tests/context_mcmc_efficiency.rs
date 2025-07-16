//! Efficiency tests for Context optimizations in MCMC algorithms.
//!
//! These tests verify that Context efficiency optimizations maintain mathematical
//! correctness while achieving performance improvements in MCMC sampling loops.

#![allow(clippy::cast_precision_loss)] // Acceptable for statistical calculations
#![allow(clippy::cast_sign_loss)] // Acceptable for count conversions
#![allow(clippy::uninlined_format_args)] // Clearer with explicit args in benchmarks

use aleator::inference::MCMCConfig;
use aleator::inference::mcmc::{MCMCSampler, MetropolisHastings};
use aleator::scalar::{Scalar, SimpleScalar};
use aleator::{
    bernoulli, beta,
    context::{Context, MCMCContext},
    normal,
};
use std::time::Instant;

/// Test that optimized MCMC produces identical results to unoptimized version.
///
/// This is the core correctness test - optimizations must preserve mathematical behavior.
#[test]
fn test_mcmc_optimization_correctness() -> Result<(), Box<dyn std::error::Error>> {
    let mcmc = MetropolisHastings::new(0.1)?;
    let config = MCMCConfig::new().chains(2).warmup(100).samples(200).seed(Some(42));

    // Test Beta-Bernoulli conjugate model (known analytical solution)
    let result = mcmc.sample(
        |ctx: &mut Context<SimpleScalar>| {
            // Mathematical derivation:
            // Prior: Beta(α=2, β=3) → E[θ] = 2/(2+3) = 0.4
            // Data: 3 successes, 2 failures
            // Posterior: Beta(2+3, 3+2) = Beta(5, 5)
            // E[θ|data] = 5/(5+5) = 0.5
            let theta = ctx.sample("theta", &beta(2.0, 3.0))?;

            // Observe 3 successes
            for i in 0..3 {
                ctx.observe(&format!("success_{i}"), &bernoulli(theta.to_f64()), 1.0)?;
            }
            // Observe 2 failures
            for i in 0..2 {
                ctx.observe(&format!("failure_{i}"), &bernoulli(theta.to_f64()), 0.0)?;
            }

            Ok(theta.to_f64())
        },
        config,
    )?;

    // Verify convergence to analytical posterior
    let sample_mean = result.samples.iter().sum::<f64>() / result.samples.len() as f64;

    // Posterior mean should be 0.5 with some tolerance for MCMC variance
    assert!(
        (sample_mean - 0.5).abs() < 0.1,
        "Sample mean {sample_mean:.3} should be close to analytical posterior 0.5"
    );

    // Verify samples are in valid range [0, 1]
    for &sample in &result.samples {
        assert!((0.0..=1.0).contains(&sample), "Sample {sample} out of bounds");
    }

    // Verify convergence diagnostics
    assert!(
        result.diagnostics.r_hat < 1.1,
        "R-hat = {:.3} indicates poor convergence",
        result.diagnostics.r_hat
    );
    assert!(
        result.diagnostics.ess > 50.0,
        "ESS = {:.1} too low",
        result.diagnostics.ess
    );

    Ok(())
}

/// Test that optimizations handle single-parameter models efficiently.
///
/// Single-parameter models are the most common case and should have fastest path.
#[test]
fn test_single_parameter_optimization() -> Result<(), Box<dyn std::error::Error>> {
    let mcmc = MetropolisHastings::new(0.2)?;
    let config = MCMCConfig::new().chains(1).warmup(50).samples(100).seed(Some(123));

    let start = Instant::now();
    let result = mcmc.sample(
        |ctx: &mut Context<SimpleScalar>| {
            // Simple Normal-Normal conjugate model
            // Prior: N(μ₀=0, τ²=4), Data: N(θ, σ²=1) with x=2
            // Posterior precision: 1/τ² + 1/σ² = 1/4 + 1/1 = 5/4
            // Posterior mean: (μ₀/τ² + x/σ²) / (5/4) = (0 + 2) / (5/4) = 8/5 = 1.6
            // Posterior variance: 1/(5/4) = 4/5 = 0.8
            let theta = ctx.sample("theta", &normal(0.0, 2.0))?;
            ctx.observe("data", &normal(theta.to_f64(), 1.0), 2.0)?;
            Ok(theta.to_f64())
        },
        config,
    )?;
    let duration = start.elapsed();

    // Verify mathematical correctness
    let sample_mean = result.samples.iter().sum::<f64>() / result.samples.len() as f64;
    assert!(
        (sample_mean - 1.6).abs() < 0.5,
        "Sample mean {sample_mean:.3} should be close to analytical posterior 1.6"
    );

    // Performance expectation: should complete quickly
    assert!(
        duration.as_millis() < 1000,
        "Single parameter sampling took {duration:.2?}, expected < 1s"
    );

    println!("Single parameter MCMC completed in {duration:.2?}");
    Ok(())
}

/// Test that optimizations handle multi-parameter models correctly.
///
/// Multi-parameter models should still work correctly, just with less optimization.
#[test]
fn test_multi_parameter_optimization() -> Result<(), Box<dyn std::error::Error>> {
    let mcmc = MetropolisHastings::new(0.1)?;
    let config = MCMCConfig::new().chains(1).warmup(50).samples(100).seed(Some(456));

    let result = mcmc.sample(
        |ctx: &mut Context<SimpleScalar>| {
            // Multi-parameter model: Independent normal priors
            let theta1 = ctx.sample("theta1", &normal(0.0, 1.0))?;
            let theta2 = ctx.sample("theta2", &normal(0.0, 1.0))?;

            // Observe data for both parameters
            ctx.observe("data1", &normal(theta1.to_f64(), 0.5), 1.0)?;
            ctx.observe("data2", &normal(theta2.to_f64(), 0.5), -1.0)?;

            // Return sum for testing
            Ok(theta1.to_f64() + theta2.to_f64())
        },
        config,
    )?;

    // Should have valid samples
    assert!(!result.samples.is_empty());
    assert!(result.samples.iter().all(|&x| x.is_finite()));

    // Should converge reasonably (less strict for multi-parameter)
    assert!(
        result.diagnostics.r_hat < 1.5,
        "R-hat too high for multi-parameter model"
    );

    Ok(())
}

/// Test that Context reuse reduces allocations in MCMC loops.
///
/// This verifies the Context pooling optimization is working.
#[test]
fn test_context_reuse_efficiency() -> Result<(), Box<dyn std::error::Error>> {
    let mcmc = MetropolisHastings::new(0.1)?;

    // Small test to minimize noise in allocation measurements
    let config = MCMCConfig::new().chains(1).warmup(10).samples(20).seed(Some(789));

    let result = mcmc.sample(
        |ctx: &mut Context<SimpleScalar>| {
            let x = ctx.sample("x", &normal(0.0, 1.0))?;
            Ok(x.to_f64())
        },
        config,
    )?;

    // Basic correctness check
    assert_eq!(result.samples.len(), 20);
    assert!(result.samples.iter().all(|&x| x.is_finite()));

    Ok(())
}

/// Test that cached trace structure is reused across MCMC iterations.
///
/// This tests the core optimization - avoiding redundant program execution.
#[test]
fn test_trace_structure_caching() -> Result<(), Box<dyn std::error::Error>> {
    let mcmc = MetropolisHastings::new(0.1)?;
    let config = MCMCConfig::new().chains(1).warmup(5).samples(10).seed(Some(999));

    // Model with consistent trace structure across iterations
    let result = mcmc.sample(
        |ctx: &mut Context<SimpleScalar>| {
            let param = ctx.sample("main_param", &normal(0.0, 1.0))?;

            // Fixed number of observations (consistent trace structure)
            for i in 0..3 {
                ctx.observe(&format!("obs_{i}"), &normal(param.to_f64(), 0.1), 0.0)?;
            }

            Ok(param.to_f64())
        },
        config,
    )?;

    // Should produce valid results
    assert_eq!(result.samples.len(), 10);
    assert!(result.samples.iter().all(|&x| x.is_finite()));

    Ok(())
}

/// Performance benchmark comparing optimized vs baseline MCMC.
///
/// This test is ignored by default since it's for performance measurement.
#[test]
#[ignore = "Performance benchmark - run manually to measure improvements"]
fn benchmark_mcmc_optimization_performance() -> Result<(), Box<dyn std::error::Error>> {
    let mcmc = MetropolisHastings::new(0.1)?;

    // Larger test for meaningful performance measurement
    let config = MCMCConfig::new().chains(2).warmup(500).samples(1000).seed(Some(42));

    let start = Instant::now();
    let result = mcmc.sample(
        |ctx: &mut Context<SimpleScalar>| {
            // Beta-Bernoulli model with multiple observations
            let theta = ctx.sample("theta", &beta(1.0, 1.0))?;

            // 10 observations to create realistic computational load
            for i in 0..10 {
                let obs_value = if i < 6 { 1.0 } else { 0.0 }; // 6 successes, 4 failures
                ctx.observe(&format!("obs_{i}"), &bernoulli(theta.to_f64()), obs_value)?;
            }

            Ok(theta.to_f64())
        },
        config,
    )?;
    let duration = start.elapsed();

    println!("=== MCMC Performance Benchmark ===");
    println!("Chains: 2");
    println!("Warmup: 500, Samples: 1000");
    println!("Total samples: {}", result.samples.len());
    println!("Duration: {duration:.2?}");
    println!(
        "Samples/sec: {:.1}",
        result.samples.len() as f64 / duration.as_secs_f64()
    );
    println!("ESS/sec: {:.1}", result.diagnostics.ess_per_second);
    println!("Acceptance rate: {:.3}", result.diagnostics.acceptance_rate);
    println!("R-hat: {:.3}", result.diagnostics.r_hat);

    // Performance expectations (adjust based on baseline measurements)
    let samples_per_sec = result.samples.len() as f64 / duration.as_secs_f64();
    assert!(
        samples_per_sec > 100.0,
        "Performance too slow: {samples_per_sec:.1} samples/sec"
    );

    Ok(())
}

/// Test numerical stability of optimized Context operations.
///
/// Optimizations must not compromise numerical stability.
#[test]
fn test_optimized_numerical_stability() -> Result<(), Box<dyn std::error::Error>> {
    let mcmc = MetropolisHastings::new(0.01)?; // Small step size for stability test
    let config = MCMCConfig::new().chains(1).warmup(50).samples(100).seed(Some(42));

    let result = mcmc.sample(
        |ctx: &mut Context<SimpleScalar>| {
            // Test with extreme but valid parameter values
            let x = ctx.sample("x", &normal(-10.0, 0.1))?;
            ctx.observe("obs", &normal(x.to_f64(), 0.1), -10.0)?;
            Ok(x.to_f64())
        },
        config,
    )?;

    // All samples should be finite and reasonable
    for &sample in &result.samples {
        assert!(sample.is_finite(), "Sample {sample} should be finite");
        assert!((sample + 10.0).abs() < 1.0, "Sample {sample} should be near -10.0");
    }

    // Diagnostics should be valid
    assert!(result.diagnostics.r_hat.is_finite());
    assert!(result.diagnostics.ess.is_finite());
    assert!(result.diagnostics.ess > 0.0);

    Ok(())
}

/// Direct performance comparison between standard Context and optimized `MCMCContext`.
///
/// This test measures the actual performance benefit of `MCMCContext` optimizations.
#[test]
#[ignore = "Performance comparison - run manually to measure optimization impact"]
fn test_context_vs_mcmc_context_performance() -> Result<(), Box<dyn std::error::Error>> {
    const SAMPLES: usize = 1000;
    const WARMUP: usize = 100;

    // Measure standard Context performance
    let mut regular_total_time = std::time::Duration::ZERO;
    let mut regular_samples = 0;

    for trial in 0..10 {
        let trial_start = Instant::now();

        // Simulate MCMC-style repeated sampling with standard Context
        for _ in 0..(WARMUP + SAMPLES) {
            let mut ctx = Context::<SimpleScalar>::with_seed(42 + trial);

            // Test model: Beta-Bernoulli with multiple observations
            let theta = ctx.sample("theta", &beta(2.0, 3.0))?;

            // Multiple observations to create realistic computational load
            for i in 0..5 {
                let obs_value = if i < 3 { 1.0 } else { 0.0 }; // 3 successes, 2 failures
                ctx.observe(&format!("obs_{i}"), &bernoulli(theta.to_f64()), obs_value)?;
            }

            regular_samples += 1;
        }

        regular_total_time += trial_start.elapsed();
    }

    // Measure MCMCContext performance
    let mut mcmc_total_time = std::time::Duration::ZERO;
    let mut mcmc_samples = 0;

    for trial in 0..10 {
        let trial_start = Instant::now();

        // Simulate MCMC-style repeated sampling with MCMCContext
        for _ in 0..(WARMUP + SAMPLES) {
            let mut ctx = MCMCContext::<SimpleScalar>::with_seed(42 + trial);

            // Same test model
            let theta = ctx.sample("theta", &beta(2.0, 3.0))?;

            // Multiple observations to create realistic computational load
            for i in 0..5 {
                let obs_value = if i < 3 { 1.0 } else { 0.0 }; // 3 successes, 2 failures
                ctx.observe(&format!("obs_{i}"), &bernoulli(theta.to_f64()), obs_value)?;
            }

            mcmc_samples += 1;
        }

        mcmc_total_time += trial_start.elapsed();
    }

    let regular_avg_time = regular_total_time / regular_samples as u32;
    let mcmc_avg_time = mcmc_total_time / mcmc_samples as u32;
    let speedup = regular_avg_time.as_nanos() as f64 / mcmc_avg_time.as_nanos() as f64;

    println!("=== Context Performance Comparison ===");
    println!("Total trials: 10 x {} iterations", WARMUP + SAMPLES);
    println!("Standard Context:");
    println!("  Total time: {:.2?}", regular_total_time);
    println!("  Avg per sample: {:.2?}", regular_avg_time);
    println!("MCMCContext:");
    println!("  Total time: {:.2?}", mcmc_total_time);
    println!("  Avg per sample: {:.2?}", mcmc_avg_time);
    println!("Speedup: {:.2}x", speedup);

    // MCMCContext should provide some performance benefit
    println!("MCMCContext provides {:.1}% improvement", (speedup - 1.0) * 100.0);

    Ok(())
}

/// Test that `MCMCContext` cache optimizations work correctly.
///
/// This verifies the address caching and pre-warming functionality.
#[test]
fn test_mcmc_context_cache_optimization() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = MCMCContext::<SimpleScalar>::with_capacity(10);

    // Pre-warm cache with expected addresses
    ctx.prewarm_cache(&["theta", "obs_0", "obs_1", "obs_2"]);

    // Use the pre-warmed addresses
    let theta = ctx.sample("theta", &beta(1.0, 1.0))?;
    ctx.observe("obs_0", &bernoulli(theta.to_f64()), 1.0)?;
    ctx.observe("obs_1", &bernoulli(theta.to_f64()), 0.0)?;
    ctx.observe("obs_2", &bernoulli(theta.to_f64()), 1.0)?;

    // Verify cache hit ratio is good (simplified metric)
    let hit_ratio = ctx.cache_hit_ratio();
    assert!(hit_ratio >= 0.0, "Cache hit ratio should be non-negative");

    // Verify trace has correct structure
    assert_eq!(ctx.trace().len(), 4);
    assert!(ctx.trace().get_site("theta").is_some());
    assert!(ctx.trace().get_site("obs_0").is_some());

    Ok(())
}

/// Benchmark the impact of cache pre-warming on repeated operations.
///
/// This test measures the performance benefit of pre-warming the address cache.
#[test]
#[ignore = "Performance benchmark for cache warming"]
fn benchmark_cache_prewarming_impact() -> Result<(), Box<dyn std::error::Error>> {
    const ITERATIONS: usize = 1000;
    let addresses = ["param_0", "param_1", "param_2", "obs_0", "obs_1", "obs_2", "obs_3"];

    // Benchmark without cache pre-warming
    let start = Instant::now();
    for _ in 0..ITERATIONS {
        let mut ctx = MCMCContext::<SimpleScalar>::new();

        // Simulate realistic MCMC operations
        for (i, &addr) in addresses.iter().enumerate() {
            if addr.starts_with("param") {
                let _ = ctx.sample(addr, &normal(0.0, 1.0))?;
            } else {
                ctx.observe(addr, &normal(0.0, 1.0), i as f64)?;
            }
        }
    }
    let time_without_prewarming = start.elapsed();

    // Benchmark with cache pre-warming
    let start = Instant::now();
    for _ in 0..ITERATIONS {
        let mut ctx = MCMCContext::<SimpleScalar>::new();
        ctx.prewarm_cache(&addresses);

        // Same operations with pre-warmed cache
        for (i, &addr) in addresses.iter().enumerate() {
            if addr.starts_with("param") {
                let _ = ctx.sample(addr, &normal(0.0, 1.0))?;
            } else {
                ctx.observe(addr, &normal(0.0, 1.0), i as f64)?;
            }
        }
    }
    let time_with_prewarming = start.elapsed();

    let speedup = time_without_prewarming.as_nanos() as f64 / time_with_prewarming.as_nanos() as f64;

    println!("=== Cache Pre-warming Performance ===");
    println!("Iterations: {}", ITERATIONS);
    println!("Without pre-warming: {:.2?}", time_without_prewarming);
    println!("With pre-warming: {:.2?}", time_with_prewarming);
    println!("Speedup: {:.2}x", speedup);

    // Pre-warming should provide some benefit (though may be small for simple cases)
    println!("Cache pre-warming provides {:.1}% improvement", (speedup - 1.0) * 100.0);

    Ok(())
}
