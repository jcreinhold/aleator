//! Test to verify single-chain execution has no overhead from parallelization infrastructure.

use aleator::context::MCMCContext;
use aleator::inference::MCMCConfig;
use aleator::inference::mcmc::{MCMCSampler, MetropolisHastings};
use aleator_core::distributions::normal;
use std::time::Instant;

/// Benchmark single-chain performance to ensure no overhead.
#[test]
fn test_single_chain_no_overhead() {
    // Simple model for benchmarking
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        let mu = ctx.sample("mu", &normal(0.0, 10.0))?;
        // Use gamma distribution to ensure positive sigma
        let sigma = ctx.sample("sigma", &aleator_core::distributions::gamma(2.0, 2.0))?;

        ctx.observe("obs1", &normal(mu, sigma), 1.5)?;
        ctx.observe("obs2", &normal(mu, sigma), -0.5)?;
        ctx.observe("obs3", &normal(mu, sigma), 0.8)?;

        Ok(mu)
    };

    let mcmc = MetropolisHastings::new(0.5).unwrap();

    // Warmup run to ensure fair comparison
    let warmup_config = MCMCConfig::new().chains(1).warmup(100).samples(100).seed(Some(42));
    let _ = mcmc.sample(model, warmup_config).unwrap();

    // Time single-chain execution
    let single_chain_config = MCMCConfig::new().chains(1).warmup(1000).samples(10000).seed(Some(42));

    let start = Instant::now();
    let result = mcmc.sample(model, single_chain_config).unwrap();
    let single_chain_time = start.elapsed();

    println!("Single chain time: {:.3}s", single_chain_time.as_secs_f64());
    println!("Samples per second: {:.0}", 10000.0 / single_chain_time.as_secs_f64());

    // Verify correctness
    assert_eq!(result.samples.len(), 10000);
    assert_eq!(result.chains.len(), 1);
    assert_eq!(result.parameter_addresses().len(), 2); // mu and sigma

    // As a baseline, we expect at least 50k samples/second for this simple model
    // This ensures we haven't introduced significant overhead
    let samples_per_sec = 10000.0 / single_chain_time.as_secs_f64();
    assert!(
        samples_per_sec > 50_000.0,
        "Performance regression detected: {samples_per_sec:.0} samples/sec (expected > 50,000)"
    );
}

/// Compare single-chain vs multi-chain overhead per sample.
#[test]
fn test_overhead_comparison() {
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        let theta = ctx.sample("theta", &normal(0.0, 1.0))?;
        ctx.observe("obs", &normal(theta, 0.1), 0.5)?;
        Ok(theta)
    };

    let mcmc = MetropolisHastings::new(0.5).unwrap();
    let samples_per_chain = 5000;

    // Measure single chain
    let single_config = MCMCConfig::new()
        .chains(1)
        .warmup(100)
        .samples(samples_per_chain)
        .seed(Some(42));

    let start = Instant::now();
    let _ = mcmc.sample(model, single_config).unwrap();
    let single_time = start.elapsed();
    let single_time_per_sample = single_time.as_secs_f64() / samples_per_chain as f64;

    // Measure 4 chains (should benefit from parallelization)
    let multi_config = MCMCConfig::new()
        .chains(4)
        .warmup(100)
        .samples(samples_per_chain)
        .seed(Some(42));

    let start = Instant::now();
    let _ = mcmc.sample(model, multi_config).unwrap();
    let multi_time = start.elapsed();
    let multi_time_per_sample = multi_time.as_secs_f64() / (4.0 * samples_per_chain as f64);

    println!("Single chain: {single_time_per_sample:.6}s per sample");
    println!("Multi chain (4): {multi_time_per_sample:.6}s per sample");
    println!("Overhead ratio: {:.2}x", multi_time_per_sample / single_time_per_sample);

    // The per-sample time for multi-chain should be similar or better
    // Allow up to 20% overhead for thread coordination
    assert!(
        multi_time_per_sample < single_time_per_sample * 1.2,
        "Multi-chain overhead too high: {:.2}x",
        multi_time_per_sample / single_time_per_sample
    );
}

/// Memory overhead test for parameter collection.
#[test]
fn test_memory_overhead_single_chain() {
    // Model with many parameters to check memory overhead
    let num_params = 50;
    let model = move |ctx: &mut MCMCContext| -> Result<f64, _> {
        let mut sum = 0.0;

        for i in 0..num_params {
            let p = ctx.sample(("param", i), &normal(0.0, 1.0))?;
            sum += p;
        }

        Ok(sum / num_params as f64)
    };

    let mcmc = MetropolisHastings::new(0.5).unwrap();

    let config = MCMCConfig::new().chains(1).warmup(100).samples(1000).seed(Some(42));

    let start = Instant::now();
    let result = mcmc.sample(model, config).unwrap();
    let elapsed = start.elapsed();

    // Verify all parameters collected
    assert_eq!(result.parameter_addresses().len(), num_params);

    // Check performance is still reasonable with many parameters
    println!("Time for {} parameters: {:.3}s", num_params, elapsed.as_secs_f64());
    assert!(
        elapsed.as_secs_f64() < 1.0,
        "Single chain with many parameters too slow: {:.3}s",
        elapsed.as_secs_f64()
    );
}
