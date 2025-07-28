//! Benchmark to measure parallel chain speedup systematically.

use aleator::context::MCMCContext;
use aleator::inference::MCMCConfig;
use aleator::inference::mcmc::{MCMCSampler, MetropolisHastings};
use aleator_core::distributions::{gamma, normal};
use std::time::Instant;

/// Run benchmark with a specific number of chains
fn benchmark_chains(num_chains: usize, samples_per_chain: usize) -> (f64, f64) {
    // Model with higher computational cost to overcome thread overhead
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        // Hierarchical model with many parameters and observations
        let mu = ctx.sample("mu", &normal(0.0, 10.0))?;
        let tau = ctx.sample("tau", &gamma(2.0, 2.0))?;
        let sigma = ctx.sample("sigma", &gamma(2.0, 2.0))?;

        // More groups to increase computation
        for j in 0..20 {
            let theta_j = ctx.sample(("theta", j), &normal(mu, tau))?;

            // Multiple observations per group
            for k in 0..5 {
                ctx.observe(
                    ("obs", j * 5 + k),
                    &normal(theta_j, sigma),
                    f64::from(j).mul_add(0.1, f64::from(k) * 0.01),
                )?;
            }
        }

        Ok(mu)
    };

    let mcmc = MetropolisHastings::new(0.3).unwrap();

    // Configure MCMC
    let config = MCMCConfig::new()
        .chains(num_chains)
        .warmup(100) // Short warmup for benchmarking
        .samples(samples_per_chain)
        .seed(Some(12345));

    // Time the execution
    let start = Instant::now();
    let _result = mcmc.sample(model, config).unwrap();
    let elapsed = start.elapsed().as_secs_f64();

    let total_samples = num_chains * samples_per_chain;
    let samples_per_sec = total_samples as f64 / elapsed;

    (elapsed, samples_per_sec)
}

#[test]
fn benchmark_parallel_speedup() {
    println!("\n=== Parallel Chain Speedup Benchmark ===\n");

    // Test different numbers of chains
    let chain_counts = vec![1, 2, 4]; // Skip 8 for faster test
    let samples_per_chain = 1000; // More samples to amortize thread overhead

    println!("Samples per chain: {samples_per_chain}");
    println!(
        "\n{:<10} {:>12} {:>15} {:>12} {:>15}",
        "Chains", "Time (s)", "Samples/sec", "Speedup", "Efficiency"
    );
    println!("{}", "-".repeat(70));

    let mut results = Vec::new();

    for &num_chains in &chain_counts {
        let (time, rate) = benchmark_chains(num_chains, samples_per_chain);
        results.push((num_chains, time, rate));
    }

    // Calculate speedup relative to single chain
    let baseline_time = results[0].1;

    for (chains, time, rate) in &results {
        let speedup = baseline_time / time;
        let efficiency = speedup / (*chains as f64) * 100.0;

        println!("{chains:<10} {time:>12.3} {rate:>15.0} {speedup:>12.2}x {efficiency:>14.0}%");
    }

    // Analysis
    println!("\n=== Analysis ===\n");

    // Analyze speedup
    let speedup_2_chains = baseline_time / results[1].1;
    let speedup_4_chains = baseline_time / results[2].1;

    println!("2-chain speedup: {speedup_2_chains:.2}x");
    println!("4-chain speedup: {speedup_4_chains:.2}x");

    // Calculate parallel efficiency
    let efficiency_2_chains = speedup_2_chains / 2.0 * 100.0;
    let efficiency_4_chains = speedup_4_chains / 4.0 * 100.0;
    println!("2-chain parallel efficiency: {efficiency_2_chains:.0}%");
    println!("4-chain parallel efficiency: {efficiency_4_chains:.0}%");

    // Analysis
    println!("\nParallel Overhead Analysis:");
    if speedup_4_chains < 1.0 {
        println!("⚠️  Parallel execution is slower than sequential!");
        println!("   This indicates thread overhead exceeds computation time.");
        println!("   For this model, sequential execution is more efficient.");
    } else if speedup_4_chains < 2.0 {
        println!("✓  Modest speedup achieved: {speedup_4_chains:.2}x");
        println!("   Thread overhead is significant but parallelization helps.");
    } else {
        println!("✓  Good speedup achieved: {speedup_4_chains:.2}x");
        println!("   Model computation dominates thread overhead.");
    }
}

#[test]
fn benchmark_large_scale_parallel() {
    println!("\n=== Large Scale Parallel Benchmark ===\n");

    // Simple model for high-throughput testing
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        let theta = ctx.sample("theta", &normal(0.0, 1.0))?;
        ctx.observe("obs", &normal(theta, 0.1), 1.0)?;
        Ok(theta)
    };

    let mcmc = MetropolisHastings::new(0.5).unwrap();

    // Test with many samples
    let configs = [
        (1, 10000), // Sequential baseline
        (4, 2500),  // Same total work, parallel
        (8, 1250),  // Same total work, more parallel
    ];

    println!(
        "{:<15} {:>15} {:>15} {:>20}",
        "Configuration", "Time (s)", "Speedup", "Throughput (iter/s)"
    );
    println!("{}", "-".repeat(70));

    let mut baseline_time = 0.0;

    for (i, (chains, samples_per_chain)) in configs.iter().enumerate() {
        let config = MCMCConfig::new()
            .chains(*chains)
            .warmup(100)
            .samples(*samples_per_chain)
            .seed(Some(99999));

        let start = Instant::now();
        let _result = mcmc.sample(model, config).unwrap();
        let elapsed = start.elapsed().as_secs_f64();

        if i == 0 {
            baseline_time = elapsed;
        }

        let speedup = if i == 0 { 1.0 } else { baseline_time / elapsed };
        let throughput = (chains * samples_per_chain) as f64 / elapsed;

        println!("{chains} chains × {samples_per_chain:<5} {elapsed:>15.3} {speedup:>15.2}x {throughput:>20.0}");
    }
}
