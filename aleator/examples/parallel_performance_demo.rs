//! Demonstration of parallel chain performance characteristics.

use aleator::context::MCMCContext;
use aleator::inference::MCMCConfig;
use aleator::inference::mcmc::{MCMCSampler, MetropolisHastings};
use aleator_core::distributions::{gamma, normal};
use std::time::Instant;

fn main() {
    println!("Aleator Parallel Chain Performance Analysis\n");

    // Model: Hierarchical normal with unknown mean and variance
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        let mu = ctx.sample("mu", &normal(0.0, 10.0))?;
        let tau = ctx.sample("tau", &gamma(2.0, 2.0))?;

        // Multiple observations
        for i in 0..5 {
            ctx.observe(("obs", i), &normal(mu, tau), [1.2, -0.5, 0.8, 2.1, -1.3][i])?;
        }

        Ok(mu)
    };

    let mcmc = MetropolisHastings::new(0.5).unwrap();
    let samples_per_chain = 10_000;
    let warmup = 1_000;

    println!("Configuration:");
    println!("  Model: Hierarchical normal (2 parameters, 5 observations)");
    println!("  Samples per chain: {samples_per_chain}");
    println!("  Warmup: {warmup}\n");

    // Test different chain counts
    for &n_chains in &[1, 2, 4, 8] {
        let config = MCMCConfig::new()
            .chains(n_chains)
            .warmup(warmup)
            .samples(samples_per_chain)
            .seed(Some(42));

        let start = Instant::now();
        let result = mcmc.sample(model, config).unwrap();
        let elapsed = start.elapsed();

        let total_samples = n_chains * samples_per_chain;
        let samples_per_sec = total_samples as f64 / elapsed.as_secs_f64();
        let time_per_sample_us = elapsed.as_micros() as f64 / total_samples as f64;

        println!("Chains: {n_chains}");
        println!("  Total time: {:.3}s", elapsed.as_secs_f64());
        println!("  Total samples: {total_samples}");
        println!("  Throughput: {samples_per_sec:.0} samples/sec");
        println!("  Time per sample: {time_per_sample_us:.2}μs");
        println!("  Parameters collected: {}", result.parameter_addresses().len());

        if n_chains > 1 {
            let single_chain_time = elapsed.as_secs_f64() / n_chains as f64;
            println!("  Effective time per chain: {single_chain_time:.3}s");
            println!(
                "  Parallel efficiency: {:.1}%",
                100.0 / n_chains as f64 * (single_chain_time / elapsed.as_secs_f64()) * n_chains as f64
            );
        }
        println!();
    }

    // Memory usage analysis
    println!("\nMemory Usage Analysis:");
    let n_params = 2;
    let n_chains = 4;
    let samples = 10_000;

    let param_memory = n_params * n_chains * samples * 8; // 8 bytes per f64
    let primary_memory = n_chains * samples * 8;
    let metadata_memory = n_params * 100; // Rough estimate for metadata
    let total_memory = param_memory + primary_memory + metadata_memory;

    println!("  Parameter samples: {} KB", param_memory / 1024);
    println!("  Primary samples: {} KB", primary_memory / 1024);
    println!("  Metadata: ~{metadata_memory} bytes");
    println!("  Total: {} KB", total_memory / 1024);
}
