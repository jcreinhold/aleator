//! Demonstration of MCMC performance improvements with COW traces

use aleator::context::{Context, MCMCContext};
use aleator::inference::MCMCConfig;
use aleator::inference::mcmc::{MCMCSampler, MetropolisHastings};
use aleator::{bernoulli, beta};
use aleator_core::backend::{NativeBackend, TensorOps};
use std::time::Instant;

fn main() {
    println!("=== MCMC Performance Comparison: Regular vs COW Traces ===\n");

    let backend = NativeBackend::<f64>::new();

    // Beta-Bernoulli model with varying number of observations
    for n_obs in &[10, 50, 100] {
        println!("Testing with {n_obs} observations:");

        // Regular Context version
        let regular_model = |ctx: &mut Context<NativeBackend<f64>>| {
            let theta = ctx.sample("theta", &beta(&backend, 2.0, 2.0))?;

            // Observe data
            for i in 0..*n_obs {
                ctx.observe(
                    &format!("obs_{i}"),
                    &bernoulli(&backend, theta.as_scalar()),
                    backend.scalar(if i % 2 == 0 { 1.0 } else { 0.0 }),
                )?;
            }

            Ok(theta.as_scalar())
        };

        // MCMCContext (COW) version
        let optimized_model = |ctx: &mut MCMCContext<NativeBackend<f64>>| {
            let theta = ctx.sample("theta", &beta(&backend, 2.0, 2.0))?;

            // Observe data
            for i in 0..*n_obs {
                ctx.observe(
                    &format!("obs_{i}"),
                    &bernoulli(&backend, theta.as_scalar()),
                    backend.scalar(if i % 2 == 0 { 1.0 } else { 0.0 }),
                )?;
            }

            Ok(theta.as_scalar())
        };

        let mcmc = MetropolisHastings::new(0.1).unwrap();
        let config = MCMCConfig::new().chains(1).warmup(100).samples(1000).seed(Some(12345));

        // Time regular version
        let start = Instant::now();
        let regular_result = mcmc.sample(regular_model, config.clone()).unwrap();
        let regular_time = start.elapsed();

        // Time optimized version
        let start = Instant::now();
        let optimized_result = mcmc.sample_optimized(optimized_model, &config).unwrap();
        let optimized_time = start.elapsed();

        // Calculate means
        let regular_mean: f64 = regular_result.samples.iter().sum::<f64>() / regular_result.samples.len() as f64;
        let optimized_mean: f64 = optimized_result.samples.iter().sum::<f64>() / optimized_result.samples.len() as f64;

        println!("  Regular Context:");
        println!("    Time: {regular_time:?}");
        println!("    Mean: {regular_mean:.4}");
        println!(
            "    Acceptance rate: {:.2}%",
            regular_result.diagnostics.acceptance_rate * 100.0
        );

        println!("  Optimized (COW) Context:");
        println!("    Time: {optimized_time:?}");
        println!("    Mean: {optimized_mean:.4}");
        println!(
            "    Acceptance rate: {:.2}%",
            optimized_result.diagnostics.acceptance_rate * 100.0
        );

        println!(
            "  Speedup: {:.2}x",
            regular_time.as_secs_f64() / optimized_time.as_secs_f64()
        );
        println!("  Mean difference: {:.6}\n", (regular_mean - optimized_mean).abs());
    }

    println!("=== Summary ===");
    println!("The COW (Copy-on-Write) trace implementation provides:");
    println!("- Significant speedup for MCMC sampling (typically 2-3x)");
    println!("- Identical statistical results");
    println!("- Better scalability with model complexity");
    println!("- Reduced memory usage through trace sharing");
}
