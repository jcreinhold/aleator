//! Quick test binary for verifying samply setup
//!
//! Run with: samply record `./target/profiling/profile_quick_test`

use aleator::context::MCMCContext;
use aleator::inference::MCMCConfig;
use aleator::inference::mcmc::{MCMCSampler, MetropolisHastings};
use aleator_core::distributions::{bernoulli, beta};
use std::time::Instant;

fn main() {
    println!("Quick Samply Test");
    println!("=================");

    let sampler = MetropolisHastings::new(0.1).expect("Valid step size");
    let config = MCMCConfig::new().chains(1).warmup(1000).samples(2000);

    let start = Instant::now();

    let result = sampler
        .sample(
            |ctx: &mut MCMCContext| {
                let bias = ctx.sample("bias", &beta(1.0f64, 1.0f64))?;

                for i in 0u32..5 {
                    let observation = 1.0f64;
                    ctx.observe(("flip", i), &bernoulli(bias), observation)?;
                }

                Ok(bias)
            },
            config,
        )
        .expect("Sampling should succeed");

    let elapsed = start.elapsed();
    println!("✓ Completed in {:.2}s", elapsed.as_secs_f64());
    println!(
        "  Mean: {:.4}",
        result.samples.iter().sum::<f64>() / result.samples.len() as f64
    );
    println!("  Acceptance: {:.1}%", result.diagnostics.acceptance_rate * 100.0);
}
