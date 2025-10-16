//! Example demonstrating the zero-cost auto-addressing feature.
//!
//! This example shows how to use the `auto()` function to create
//! compile-time unique addresses without any string allocation or hashing.

use aleator::metropolis_hastings::{MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings};
use aleator::{IntoAddress, auto};
use aleator_core::distributions::{bernoulli, beta, normal};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Auto-Addressing Example");
    println!("======================\n");

    // Example 1: Basic usage with auto addresses
    println!("1. Basic Auto-Addressing:");
    {
        let mut ctx = MCMCContext::new();

        // Each auto() call generates a unique address at compile time
        let p = ctx.sample(auto(), &beta(2.0, 2.0))?;
        let mu = ctx.sample(auto(), &normal(0.0, 1.0))?;

        println!("   Sampled p = {p:.3} (from Beta(2,2))");
        println!("   Sampled mu = {mu:.3} (from Normal(0,1))");

        // Observations also use auto addresses
        ctx.observe(auto(), &bernoulli(p), 1.0)?;
        ctx.observe(auto(), &normal(mu, 1.0), 0.5)?;

        println!("   Log probability: {:.3}\n", ctx.log_prob());
    }

    // Example 2: Auto addresses in loops
    println!("2. Auto-Addressing in Loops:");
    {
        let mut ctx = MCMCContext::new();

        // This auto() is at one source location, so all iterations share the same address
        let bias = ctx.sample(auto(), &beta(2.0, 2.0))?;
        println!("   Sampled bias = {bias:.3}");

        // For observations, use indexed addresses to distinguish them
        for i in 0..5 {
            let obs = if i < 3 { 1.0 } else { 0.0 };
            ctx.observe(("coin", i), &bernoulli(bias), obs)?;
        }

        println!("   Total log probability: {:.3}\n", ctx.log_prob());
    }

    // Example 3: Performance comparison
    println!("3. Performance Comparison:");
    {
        let iterations = 100_000;

        // Measure auto addressing
        let start = Instant::now();
        for _ in 0..iterations {
            let addr = auto();
            std::hint::black_box(addr);
        }
        let auto_duration = start.elapsed();

        // Measure string addressing
        let start = Instant::now();
        for i in 0..iterations {
            let addr = format!("param_{i}").into_address();
            std::hint::black_box(addr);
        }
        let string_duration = start.elapsed();

        println!(
            "   Auto addressing: {:.1}ns per operation",
            auto_duration.as_nanos() as f64 / f64::from(iterations)
        );
        println!(
            "   String addressing: {:.1}ns per operation",
            string_duration.as_nanos() as f64 / f64::from(iterations)
        );
        println!(
            "   Speedup: {:.1}x faster\n",
            string_duration.as_nanos() as f64 / auto_duration.as_nanos() as f64
        );
    }

    // Example 4: MCMC with auto addresses
    println!("4. MCMC Inference with Auto-Addressing:");
    {
        // Define a Beta-Bernoulli model using auto addresses
        let model = |ctx: &mut MCMCContext| -> Result<f64, aleator::ContextError> {
            // Prior: Beta(2, 2)
            let p = ctx.sample(auto(), &beta(2.0, 2.0))?;

            // Likelihood: 7 successes, 3 failures
            for i in 0..10 {
                let obs = if i < 7 { 1.0 } else { 0.0 };
                ctx.observe(("obs", i), &bernoulli(p), obs)?;
            }

            Ok(p)
        };

        // Run MCMC inference
        let mcmc = MetropolisHastings::new(0.1)?;
        let config = MCMCConfig::new()
            .with_chains(2)
            .with_warmup(1000)
            .with_samples(5000)
            .with_seed(Some(42));

        let start = Instant::now();
        let result = mcmc.sample(model, config)?;
        let elapsed = start.elapsed();

        // Compute posterior mean
        let posterior_mean = result.samples().iter().sum::<f64>() / result.samples().len() as f64;

        println!("   Posterior mean: {posterior_mean:.3}");
        println!("   R-hat: {:.3}", result.r_hat());
        println!("   ESS: {:.0}", result.ess());
        println!("   Inference time: {:.2}ms", elapsed.as_millis());
        println!("   Samples/sec: {:.0}", 10000.0 / elapsed.as_secs_f64());
    }

    println!("\nKey Benefits of Auto-Addressing:");
    println!("- Zero runtime cost (compile-time address generation)");
    println!("- No string allocation or hashing");
    println!("- Automatic uniqueness per call site");
    println!("- Clean, minimal API");

    Ok(())
}
