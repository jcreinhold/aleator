//! Profiling binary for Metropolis-Hastings MCMC sampler.
//!
//! This binary runs various models through the MH sampler to identify performance hotspots.
//! Use with samply: `samply record cargo run --profile profiling --bin profile_metropolis_hastings`

use aleator::context::MCMCContext;
use aleator::inference::MCMCConfig;
use aleator::inference::mcmc::{MCMCSampler, MetropolisHastings};
use aleator_core::distributions::{bernoulli, beta, gamma, normal};
use std::iter::zip;
use std::time::Instant;

/// Simple coin flip model with Beta-Bernoulli conjugacy
fn coin_flip_model(ctx: &mut MCMCContext) -> Result<f64, aleator::context::ContextError> {
    // Prior on bias
    let bias = ctx.sample("bias", &beta(1.0f64, 1.0f64))?;

    // Observe 10 coin flips (all heads for strong likelihood)
    for i in 0u32..10 {
        let observation = 1.0f64;
        ctx.observe(("flip", i), &bernoulli(bias), observation)?;
    }

    Ok(bias)
}

/// Normal-Normal conjugate model
fn normal_model(ctx: &mut MCMCContext) -> Result<f64, aleator::context::ContextError> {
    // Prior on mean
    let mean = ctx.sample("mean", &normal(0.0f64, 10.0f64))?;

    // Observe data points
    let data = [1.2, 0.8, 1.5, 0.9, 1.1, 1.3, 0.7, 1.4, 1.0, 1.2];
    for (i, &obs) in zip(0u32..u32::try_from(data.len()).unwrap(), data.iter()) {
        let observation = obs;
        ctx.observe(("obs", i), &normal(mean, 1.0f64), observation)?;
    }

    Ok(mean)
}

/// Gamma-Poisson model (tests transform performance)
fn gamma_poisson_model(ctx: &mut MCMCContext) -> Result<f64, aleator::context::ContextError> {
    // Prior on rate parameter
    let rate = ctx.sample("rate", &gamma(2.0f64, 1.0f64))?;

    // For now, observe via Normal approximation since we don't have Poisson yet
    // This still tests the log transform on Gamma
    let data = [3.0, 5.0, 2.0, 4.0, 6.0, 3.0, 4.0, 5.0];
    for (i, &obs) in zip(0u32..u32::try_from(data.len()).unwrap(), data.iter()) {
        // Approximate Poisson likelihood with Normal
        let observation = obs;
        ctx.observe(("count", i), &normal(rate, rate.sqrt()), observation)?;
    }

    Ok(rate)
}

/// Hierarchical model (tests nested sampling and string allocation performance)
fn hierarchical_model(ctx: &mut MCMCContext) -> Result<f64, aleator::context::ContextError> {
    // Hyperprior
    let global_mean = ctx.sample("global_mean", &normal(0.0f64, 5.0f64))?;

    let global_std = ctx.sample("global_std", &gamma(2.0f64, 2.0f64))?;

    // Group-level parameters
    let n_groups = 5;

    for group in 0u32..n_groups {
        let group_mean = ctx.sample(("group_mean", group), &normal(global_mean, global_std))?;

        // Observations per group
        for obs_idx in 0u32..10 {
            #[allow(clippy::cast_lossless)]
            let value = 0.2f64.mul_add(obs_idx as f64, 0.1f64.mul_add(group as f64, 0.5));
            let observation = value;
            ctx.observe(("obs", group * 10 + obs_idx), &normal(group_mean, 1.0f64), observation)?;
        }
    }

    Ok(global_mean)
}

fn run_profiling_session(name: &str, model_fn: fn(&mut MCMCContext) -> Result<f64, aleator::context::ContextError>) {
    println!("\n{}", "=".repeat(60));
    println!("Profiling: {name}");
    println!("{}", "=".repeat(60));

    let sampler = MetropolisHastings::new(0.1).expect("Valid step size");

    // Configurations to test different aspects
    let configs = [
        ("Warmup Heavy", MCMCConfig::new().chains(1).warmup(5000).samples(1000)),
        ("Sample Heavy", MCMCConfig::new().chains(1).warmup(1000).samples(5000)),
        ("Multi-chain", MCMCConfig::new().chains(4).warmup(1000).samples(2000)),
        ("Long Run", MCMCConfig::new().chains(2).warmup(5000).samples(10000)),
    ];

    for (config_name, config) in configs {
        println!("\nConfiguration: {config_name}");
        println!(
            "Chains: {}, Warmup: {}, Samples: {}",
            config.chains, config.warmup, config.samples
        );

        let chains = config.chains;
        let warmup = config.warmup;
        let samples = config.samples;

        let start = Instant::now();

        match sampler.sample(model_fn, config) {
            Ok(result) => {
                let elapsed = start.elapsed();
                let total_samples = chains * (warmup + samples);
                let samples_per_sec = total_samples as f64 / elapsed.as_secs_f64();

                let elapsed_secs = elapsed.as_secs_f64();
                println!("✓ Completed in {elapsed_secs:.2}s");
                println!("  Samples/sec: {samples_per_sec:.0}");

                // Compute mean
                let mean = result.samples.iter().sum::<f64>() / result.samples.len() as f64;
                println!("  Mean: {mean:.4}");
                let acceptance_pct = result.diagnostics.acceptance_rate * 100.0;
                println!("  Acceptance: {acceptance_pct:.1}%");

                if chains > 1 {
                    let r_hat = result.diagnostics.r_hat;
                    println!("  R̂: {r_hat:.4}");
                }
            }
            Err(e) => {
                println!("✗ Error: {e}");
            }
        }
    }
}

fn main() {
    println!("Aleator Metropolis-Hastings Profiling");
    println!("======================================");
    println!("Run with: samply record cargo run --profile profiling --bin profile_metropolis_hastings");

    // Profile different model complexities
    run_profiling_session("Coin Flip (Beta-Bernoulli)", coin_flip_model);
    run_profiling_session("Normal-Normal Conjugate", normal_model);
    run_profiling_session("Gamma-Poisson (Transform)", gamma_poisson_model);
    run_profiling_session("Hierarchical Model", hierarchical_model);

    println!("\n✅ Profiling session complete!");
}
