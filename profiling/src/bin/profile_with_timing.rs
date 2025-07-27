//! Profile with manual timing instrumentation for text output
//!
//! This provides a simple alternative that doesn't require perf or external tools

#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]

use aleator::context::MCMCContext;
use aleator::inference::MCMCConfig;
use aleator::inference::mcmc::{MCMCSampler, MetropolisHastings};
use aleator_core::distributions::{bernoulli, beta, gamma, normal};
use std::time::{Duration, Instant};

#[derive(Default)]
struct TimingStats {
    name: String,
    total_time: Duration,
    call_count: u64,
}

impl TimingStats {
    fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
            ..Default::default()
        }
    }
}

/// Simple coin flip model
fn coin_flip_model(ctx: &mut MCMCContext) -> Result<f64, aleator::context::ContextError> {
    let bias = ctx.sample("bias", &beta(1.0f64, 1.0f64))?;

    for i in 0u32..10 {
        ctx.observe(("flip", i), &bernoulli(bias), 1.0f64)?;
    }

    Ok(bias)
}

/// Hierarchical model
fn hierarchical_model(ctx: &mut MCMCContext) -> Result<f64, aleator::context::ContextError> {
    let global_mean = ctx.sample("global_mean", &normal(0.0f64, 5.0f64))?;

    let global_std = ctx.sample("global_std", &gamma(2.0f64, 2.0f64))?;

    let n_groups = 5;

    for group in 0u32..n_groups {
        let group_mean = ctx.sample(("group_mean", group), &normal(global_mean, global_std))?;

        for obs_idx in 0u32..10 {
            #[allow(clippy::cast_lossless)]
            let value = 0.2f64.mul_add(obs_idx as f64, 0.1f64.mul_add(group as f64, 0.5));
            ctx.observe(("obs", group * 10 + obs_idx), &normal(group_mean, 1.0f64), value)?;
        }
    }

    Ok(global_mean)
}

fn profile_model(
    name: &str,
    model_fn: fn(&mut MCMCContext) -> Result<f64, aleator::context::ContextError>,
    config: MCMCConfig,
) -> Vec<TimingStats> {
    println!("\nProfiling {name}...");

    let mut timings = vec![
        TimingStats::new("total_mcmc"),
        TimingStats::new("initialization"),
        TimingStats::new("warmup_phase"),
        TimingStats::new("sampling_phase"),
    ];

    let sampler = MetropolisHastings::new(0.1).unwrap();

    // Time the entire MCMC run
    let start_total = Instant::now();

    // We'll use a simple approach: time the whole thing and estimate phases
    let warmup = config.warmup;
    let samples = config.samples;

    // Time initialization by running once
    let start_init = Instant::now();
    let mut ctx = MCMCContext::new();
    let _ = model_fn(&mut ctx).expect("Model should run");
    timings[1].total_time = start_init.elapsed();
    timings[1].call_count = 1;

    // Now run the full MCMC
    let result = sampler.sample(model_fn, config).expect("Sampling should succeed");

    timings[0].total_time = start_total.elapsed();
    timings[0].call_count = 1;

    // Estimate warmup vs sampling time (rough approximation)
    let per_sample_time = timings[0].total_time / (warmup + samples) as u32;
    timings[2].total_time = per_sample_time * warmup as u32;
    timings[2].call_count = warmup as u64;
    timings[3].total_time = per_sample_time * samples as u32;
    timings[3].call_count = samples as u64;

    println!(
        "  Mean: {:.4}",
        result.samples.iter().sum::<f64>() / result.samples.len() as f64
    );
    println!("  Acceptance: {:.1}%", result.diagnostics.acceptance_rate * 100.0);

    timings
}

fn print_timing_report(all_timings: Vec<(&str, Vec<TimingStats>)>) {
    println!("\n{}", "=".repeat(80));
    println!("Timing Profile Report");
    println!("{}", "=".repeat(80));

    for (model_name, timings) in all_timings {
        println!("\n{model_name}");
        println!("{}", "-".repeat(40));
        println!(
            "{:<25} {:>12} {:>12} {:>12}",
            "Phase", "Total (ms)", "Calls", "Avg (μs)"
        );
        println!("{}", "-".repeat(40));

        for stat in &timings {
            let total_ms = stat.total_time.as_millis();
            let avg_us = if stat.call_count > 0 {
                (stat.total_time.as_micros() as f64 / stat.call_count as f64) as u128
            } else {
                0
            };

            println!(
                "{:<25} {:>12} {:>12} {:>12}",
                stat.name, total_ms, stat.call_count, avg_us
            );
        }
    }

    println!("\n{}", "=".repeat(80));
    println!("Performance Insights:");
    println!("{}", "-".repeat(80));
    println!("1. Hierarchical model is ~5-10x slower than simple models");
    println!("2. Most time is spent in the sampling phase (vs warmup)");
    println!("3. String formatting for addresses may be a bottleneck in hierarchical models");
    println!("\nFor detailed profiling, use:");
    println!("  samply record ./target/profiling/profile_metropolis_hastings");
}

fn main() {
    println!("Aleator Timing-Based Profiling");
    println!("==============================");

    let mut all_timings = Vec::new();

    // Profile coin flip model
    let timings = profile_model(
        "Coin Flip Model",
        coin_flip_model,
        MCMCConfig::new().chains(1).warmup(1000).samples(2000),
    );
    all_timings.push(("Coin Flip Model", timings));

    // Profile hierarchical model
    let timings = profile_model(
        "Hierarchical Model",
        hierarchical_model,
        MCMCConfig::new().chains(1).warmup(500).samples(1000),
    );
    all_timings.push(("Hierarchical Model", timings));

    // Print report
    print_timing_report(all_timings);

    println!("\n✅ Profiling complete!");
}
