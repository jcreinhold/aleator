//! Extended hot path profiling with longer iterations for better sampling
//!
//! This profiler runs the MCMC hot path for an extended period to ensure
//! the sampling profiler captures comprehensive performance data beyond
//! setup and teardown phases.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use aleator::metropolis_hastings::MCMCContext;
use aleator_core::distributions::{bernoulli, beta, categorical, normal};
use aleator_profiling::common;
use pprof::protos::Message;
use std::fs::File;
use std::io::Write;
use std::time::{Duration, Instant};

/// Run a specific model configuration for extended profiling
fn profile_model<F>(name: &str, iterations: u32, model_fn: F) -> Result<Duration, Box<dyn std::error::Error>>
where
    F: Fn(&mut MCMCContext) -> f64,
{
    println!("\n--- Profiling {name} ---");
    println!("Running {iterations} iterations...");

    let start = Instant::now();

    for i in 0..iterations {
        let mut ctx = MCMCContext::new();
        let result = model_fn(&mut ctx);

        // Prevent optimization
        std::hint::black_box(result);

        // Progress indicator every million iterations
        if i > 0 && i % 1_000_000 == 0 {
            println!("  Progress: {}M iterations completed", i / 1_000_000);
        }
    }

    let duration = start.elapsed();
    println!(
        "  Completed in {:.2}s ({:.0} iterations/sec)",
        duration.as_secs_f64(),
        f64::from(iterations) / duration.as_secs_f64()
    );

    Ok(duration)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Extended MCMC Hot Path Profiling");
    println!("================================");
    println!("Running extended profiling sessions for comprehensive sampling\n");

    // Warmup phase - extended to ensure stable CPU frequencies
    println!("Extended warmup phase...");
    let warmup_iterations = 100_000;
    for _ in 0..warmup_iterations {
        let mut ctx = MCMCContext::new();
        let bias = ctx.sample("bias", &beta(2.0, 2.0)).unwrap();
        for i in 0..5 {
            ctx.observe(("coin", i), &bernoulli(bias), 1.0).unwrap();
        }
        let _ = ctx.log_prob();
    }
    println!("Warmup complete\n");

    // Start profiling
    let guard = common::create_profiler()?;
    println!("Profiling started - sampling at {}Hz", common::get_sampling_frequency());

    // Model 1: Simple Beta-Bernoulli (baseline)
    let beta_bernoulli_iterations = 10_000_000;
    profile_model("Beta-Bernoulli Model", beta_bernoulli_iterations, |ctx| {
        let bias = ctx.sample("bias", &beta(2.0, 2.0)).unwrap();
        for i in 0..10 {
            let obs = if i < 7 { 1.0 } else { 0.0 };
            ctx.observe(("coin", i), &bernoulli(bias), obs).unwrap();
        }
        ctx.log_prob()
    })?;

    // Model 2: Hierarchical Normal (continuous only)
    let normal_iterations = 5_000_000;
    profile_model("Hierarchical Normal Model", normal_iterations, |ctx| {
        let mu_global = ctx.sample("mu_global", &normal(0.0, 1.0)).unwrap();
        let sigma_global = ctx.sample("sigma_global", &normal(1.0, 0.5)).unwrap().abs();

        for group in 0..3 {
            let mu_group = ctx
                .sample(("mu_group", group), &normal(mu_global, sigma_global))
                .unwrap();
            let sigma_group = ctx.sample(("sigma_group", group), &normal(0.5, 0.1)).unwrap().abs();

            for obs in 0..5 {
                ctx.observe(("obs", group * 5 + obs), &normal(mu_group, sigma_group), 0.0)
                    .unwrap();
            }
        }
        ctx.log_prob()
    })?;

    // Model 3: Mixed continuous-discrete
    let mixed_iterations = 5_000_000;
    profile_model("Mixed Continuous-Discrete Model", mixed_iterations, |ctx| {
        // Continuous parameters
        let mu = ctx.sample("mu", &normal(0.0, 1.0)).unwrap();
        let sigma = ctx.sample("sigma", &normal(1.0, 0.5)).unwrap().abs();

        // Discrete parameter
        let p = ctx.sample("p", &beta(2.0, 2.0)).unwrap();

        // Mixed observations
        for i in 0..10 {
            ctx.observe(("obs_cont", i), &normal(mu, sigma), 0.0).unwrap();
            let obs_disc = if i < 7 { 1.0 } else { 0.0 };
            ctx.observe(("obs_disc", i), &bernoulli(p), obs_disc).unwrap();
        }
        ctx.log_prob()
    })?;

    // Model 4: Categorical with small support
    let categorical_iterations = 5_000_000;
    profile_model("Categorical Model", categorical_iterations, |ctx| {
        let probs = vec![0.2, 0.3, 0.5];

        for i in 0..20 {
            let obs_value = match i % 10 {
                0..=1 => 0.0,
                2..=4 => 1.0,
                _ => 2.0,
            };
            ctx.observe(("cat", i), &categorical(&probs), obs_value).unwrap();
        }
        ctx.log_prob()
    })?;

    // Model 5: Deep nesting stress test
    let nested_iterations = 2_000_000;
    profile_model("Deeply Nested Model", nested_iterations, |ctx| {
        let global_mean = ctx.sample("global_mean", &normal(0.0, 1.0)).unwrap();

        for level1 in 0..2 {
            let mean1 = ctx.sample(("mean", level1), &normal(global_mean, 0.5)).unwrap();

            for level2 in 0..3 {
                let mean2 = ctx.sample(("mean", level1 * 3 + level2), &normal(mean1, 0.25)).unwrap();

                for obs in 0..4 {
                    ctx.observe(("obs", (level1 * 3 + level2) * 4 + obs), &normal(mean2, 0.1), 0.0)
                        .unwrap();
                }
            }
        }
        ctx.log_prob()
    })?;

    // Generate comprehensive report
    println!("\n\nGenerating comprehensive profiling report...");
    let report = guard.report().build()?;

    // Save flamegraph
    let mut file = File::create("profiling_results/hot_path_extended_flamegraph.svg")?;
    report.flamegraph(&mut file)?;
    println!("✓ Flamegraph saved to: profiling_results/hot_path_extended_flamegraph.svg");

    // Save protobuf for detailed analysis
    let profile = report.pprof()?;
    let mut pb_file = File::create("profiling_results/hot_path_extended.pb")?;
    let mut content = Vec::new();
    profile.encode(&mut content)?;
    pb_file.write_all(&content)?;
    println!("✓ Profile data saved to: profiling_results/hot_path_extended.pb");

    // Generate text reports
    common::generate_text_reports(&report, "hot_path_extended")?;

    // Analysis summary
    println!("\n=== Profiling Summary ===");
    println!("Total iterations profiled:");
    println!("  - Beta-Bernoulli: {}M", beta_bernoulli_iterations / 1_000_000);
    println!("  - Hierarchical Normal: {}M", normal_iterations / 1_000_000);
    println!("  - Mixed Model: {}M", mixed_iterations / 1_000_000);
    println!("  - Categorical: {}M", categorical_iterations / 1_000_000);
    println!("  - Deeply Nested: {}M", nested_iterations / 1_000_000);

    println!("\nFor detailed interactive analysis:");
    println!("  go tool pprof -http=:8080 profiling_results/hot_path_extended.pb");
    println!("\nKey areas to examine:");
    println!("  - Distribution::sample() vs Distribution::log_prob() balance");
    println!("  - Context address interning overhead");
    println!("  - Trace storage allocation patterns");
    println!("  - Collapsed sampling detection overhead");

    Ok(())
}
