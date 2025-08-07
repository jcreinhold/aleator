//! Profile the absolute hot path: MCMC proposal evaluation
//!
//! Why this profiling target:
//! The core MCMC loop's proposal evaluation is called millions of times and
//! determines overall inference speed. This focused profiler runs ONLY the
//! hot path to generate clean flamegraphs showing exactly where time is spent.
//!
//! Expected flamegraph will show:
//! - `Distribution::sample()` calls
//! - `Distribution::log_prob()` calculations
//! - Trace storage/lookup overhead
//! - Any unexpected allocations

#![allow(clippy::unwrap_used, clippy::expect_used)]

use aleator::metropolis_hastings::MCMCContext;
use aleator::{auto, auto_indexed};
use aleator_core::distributions::{bernoulli, beta};
use aleator_profiling::common;
use pprof::protos::Message;
use std::fs::File;
use std::io::Write;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("MCMC Hot Path Profiling");
    println!("======================");
    println!("Profiling proposal evaluation with pprof...\n");

    // Single model to reduce noise in flamegraph
    let bias_dist = beta(2.0f64, 2.0f64);

    // Warmup to ensure consistent CPU state
    println!("Warming up...");
    for _ in 0..10_000 {
        let mut ctx = MCMCContext::new();
        let bias = ctx.sample(auto(), &bias_dist).unwrap();
        for i in 0usize..5 {
            ctx.observe(auto_indexed(i), &bernoulli(bias), 1.0f64).unwrap();
        }
        let _ = ctx.log_prob();
    }

    println!("Starting profiling...");
    let iterations: u32 = 50_000_000; // Increased to capture more samples

    // Start profiling with optimal settings
    let guard = common::create_profiler()?;
    println!("Using sampling frequency: {}Hz", common::get_sampling_frequency());

    // The hot path: proposal evaluation in MCMC
    for _ in 0..iterations {
        // Create new context for each proposal (mimics MCMC behavior)
        let mut ctx = MCMCContext::new();

        // Sample from prior
        let bias = ctx.sample(auto(), &bias_dist).unwrap();

        // Evaluate likelihood
        for i in 0usize..5 {
            ctx.observe(auto_indexed(i), &bernoulli(bias), 1.0f64).unwrap();
        }

        // Compute joint log probability
        let log_prob = ctx.log_prob();

        // Prevent optimization
        std::hint::black_box(log_prob);
    }

    // Generate report
    println!("\nGenerating profiling report...");
    let report = guard.report().build()?;

    // Save flamegraph
    let mut file = File::create("profiling_results/hot_path_flamegraph.svg")?;
    report.flamegraph(&mut file)?;
    println!("✓ Flamegraph saved to: profiling_results/hot_path_flamegraph.svg");

    // Save protobuf for pprof analysis
    println!("\nSaving protobuf profile...");
    let profile = report.pprof()?;
    let mut pb_file = File::create("profiling_results/hot_path.pb")?;
    let mut content = Vec::new();
    profile.encode(&mut content)?;
    pb_file.write_all(&content)?;
    println!("✓ Profile data saved to: profiling_results/hot_path.pb");

    // Generate text-based reports
    common::generate_text_reports(&report, "hot_path")?;

    println!("\nFor interactive analysis:");
    println!("  go tool pprof -http=:8080 profiling_results/hot_path.pb");

    Ok(())
}
