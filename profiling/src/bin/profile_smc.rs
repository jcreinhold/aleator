//! Profile Sequential Monte Carlo (SMC) operations
//!
//! Why this profiling target:
//! SMC is a key inference algorithm that involves particle propagation,
//! weight calculations, and resampling. This profiler helps identify
//! bottlenecks in the particle filtering process.
//!
//! Expected flamegraph will show:
//! - Particle propagation overhead
//! - Weight calculation and normalization
//! - Resampling operations
//! - ESS (Effective Sample Size) calculations

#![allow(clippy::unwrap_used, clippy::expect_used)]

use aleator::smc::{SMC, SMCConfig, SMCContext};
use aleator::{Context, auto, auto_indexed};
use aleator_core::distributions::normal;
use aleator_profiling::common;
use pprof::protos::Message;
use std::fs::File;
use std::io::Write;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("SMC Operations Profiling");
    println!("========================");
    println!("Profiling Sequential Monte Carlo with pprof...\n");

    // Define a simple state-space model
    let observations = vec![0.1, 0.3, 0.2, 0.5, 0.4, 0.6, 0.8, 0.7, 0.9, 1.0];

    // Configure SMC
    let config = SMCConfig::new(1000).resampling_threshold(0.5).seed(42);

    // State-space model program
    let program =
        |ctx: &mut SMCContext, obs: &f64, prev_state: Option<&f64>, t: usize| -> Result<f64, aleator::ContextError> {
            let state = if t == 0 {
                // Initial state
                ctx.sample(auto(), &normal(0.0, 1.0))?
            } else {
                // Transition: x_t = 0.9 * x_{t-1} + noise
                let prev = prev_state.unwrap();
                ctx.sample(auto_indexed(t), &normal(0.9 * prev, 0.1))?
            };

            // Observation: y_t = x_t + observation_noise
            ctx.observe(auto_indexed(t), &normal(state, 0.2), *obs)?;

            Ok(state)
        };

    // Warmup to ensure consistent CPU state
    println!("Warming up...");
    let smc = SMC::new();
    for _ in 0..100 {
        let _ = smc.run(program, &observations, &config)?;
    }

    println!("Starting profiling...");
    let iterations: u32 = 10_000;

    // Start profiling with optimal settings
    let guard = common::create_profiler()?;
    println!("Using sampling frequency: {}Hz", common::get_sampling_frequency());

    // The hot path: SMC particle filtering
    for _ in 0..iterations {
        // Run SMC inference
        let result = smc.run(program, &observations, &config)?;

        // Prevent optimization
        std::hint::black_box(result);
    }

    // Generate report
    println!("\nGenerating profiling report...");
    let report = guard.report().build()?;

    // Save flamegraph
    let mut file = File::create("profiling_results/smc_flamegraph.svg")?;
    report.flamegraph(&mut file)?;
    println!("✓ Flamegraph saved to: profiling_results/smc_flamegraph.svg");

    // Save protobuf for pprof analysis
    println!("\nSaving protobuf profile...");
    let profile = report.pprof()?;
    let mut pb_file = File::create("profiling_results/smc.pb")?;
    let mut content = Vec::new();
    profile.encode(&mut content)?;
    pb_file.write_all(&content)?;
    println!("✓ Profile data saved to: profiling_results/smc.pb");

    // Generate text-based reports
    common::generate_text_reports(&report, "smc")?;

    println!("\nFor interactive analysis:");
    println!("  go tool pprof -http=:8080 profiling_results/smc.pb");

    Ok(())
}
