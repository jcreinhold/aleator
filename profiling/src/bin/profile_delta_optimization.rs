//! Profile the delta-based trace optimization in MCMC
//!
//! Why this profiling target:
//! This specifically profiles the `evaluate_at_parameter` function with our new
//! delta-based approach to measure the performance improvement over cloning.
//!
//! Expected flamegraph insights:
//! - `ProposalDelta` creation overhead (should be minimal)
//! - `apply_proposal` / `rollback_proposal` performance
//! - Program re-execution time
//! - Absence of clone operations

use aleator::metropolis_hastings::{MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings};
use aleator::{auto, auto_indexed};
use aleator_core::distributions::{bernoulli, beta};
use aleator_profiling::common;
use pprof::protos::Message;
use std::fs::File;
use std::io::Write;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Delta Optimization MCMC Profile");
    println!("==============================");
    println!("Profiling delta-based trace modifications...\n");

    let sampler = MetropolisHastings::new(0.1)?;

    // Use moderate size for clean profiling
    let config = MCMCConfig::new().chains(1).warmup(500).samples(5000);

    println!("Configuration:");
    println!("- Simple beta-bernoulli model");
    println!("- 10 observations");
    println!("- 5,500 total MCMC iterations\n");

    // Create results directory
    std::fs::create_dir_all("profiling_results")?;

    // Warmup
    println!("Warming up...");
    let warmup_start = Instant::now();
    let _warmup_result = sampler.sample(
        |ctx: &mut MCMCContext| {
            let theta = ctx.sample(auto(), &beta(2.0, 2.0))?;
            for i in 0..10 {
                ctx.observe(auto_indexed(i), &bernoulli(theta), 1.0)?;
            }
            Ok(theta)
        },
        MCMCConfig::new().chains(1).warmup(100).samples(100),
    )?;
    println!("Warmup completed in {:?}", warmup_start.elapsed());

    // Start profiling with optimal settings
    println!("\nStarting profiling...");
    let guard = common::create_profiler()?;
    println!("Using sampling frequency: {}Hz", common::get_sampling_frequency());

    // Profile the MCMC run
    let profile_start = Instant::now();
    let result = sampler.sample(
        |ctx: &mut MCMCContext| {
            let theta = ctx.sample(auto(), &beta(2.0, 2.0))?;

            // Use 10 observations to create a moderate-sized trace
            for i in 0..10 {
                ctx.observe(auto_indexed(i), &bernoulli(theta), 1.0)?;
            }

            Ok(theta)
        },
        config,
    )?;
    let profile_duration = profile_start.elapsed();

    // Calculate performance metrics
    let total_iterations = 500 + 5000; // warmup + samples
    let iterations_per_sec = f64::from(total_iterations) / profile_duration.as_secs_f64();
    let microseconds_per_iteration = profile_duration.as_micros() as f64 / f64::from(total_iterations);

    println!("\nPerformance Metrics:");
    println!("- Total runtime: {profile_duration:?}");
    println!("- Iterations/sec: {iterations_per_sec:.0}");
    println!("- μs/iteration: {microseconds_per_iteration:.2}");
    println!("- Acceptance rate: {:.1}%", result.diagnostics.acceptance_rate * 100.0);

    // Generate reports
    println!("\nGenerating profiling reports...");
    let report = guard.report().build()?;

    // Save flamegraph
    let mut file = File::create("profiling_results/delta_optimization_flamegraph.svg")?;
    report.flamegraph(&mut file)?;
    println!("✓ Flamegraph saved to: profiling_results/delta_optimization_flamegraph.svg");

    // Save protobuf
    let profile = report.pprof()?;
    let mut pb_file = File::create("profiling_results/delta_optimization.pb")?;
    let mut content = Vec::new();
    profile.encode(&mut content)?;
    pb_file.write_all(&content)?;
    println!("✓ Profile data saved to: profiling_results/delta_optimization.pb");

    // Generate text reports
    common::generate_text_reports(&report, "delta_optimization")?;

    // Create a summary report
    let mut summary = File::create("profiling_results/delta_optimization_summary.txt")?;
    writeln!(&mut summary, "Delta Optimization Performance Summary")?;
    writeln!(&mut summary, "=====================================")?;
    writeln!(&mut summary, "\nConfiguration:")?;
    writeln!(&mut summary, "- Model: Beta-Bernoulli with 10 observations")?;
    writeln!(
        &mut summary,
        "- Iterations: {total_iterations} (500 warmup + 5000 samples)"
    )?;
    writeln!(&mut summary, "\nPerformance:")?;
    writeln!(&mut summary, "- Runtime: {profile_duration:?}")?;
    writeln!(&mut summary, "- Throughput: {iterations_per_sec:.0} iterations/sec")?;
    writeln!(&mut summary, "- Latency: {microseconds_per_iteration:.2} μs/iteration")?;
    writeln!(
        &mut summary,
        "- Acceptance rate: {:.1}%",
        result.diagnostics.acceptance_rate * 100.0
    )?;
    writeln!(&mut summary, "\nExpected optimizations visible in flamegraph:")?;
    writeln!(&mut summary, "- No trace cloning operations")?;
    writeln!(&mut summary, "- Minimal ProposalDelta overhead")?;
    writeln!(&mut summary, "- Fast apply_proposal/rollback_proposal")?;
    println!("✓ Summary saved to: profiling_results/delta_optimization_summary.txt");

    println!("\nKey areas to examine in flamegraph:");
    println!("- evaluate_at_parameter (should show delta operations)");
    println!("- create_proposal_delta / apply_proposal / rollback_proposal");
    println!("- Absence of ExecutionTrace::clone");
    println!("- Program re-execution overhead");

    println!("\nFor interactive analysis:");
    println!("  go tool pprof -http=:8080 profiling_results/delta_optimization.pb");

    Ok(())
}
