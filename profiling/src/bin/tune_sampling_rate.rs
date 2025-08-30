//! Empirically determine optimal sampling rate for profiling
//!
//! This binary runs a standard workload at different sampling frequencies
//! to find the sweet spot that maximizes stack trace diversity while
//! minimizing profiler overhead.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use aleator::metropolis_hastings::MCMCContext;
use aleator::{auto, auto_indexed};
use aleator_core::distributions::{bernoulli, beta};
use pprof::ProfilerGuardBuilder;
use std::collections::HashSet;
use std::fs::File;
use std::io::Write;
use std::time::Instant;

/// Test workload that represents typical Aleator usage
fn run_workload(iterations: u32) {
    use aleator::metropolis_hastings::{MCMCConfig, MCMCSampler, MetropolisHastings};

    // Use a simple MCMC model that runs fast but exercises the key paths
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        let bias = ctx.sample(auto(), &beta(2.0f64, 2.0f64))?;

        for i in 0usize..10 {
            ctx.observe(auto_indexed(i), &bernoulli(bias), 1.0f64)?;
        }

        Ok(bias)
    };

    let mcmc = MetropolisHastings::new(0.5).unwrap();
    let config = MCMCConfig::new()
        .with_chains(1)
        .with_warmup(100)
        .with_samples(iterations as usize)
        .with_seed(Some(42));

    let _ = mcmc.sample(model, config);
}

/// Measure baseline performance without profiling
fn measure_baseline(iterations: u32) -> f64 {
    let start = Instant::now();
    run_workload(iterations);
    start.elapsed().as_secs_f64()
}

/// Profile at given frequency and analyze results
fn profile_at_frequency(freq: i32, iterations: u32) -> Result<(f64, usize, f64), Box<dyn std::error::Error>> {
    let start = Instant::now();

    let guard = ProfilerGuardBuilder::default()
        .frequency(freq)
        .blocklist(&["libc", "libsystem", "pthread"])
        .build()?;

    run_workload(iterations);

    let elapsed = start.elapsed().as_secs_f64();
    let report = guard.report().build()?;

    // Count unique stack traces
    let mut unique_stacks = HashSet::new();
    let mut total_samples = 0;
    let mut profiler_samples = 0;

    // Parse debug output to count stacks
    let debug_str = format!("{report:?}");
    for line in debug_str.lines() {
        if line.contains("FRAME:") {
            unique_stacks.insert(line.to_string());
            total_samples += 1;

            // Count profiler overhead
            if line.contains("pprof::") || line.contains("backtrace::") || line.contains("signal") {
                profiler_samples += 1;
            }
        }
    }

    let profiler_overhead = if total_samples > 0 {
        f64::from(profiler_samples) / f64::from(total_samples)
    } else {
        0.0
    };

    Ok((elapsed, unique_stacks.len(), profiler_overhead))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Sampling Rate Tuning for Aleator Profiling");
    println!("==========================================\n");

    let test_iterations = 10_000u32;

    // Test frequencies from ~50 Hz to ~1000 Hz (with primes to avoid overlapping periodicity in sampling)
    let frequencies = vec![47, 101, 151, 199, 251, 307, 353, 401, 503, 601, 701, 809, 907, 997];

    println!("Measuring baseline performance...");
    let baseline = measure_baseline(test_iterations);
    println!("Baseline: {baseline:.3}s for {test_iterations} iterations\n");

    let mut results = Vec::new();

    for &freq in &frequencies {
        print!("Testing {freq}Hz... ");
        std::io::stdout().flush()?;

        match profile_at_frequency(freq, test_iterations) {
            Ok((elapsed, unique_stacks, profiler_overhead)) => {
                let overhead_pct = ((elapsed - baseline) / baseline) * 100.0;
                println!("done");
                println!("  Runtime: {elapsed:.3}s (overhead: {overhead_pct:+.1}%)");
                println!("  Unique stacks: {unique_stacks}");
                println!("  Profiler contamination: {:.1}%", profiler_overhead * 100.0);

                results.push((freq, overhead_pct, unique_stacks, profiler_overhead));
            }
            Err(e) => {
                println!("failed: {e}");
            }
        }
    }

    // Find optimal frequency
    println!("\nAnalyzing results...");

    // Score each frequency: maximize stack diversity, minimize overhead and contamination
    let mut best_score = f64::NEG_INFINITY;
    let mut best_freq = 99;

    for &(freq, overhead, stacks, contamination) in &results {
        // Normalize metrics
        let max_stacks = results.iter().map(|(_, _, s, _)| *s).max().unwrap_or(1) as f64;
        let stack_score = stacks as f64 / max_stacks;

        // Penalize overhead (accept up to 5% overhead)
        let overhead_penalty = if overhead < 5.0 {
            (overhead / 5.0).mul_add(-0.2, 1.0)
        } else {
            0.8 - (overhead - 5.0) / 100.0
        };

        // Heavily penalize profiler contamination
        let contamination_penalty = contamination.mul_add(-2.0, 1.0);

        let score = stack_score * overhead_penalty * contamination_penalty;

        println!(
            "  {freq}Hz: score={score:.3} (stacks={stack_score:.2}, overhead={overhead_penalty:.2}, contam={contamination_penalty:.2})"
        );

        if score > best_score {
            best_score = score;
            best_freq = freq;
        }
    }

    println!("\nOptimal sampling frequency: {best_freq}Hz");

    // Save to config file
    let config_content = format!(
        "# Aleator Profiling Configuration\n\
         # Generated by tune_sampling_rate\n\
         # System: {}\n\
         # Date: {}\n\
         \n\
         # Optimal sampling frequency (Hz)\n\
         sampling_frequency = {}\n\
         \n\
         # Tuning results:\n\
         # Baseline runtime: {:.3}s\n\
         # Test iterations: {}\n",
        std::env::consts::OS,
        "auto-generated",
        best_freq,
        baseline,
        test_iterations
    );

    let mut config_file = File::create("profiling_config.toml")?;
    config_file.write_all(config_content.as_bytes())?;
    println!("\nConfiguration saved to: profiling_config.toml");

    // Also create detailed results file
    let mut results_file = File::create("profiling_results/tuning_results.txt")?;
    writeln!(&mut results_file, "Sampling Rate Tuning Results")?;
    writeln!(&mut results_file, "==========================\n")?;
    writeln!(&mut results_file, "Freq(Hz)  Overhead%  UniqueStacks  Contamination%")?;
    writeln!(&mut results_file, "--------  ---------  ------------  --------------")?;

    for (freq, overhead, stacks, contamination) in results {
        writeln!(
            &mut results_file,
            "{:7}   {:8.1}   {:11}   {:13.1}",
            freq,
            overhead,
            stacks,
            contamination * 100.0
        )?;
    }

    writeln!(&mut results_file, "\nOptimal frequency: {best_freq}Hz")?;
    println!("Detailed results saved to: profiling_results/tuning_results.txt");

    Ok(())
}
