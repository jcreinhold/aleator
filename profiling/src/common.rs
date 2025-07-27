//! Common utilities for profiling binaries

use pprof::{ProfilerGuardBuilder, Report};
use std::fs::{self, File};
use std::io::Write;
use std::process::Command;

/// Default sampling frequency if no config exists
const DEFAULT_SAMPLING_FREQUENCY: i32 = 99;

/// Read sampling frequency from config or use default
pub fn get_sampling_frequency() -> i32 {
    match fs::read_to_string("profiling_config.toml") {
        Ok(config) => {
            // Simple parser for our config format
            for line in config.lines() {
                if let Some(rest) = line.strip_prefix("sampling_frequency = ") {
                    if let Ok(freq) = rest.trim().parse::<i32>() {
                        return freq;
                    }
                }
            }
            DEFAULT_SAMPLING_FREQUENCY
        }
        Err(_) => {
            eprintln!("⚠️  No profiling_config.toml found. Run 'tune_sampling_rate' to optimize.");
            DEFAULT_SAMPLING_FREQUENCY
        }
    }
}

/// Create a profiler guard with optimal settings
///
/// # Errors
/// - `std::io::Error`: If there is an error creating the profiler guard.
pub fn create_profiler() -> Result<pprof::ProfilerGuard<'static>, Box<dyn std::error::Error>> {
    let frequency = get_sampling_frequency();

    ProfilerGuardBuilder::default()
        .frequency(frequency)
        .blocklist(&[
            "libc",
            "libsystem",
            "pthread",
            "vdso",
            "_rt0_",          // Go runtime startup
            "runtime.goexit", // Go runtime
        ])
        .build()
        .map_err(std::convert::Into::into)
}

/// Generate text-based stack count reports from a pprof Report
///
/// Filters out profiler overhead and focuses on application code
///
/// # Errors
/// - `std::io::Error`: If there is an error writing the report to a file.
#[allow(unused_variables)]
pub fn generate_text_reports(report: &Report, base_name: &str) -> Result<(), Box<dyn std::error::Error>> {
    println!("\nGenerating text-based stack counts...");

    let pb_path = format!("profiling_results/{base_name}.pb");

    // Check if go is available
    if Command::new("go").arg("version").output().is_ok() {
        // Common pprof arguments to filter profiler overhead
        let common_args = [
            "-ignore=runtime\\.sigprof",      // Ignore profiler signal handler
            "-ignore=runtime\\.asyncPreempt", // Ignore preemption overhead
            "-ignore=pprof::",                // Ignore pprof internals
            "-focus=aleator",                 // Focus on our code
            "-trim=false",                    // Keep full stacks for context
        ];

        // Generate flat profile (self time)
        let mut flat_args = vec!["tool", "pprof", "-text", "-flat", "-nodecount=30"];
        flat_args.extend_from_slice(&common_args);
        flat_args.push(&pb_path);

        let flat_output = Command::new("go").args(&flat_args).output()?;

        if flat_output.status.success() {
            let mut flat_file = File::create(format!("profiling_results/{base_name}_flat.txt"))?;
            flat_file.write_all(&flat_output.stdout)?;
            println!("✓ Flat profile saved to: profiling_results/{base_name}_flat.txt");

            // Print top functions to console, filtering out noise
            println!("\nTop functions by self time (excluding runtime overhead):");
            let lines: Vec<&str> = std::str::from_utf8(&flat_output.stdout)?
                .lines()
                .skip(2) // Skip header
                .filter(|line| {
                    // Show both aleator functions and their immediate dependencies
                    let has_time = line.trim_start().chars().next().map_or(false, |c| c.is_ascii_digit());
                    has_time && (
                        line.contains("aleator")
                        || line.contains("hashbrown")
                        || line.contains("std::collections")
                    ) && !line.contains("runtime.")
                        && !line.contains("syscall.")
                        && !line.contains("_cgo_")
                })
                .take(15)
                .collect();

            for (i, line) in lines.iter().enumerate() {
                if i < 10 {
                    println!("  {line}");
                }
            }

            if lines.len() < 5 {
                println!("  (Note: Consider longer profiling runs for more samples)");
            }
        }

        // Generate cumulative profile (total time)
        let mut cum_args = vec!["tool", "pprof", "-text", "-cum", "-nodecount=30"];
        cum_args.extend_from_slice(&common_args);
        cum_args.push(&pb_path);

        let cum_output = Command::new("go").args(&cum_args).output()?;

        if cum_output.status.success() {
            let mut cum_file = File::create(format!("profiling_results/{base_name}_cumulative.txt"))?;
            cum_file.write_all(&cum_output.stdout)?;
            println!("✓ Cumulative profile saved to: profiling_results/{base_name}_cumulative.txt");
        }

        // Generate focused call graph for hot paths
        let graph_output = Command::new("go")
            .args([
                "tool",
                "pprof",
                "-text",
                "-nodecount=20",
                "-focus=aleator::.*", // Focus on all aleator functions
                "-ignore=runtime\\.",
                &pb_path,
            ])
            .output()?;

        if graph_output.status.success() {
            let mut graph_file = File::create(format!("profiling_results/{base_name}_hotpath.txt"))?;
            graph_file.write_all(&graph_output.stdout)?;
            println!("✓ Hot path analysis saved to: profiling_results/{base_name}_hotpath.txt");
        }
    } else {
        println!("⚠️  'go tool pprof' not available. Install Go for text-based analysis.");
        println!("   On macOS: brew install go");
        println!("   On Linux: sudo apt install golang");
    }

    Ok(())
}
