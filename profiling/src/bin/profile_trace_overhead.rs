//! Profile trace storage overhead in hierarchical models
//!
//! Why this profiling target:
//! Hierarchical models create many parameters, stressing the trace storage
//! system (`HashMap`). This profiler isolates trace overhead by comparing
//! models with different numbers of parameters.
//!
//! Expected insights from flamegraph:
//! - `HashMap` insertion/lookup costs
//! - Address hashing overhead
//! - Memory allocation patterns
//! - Benefits of pre-sized `HashMaps`

#![allow(clippy::unwrap_used, clippy::expect_used)]

use aleator::metropolis_hastings::MCMCContext;
use aleator_core::distributions::normal;
use pprof::protos::Message;
use std::fs::File;
use std::io::Write;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Trace Storage Overhead Profiling");
    println!("================================");
    println!("Isolating HashMap performance impact...\n");

    // Create results directory
    std::fs::create_dir_all("profiling_results")?;

    // Warmup
    println!("Warming up...");
    for _ in 0..1000 {
        let mut ctx = MCMCContext::new();
        for i in 0..10 {
            let _ = ctx.sample(("param", i), &normal(0.0, 1.0)).unwrap();
        }
        let _ = ctx.log_prob();
    }

    // Start profiling
    println!("\nProfiling trace overhead with 100 parameters...");
    let guard = pprof::ProfilerGuardBuilder::default()
        .frequency(1000)
        .blocklist(&["libc", "libsystem", "pthread"])
        .build()?;

    // Profile with 100 parameters
    let mut ctx = MCMCContext::new();
    let dist = normal(0.0f64, 1.0f64);

    for _ in 0..100_000 {
        ctx.clear_trace();

        // Create many parameters to stress trace storage
        for i in 0..100 {
            let _ = ctx.sample(("param", i), &dist)?;
        }

        // Force trace traversal
        let log_prob = ctx.log_prob();
        std::hint::black_box(log_prob);
    }

    // Generate reports
    println!("\nGenerating profiling reports...");
    let report = guard.report().build()?;

    // Flamegraph
    let mut file = File::create("profiling_results/trace_overhead_flamegraph.svg")?;
    report.flamegraph(&mut file)?;
    println!("✓ Flamegraph saved to: profiling_results/trace_overhead_flamegraph.svg");

    // Protobuf
    let profile = report.pprof()?;
    let mut pb_file = File::create("profiling_results/trace_overhead.pb")?;
    let mut content = Vec::new();
    profile.encode(&mut content)?;
    pb_file.write_all(&content)?;
    println!("✓ Profile data saved to: profiling_results/trace_overhead.pb");

    // Text report
    let mut text_report = File::create("profiling_results/trace_overhead_stacks.txt")?;
    writeln!(&mut text_report, "Trace Overhead Stack Traces")?;
    writeln!(&mut text_report, "===========================")?;
    writeln!(&mut text_report, "100 parameters, 100k iterations")?;
    writeln!(&mut text_report, "\n{report:#?}")?;
    println!("✓ Stack traces saved to: profiling_results/trace_overhead_stacks.txt");

    println!("\nKey bottlenecks to examine:");
    println!("- HashMap::insert operations");
    println!("- Address hashing overhead");
    println!("- Trace traversal in log_prob");

    Ok(())
}
