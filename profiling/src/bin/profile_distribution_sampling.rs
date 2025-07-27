//! Profile Beta distribution sampling - the slowest distribution
//!
//! Why this profiling target:
//! Beta distribution is ~3x slower than other distributions. This focused
//! profiler runs millions of Beta samples to identify bottlenecks in the
//! implementation, particularly in the gamma sampling it depends on.
//!
//! Expected flamegraph insights:
//! - Gamma distribution sampling overhead
//! - Log/exp operations in rejection sampling
//! - RNG state updates

use aleator_core::distributions::{Distribution, beta};
use aleator_core::sampling::new_rng;
use pprof::protos::Message;
use std::fs::File;
use std::io::Write;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Beta Distribution Sampling Profile");
    println!("=================================");
    println!("Profiling the slowest distribution implementation...\n");

    let dist = beta(2.0f64, 5.0f64);
    let mut rng = new_rng();

    // Warmup
    for _ in 0..100_000 {
        let _ = dist.sample(&mut rng);
    }

    println!("Running 10M Beta samples for profiling...");

    // Create results directory
    std::fs::create_dir_all("profiling_results")?;

    // Start profiling
    let guard = pprof::ProfilerGuardBuilder::default()
        .frequency(1000)
        .blocklist(&["libc", "libsystem", "pthread"])
        .build()?;

    // Profile sampling
    for _ in 0..10_000_000 {
        let sample = dist.sample(&mut rng);
        std::hint::black_box(sample);
    }

    // Generate reports
    println!("\nGenerating profiling reports...");
    let report = guard.report().build()?;

    // Flamegraph
    let mut file = File::create("profiling_results/beta_sampling_flamegraph.svg")?;
    report.flamegraph(&mut file)?;
    println!("✓ Flamegraph saved to: profiling_results/beta_sampling_flamegraph.svg");

    // Protobuf
    let profile = report.pprof()?;
    let mut pb_file = File::create("profiling_results/beta_sampling.pb")?;
    let mut content = Vec::new();
    profile.encode(&mut content)?;
    pb_file.write_all(&content)?;
    println!("✓ Profile data saved to: profiling_results/beta_sampling.pb");

    // Text report
    let mut text_report = File::create("profiling_results/beta_sampling_stacks.txt")?;
    writeln!(&mut text_report, "Beta Distribution Sampling Stack Traces")?;
    writeln!(&mut text_report, "=======================================")?;
    writeln!(&mut text_report, "10M samples of Beta(2.0, 5.0)")?;
    writeln!(&mut text_report, "\n{report:#?}")?;
    println!("✓ Stack traces saved to: profiling_results/beta_sampling_stacks.txt");

    println!("\nKey bottlenecks to examine:");
    println!("- beta::sample() implementation");
    println!("- gamma::sample() calls (Beta uses 2 Gamma samples)");
    println!("- Rejection sampling overhead");

    Ok(())
}
