//! Simplified profile for tape-based automatic differentiation
//!
//! This profiling binary focuses on the core performance characteristics
//! of the tape-based autodiff system.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::unwrap_used)]

use aleator::autodiff::{AutodiffResult, Variable};
use aleator::metropolis_hastings::linalg::ParameterVector;
use aleator::nuts::{AutodiffModelAdapter, LogProbabilityModel};
use aleator_profiling::common;
use pprof::protos::Message;
use std::fs::File;
use std::io::Write;
use std::time::Instant;

/// Simple quadratic model for profiling.
fn simple_model(vars: &[Variable]) -> AutodiffResult<Variable> {
    let x = vars[0].clone();
    let y = vars[1].clone();

    // Simple quadratic: -0.5 * (x^2 + y^2)
    let x_sq = x.square()?;
    let y_sq = y.square()?;
    let sum = (x_sq + y_sq)?;
    Variable::constant(-0.5) * sum
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Tape-Based Autodiff Profiling (Simplified)");
    println!("==========================================");

    // Create adapter
    let adapter = AutodiffModelAdapter::new(simple_model, 2);
    let test_point = ParameterVector::from_slice(&[1.0, 1.0]);

    // Warmup
    println!("Warming up...");
    for _ in 0..1000 {
        let _ = adapter.log_prob_and_gradient(&test_point);
    }

    // Create results directory
    std::fs::create_dir_all("profiling_results")?;

    // Start profiling
    let guard = common::create_profiler()?;
    println!("Profiling with frequency: {}Hz", common::get_sampling_frequency());

    let start = Instant::now();

    // Profile gradient evaluations
    println!("Evaluating gradients...");
    for i in 0..100_000 {
        let x = 0.01f64.mul_add((f64::from(i) / 1000.0).sin(), 1.0);
        let y = 0.01f64.mul_add((f64::from(i) / 1000.0).cos(), 1.0);
        let point = ParameterVector::from_slice(&[x, y]);
        let result = adapter.log_prob_and_gradient(&point)?;
        std::hint::black_box(result);
    }

    let elapsed = start.elapsed();
    println!("Completed in {:.2}s", elapsed.as_secs_f64());
    println!("Per gradient: {:.1}ns", elapsed.as_nanos() as f64 / 100_000.0);

    // Generate reports
    println!("\nGenerating reports...");
    let report = guard.report().build()?;

    // Flamegraph
    let mut file = File::create("profiling_results/tape_autodiff_simple_flamegraph.svg")?;
    report.flamegraph(&mut file)?;
    println!("✓ Flamegraph saved");

    // Protobuf
    let profile = report.pprof()?;
    let mut pb_file = File::create("profiling_results/tape_autodiff_simple.pb")?;
    let mut content = Vec::new();
    profile.encode(&mut content)?;
    pb_file.write_all(&content)?;
    println!("✓ Profile data saved");

    common::generate_text_reports(&report, "tape_autodiff_simple")?;

    println!("\nInteractive analysis:");
    println!("  go tool pprof -http=:8080 profiling_results/tape_autodiff_simple.pb");

    Ok(())
}
