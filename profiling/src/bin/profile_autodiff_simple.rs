//! Simplified profile for invisible JIT-compiled automatic differentiation
//!
//! This profiling binary focuses on the core performance characteristics
//! of the invisible autodiff system with JIT compilation.

#![allow(clippy::unwrap_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::arithmetic_side_effects)]

use aleator::autodiff::GradientContext;
use aleator::autodiff::api::distributions::normal;
use aleator::autodiff::api::values::TrackedValue;
use aleator::linalg::ParameterVector;
use aleator::nuts::LogProbabilityModel;
use aleator::nuts::NUTSAutodiffAdapter;
use aleator_core::{ContextError, Program};
use aleator_profiling::common;
use pprof::protos::Message;
use std::fs::File;
use std::io::Write;
use std::time::Instant;

/// Simple quadratic model using Program interface.
#[derive(Clone)]
struct SimpleQuadraticProgram;

impl Program<GradientContext> for SimpleQuadraticProgram {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        // Two parameters with normal priors
        let x = ctx.sample("x", &normal(0.0, 1.0))?;
        let y = ctx.sample("y", &normal(0.0, 1.0))?;

        // Return sum for tracking
        Ok(x + y)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Invisible Autodiff Profiling (Simplified)");
    println!("=========================================");

    // Create adapter
    let adapter = NUTSAutodiffAdapter::new(SimpleQuadraticProgram, 2);
    let test_params = ParameterVector::from_slice(&[1.0, 1.0]);

    // Warmup and compilation
    println!("Warming up and compiling...");
    let compile_start = Instant::now();
    let _ = adapter.log_prob_and_gradient(&test_params)?;
    let compile_time = compile_start.elapsed();
    println!("Compilation took: {:.1}µs", compile_time.as_micros());

    // Additional warmup
    for _ in 0..1000 {
        let _ = adapter.log_prob_and_gradient(&test_params);
    }

    // Create results directory
    std::fs::create_dir_all("profiling_results")?;

    // Start profiling
    let guard = common::create_profiler()?;
    println!("Profiling with frequency: {}Hz", common::get_sampling_frequency());

    let start = Instant::now();

    // Profile compiled execution
    println!("Evaluating compiled gradients...");
    for i in 0..100_000 {
        let x = 0.01f64.mul_add((f64::from(i) / 1000.0).sin(), 1.0);
        let y = 0.01f64.mul_add((f64::from(i) / 1000.0).cos(), 1.0);
        let params = ParameterVector::from_slice(&[x, y]);
        let result = adapter.log_prob_and_gradient(&params)?;
        std::hint::black_box(result);
    }

    let elapsed = start.elapsed();
    println!("Completed in {:.2}s", elapsed.as_secs_f64());
    println!("Per gradient: {:.1}ns", elapsed.as_nanos() as f64 / 100_000.0);
    println!(
        "Speedup from compilation: {:.1}x",
        compile_time.as_nanos() as f64 / (elapsed.as_nanos() as f64 / 100_000.0)
    );

    // Generate reports
    println!("\nGenerating reports...");
    let report = guard.report().build()?;

    // Flamegraph
    let mut file = File::create("profiling_results/invisible_autodiff_simple_flamegraph.svg")?;
    report.flamegraph(&mut file)?;
    println!("✓ Flamegraph saved");

    // Protobuf
    let profile = report.pprof()?;
    let mut pb_file = File::create("profiling_results/invisible_autodiff_simple.pb")?;
    let mut content = Vec::new();
    profile.encode(&mut content)?;
    pb_file.write_all(&content)?;
    println!("✓ Profile data saved");

    common::generate_text_reports(&report, "invisible_autodiff_simple")?;

    println!("\nInteractive analysis:");
    println!("  go tool pprof -http=:8080 profiling_results/invisible_autodiff_simple.pb");

    Ok(())
}
