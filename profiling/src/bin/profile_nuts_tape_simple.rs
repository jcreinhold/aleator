//! Profile NUTS with tape-based autodiff using simple models.
//!
//! This profiling binary uses simple models that work reliably
//! with the tape-based autodiff system.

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

// ============================================================================
// Simple models for tape-based NUTS
// ============================================================================

/// Simplest possible model - single Gaussian
fn single_gaussian(vars: &[Variable]) -> AutodiffResult<Variable> {
    let x = vars[0].clone();
    // Standard normal: -0.5 * x^2
    Variable::constant(-0.5) * x.square()?
}

/// Two-dimensional Gaussian
fn two_gaussian(vars: &[Variable]) -> AutodiffResult<Variable> {
    let x = vars[0].clone();
    let y = vars[1].clone();

    // Independent normals: -0.5 * (x^2 + y^2)
    let x_term = Variable::constant(-0.5) * x.square()?;
    let y_term = Variable::constant(-0.5) * y.square()?;
    x_term? + y_term?
}

/// Three-dimensional Gaussian with correlation
fn correlated_gaussian(vars: &[Variable]) -> AutodiffResult<Variable> {
    let x = vars[0].clone();
    let y = vars[1].clone();
    let z = vars[2].clone();

    // Quadratic form: -0.5 * (x^2 + y^2 + z^2) - 0.2 * x*y
    let quadratic = Variable::constant(-0.5) * ((x.clone().square()? + y.clone().square()?)? + z.square()?)?;
    let correlation = Variable::constant(-0.2) * (x * y)?;
    quadratic? + correlation?
}

/// Five-dimensional Gaussian
fn five_gaussian(vars: &[Variable]) -> AutodiffResult<Variable> {
    let mut log_prob = Variable::constant(0.0);

    // Sum of independent Gaussians
    for x in vars.iter().take(5) {
        let term = Variable::constant(-0.5) * x.clone().square()?;
        log_prob = (log_prob + term?)?;
    }

    Ok(log_prob)
}

/// Ten-dimensional Gaussian for scaling tests
fn ten_gaussian(vars: &[Variable]) -> AutodiffResult<Variable> {
    let mut log_prob = Variable::constant(0.0);

    for x in vars.iter().take(10) {
        let term = Variable::constant(-0.5) * x.clone().square()?;
        log_prob = (log_prob + term?)?;
    }

    // Add some correlations
    if vars.len() >= 10 {
        let corr1 = Variable::constant(-0.1) * (vars[0].clone() * vars[1].clone())?;
        let corr2 = Variable::constant(-0.1) * (vars[2].clone() * vars[3].clone())?;
        log_prob = ((log_prob + corr1?)? + corr2?)?;
    }

    Ok(log_prob)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("NUTS with Tape-Based Autodiff Profiling");
    println!("========================================");
    println!("Profiling NUTS gradient computation with tape-based system\n");

    // Create results directory
    std::fs::create_dir_all("profiling_results")?;

    // Configuration
    let iterations = 10_000; // Number of gradient evaluations
    let warmup = 1_000;

    println!("Configuration:");
    println!("  Warmup: {warmup} gradient evaluations");
    println!("  Profile: {iterations} gradient evaluations");
    println!("  Models: 1D, 2D, 3D correlated, 5D, 10D\n");

    // Create adapters
    let adapter_1d = AutodiffModelAdapter::new(single_gaussian, 1);
    let adapter_2d = AutodiffModelAdapter::new(two_gaussian, 2);
    let adapter_3d = AutodiffModelAdapter::new(correlated_gaussian, 3);
    let adapter_5d = AutodiffModelAdapter::new(five_gaussian, 5);
    let adapter_10d = AutodiffModelAdapter::new(ten_gaussian, 10);

    // Warmup phase
    println!("Warming up...");
    for _ in 0..warmup {
        let _ = adapter_1d.log_prob_and_gradient(&ParameterVector::from_slice(&[0.5]));
        let _ = adapter_2d.log_prob_and_gradient(&ParameterVector::from_slice(&[0.5, -0.5]));
        let _ = adapter_3d.log_prob_and_gradient(&ParameterVector::from_slice(&[0.5, -0.5, 0.2]));
    }

    // Start profiling
    let guard = common::create_profiler()?;
    println!("Profiling (frequency: {}Hz)...", common::get_sampling_frequency());

    let start = Instant::now();

    // Profile 1D
    println!("\n1D Gaussian:");
    let start_1d = Instant::now();
    for i in 0..iterations {
        let x = 0.1f64.mul_add((f64::from(i) / 1000.0).sin(), 0.5);
        let point = ParameterVector::from_slice(&[x]);
        let (log_prob, grad) = adapter_1d.log_prob_and_gradient(&point)?;
        std::hint::black_box((log_prob, grad));
    }
    let time_1d = start_1d.elapsed();
    println!(
        "  Time: {:.2}ms, Per gradient: {:.1}ns",
        time_1d.as_millis(),
        time_1d.as_nanos() as f64 / f64::from(iterations)
    );

    // Profile 2D
    println!("2D Gaussian:");
    let start_2d = Instant::now();
    for i in 0..iterations {
        let x = 0.1f64.mul_add((f64::from(i) / 1000.0).sin(), 0.5);
        let y = 0.1f64.mul_add((f64::from(i) / 1000.0).cos(), -0.5);
        let point = ParameterVector::from_slice(&[x, y]);
        let (log_prob, grad) = adapter_2d.log_prob_and_gradient(&point)?;
        std::hint::black_box((log_prob, grad));
    }
    let time_2d = start_2d.elapsed();
    println!(
        "  Time: {:.2}ms, Per gradient: {:.1}ns",
        time_2d.as_millis(),
        time_2d.as_nanos() as f64 / f64::from(iterations)
    );

    // Profile 3D correlated
    println!("3D Correlated:");
    let start_3d = Instant::now();
    for i in 0..iterations {
        let x = 0.1f64.mul_add((f64::from(i) / 1000.0).sin(), 0.5);
        let y = 0.1f64.mul_add((f64::from(i) / 1000.0).cos(), -0.5);
        let z = 0.05f64.mul_add((f64::from(i) / 500.0).sin(), 0.2);
        let point = ParameterVector::from_slice(&[x, y, z]);
        let (log_prob, grad) = adapter_3d.log_prob_and_gradient(&point)?;
        std::hint::black_box((log_prob, grad));
    }
    let time_3d = start_3d.elapsed();
    println!(
        "  Time: {:.2}ms, Per gradient: {:.1}ns",
        time_3d.as_millis(),
        time_3d.as_nanos() as f64 / f64::from(iterations)
    );

    // Profile 5D
    println!("5D Gaussian:");
    let start_5d = Instant::now();
    for i in 0..iterations / 2 {
        // Fewer iterations for larger model
        let mut params = vec![0.0; 5];
        params[0] = 0.1f64.mul_add((f64::from(i) / 1000.0).sin(), 0.5);
        params[1] = 0.1f64.mul_add((f64::from(i) / 1000.0).cos(), -0.5);
        let point = ParameterVector::from_slice(&params);
        let (log_prob, grad) = adapter_5d.log_prob_and_gradient(&point)?;
        std::hint::black_box((log_prob, grad));
    }
    let time_5d = start_5d.elapsed();
    println!(
        "  Time: {:.2}ms, Per gradient: {:.1}ns",
        time_5d.as_millis(),
        time_5d.as_nanos() as f64 / (f64::from(iterations) / 2.0)
    );

    // Profile 10D
    println!("10D Gaussian:");
    let start_10d = Instant::now();
    for i in 0..iterations / 5 {
        // Even fewer for largest model
        let mut params = vec![0.0; 10];
        params[0] = 0.1f64.mul_add((f64::from(i) / 1000.0).sin(), 0.5);
        let point = ParameterVector::from_slice(&params);
        let (log_prob, grad) = adapter_10d.log_prob_and_gradient(&point)?;
        std::hint::black_box((log_prob, grad));
    }
    let time_10d = start_10d.elapsed();
    println!(
        "  Time: {:.2}ms, Per gradient: {:.1}ns",
        time_10d.as_millis(),
        time_10d.as_nanos() as f64 / (f64::from(iterations) / 5.0)
    );

    let total_time = start.elapsed();

    // Save profiling results
    println!("\nGenerating profiling reports...");
    let report = guard.report().build()?;

    // Flamegraph
    let mut file = File::create("profiling_results/nuts_tape_simple_flamegraph.svg")?;
    report.flamegraph(&mut file)?;
    println!("✓ Flamegraph: profiling_results/nuts_tape_simple_flamegraph.svg");

    // Protobuf
    let profile = report.pprof()?;
    let mut pb_file = File::create("profiling_results/nuts_tape_simple.pb")?;
    let mut content = Vec::new();
    profile.encode(&mut content)?;
    pb_file.write_all(&content)?;
    println!("✓ Profile data: profiling_results/nuts_tape_simple.pb");

    // Text reports
    common::generate_text_reports(&report, "nuts_tape_simple")?;

    // Summary
    println!("\nSummary:");
    println!("========");
    println!("Total profiling time: {:.2}s", total_time.as_secs_f64());
    println!("\nPer-gradient timing:");
    println!("  1D:  {:.1}ns", time_1d.as_nanos() as f64 / f64::from(iterations));
    println!("  2D:  {:.1}ns", time_2d.as_nanos() as f64 / f64::from(iterations));
    println!("  3D:  {:.1}ns", time_3d.as_nanos() as f64 / f64::from(iterations));
    println!(
        "  5D:  {:.1}ns",
        time_5d.as_nanos() as f64 / (f64::from(iterations) / 2.0)
    );
    println!(
        "  10D: {:.1}ns",
        time_10d.as_nanos() as f64 / (f64::from(iterations) / 5.0)
    );

    println!("\nScaling analysis:");
    let ns_per_param = (time_10d.as_nanos() as f64 / (f64::from(iterations) / 5.0)
        - time_1d.as_nanos() as f64 / f64::from(iterations))
        / 9.0;
    println!("  ~{ns_per_param:.1}ns per additional parameter");

    println!("\nAnalysis commands:");
    println!("  go tool pprof -http=:8080 profiling_results/nuts_tape_simple.pb");

    Ok(())
}
