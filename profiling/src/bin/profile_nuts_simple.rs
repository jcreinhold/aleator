//! Profile NUTS with invisible autodiff using simple models.
//!
//! This profiling binary uses simple models that work reliably
//! with the invisible autodiff system.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::unwrap_used)]

use aleator::autodiff::GradientContext;
use aleator::autodiff::api::distributions::normal;
use aleator::autodiff::api::values::TrackedValue;
use aleator::linalg::ParameterVector;
use aleator::nuts::NUTSAutodiffAdapter;
use aleator::nuts::{LogProbabilityModel, dynamics::ModelEvaluation};
use aleator::{auto, auto_indexed};
use aleator_core::{ContextError, Program};
use aleator_profiling::common;
use pprof::protos::Message;
use std::fs::File;
use std::io::Write;
use std::time::Instant;

// ============================================================================
// Simple models for invisible NUTS
// ============================================================================

/// Simplest possible model - single Gaussian
#[derive(Clone)]
struct SingleGaussian;

impl Program<GradientContext> for SingleGaussian {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        // Sample from standard normal
        let x = ctx.sample(auto(), &normal(0.0, 1.0))?;
        Ok(x)
    }
}

/// Two-dimensional Gaussian
#[derive(Clone)]
struct TwoGaussian;

impl Program<GradientContext> for TwoGaussian {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        // Sample two independent normals
        let x = ctx.sample(auto(), &normal(0.0, 1.0))?;
        let y = ctx.sample(auto(), &normal(0.0, 1.0))?;
        Ok(x + y)
    }
}

/// Three-dimensional Gaussian with correlation
#[derive(Clone)]
struct CorrelatedGaussian;

impl Program<GradientContext> for CorrelatedGaussian {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        // Sample three parameters with some correlation structure
        let x = ctx.sample(auto(), &normal(0.0, 1.0))?;
        let y = ctx.sample(auto(), &normal(x * TrackedValue::immediate(0.2), 1.0))?; // Correlated with x
        let z = ctx.sample(auto(), &normal(0.0, 1.0))?;
        Ok(x + y + z)
    }
}

/// Five-dimensional Gaussian
#[derive(Clone)]
struct FiveGaussian;

impl Program<GradientContext> for FiveGaussian {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        let mut sum = TrackedValue::immediate(0.0);
        // Sample five independent Gaussians
        for i in 0..5 {
            let x = ctx.sample(auto_indexed(i), &normal(0.0, 1.0))?;
            sum = sum + x;
        }
        Ok(sum)
    }
}

/// Ten-dimensional Gaussian for scaling tests
#[derive(Clone)]
struct TenGaussian;

impl Program<GradientContext> for TenGaussian {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        let mut params = Vec::with_capacity(10);
        // Sample first parameter
        let x0 = ctx.sample(auto(), &normal(0.0, 1.0))?;

        // Sample second parameter with correlation to first
        let x1 = ctx.sample(auto(), &normal(x0 * TrackedValue::immediate(0.1), 1.0))?;
        params.push(x0);
        params.push(x1);

        // Sample third parameter
        let x2 = ctx.sample(auto(), &normal(0.0, 1.0))?;

        // Sample fourth parameter with correlation to third
        let x3 = ctx.sample(auto(), &normal(x2 * TrackedValue::immediate(0.1), 1.0))?;
        params.push(x2);
        params.push(x3);

        // Sample remaining parameters independently
        for i in 4..10 {
            let x = ctx.sample(auto_indexed(i), &normal(0.0, 1.0))?;
            params.push(x);
        }

        Ok(params.iter().fold(TrackedValue::immediate(0.0), |acc, x| acc + *x))
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("NUTS with Invisible Autodiff Profiling");
    println!("========================================");
    println!("Profiling NUTS gradient computation with JIT-compiled system\n");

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
    println!("Creating adapters (compilation happens on first use)...");
    let adapter_1d = NUTSAutodiffAdapter::new(SingleGaussian, 1)?;
    let adapter_2d = NUTSAutodiffAdapter::new(TwoGaussian, 2)?;
    let adapter_3d = NUTSAutodiffAdapter::new(CorrelatedGaussian, 3)?;
    let adapter_5d = NUTSAutodiffAdapter::new(FiveGaussian, 5)?;
    let adapter_10d = NUTSAutodiffAdapter::new(TenGaussian, 10)?;

    // Warmup phase (triggers JIT compilation)
    println!("Warming up (JIT compilation happens here)...");
    let start_compile = Instant::now();
    for _ in 0..warmup {
        let _ = adapter_1d.evaluate(&ParameterVector::from_slice(&[0.5]));
        let _ = adapter_2d.evaluate(&ParameterVector::from_slice(&[0.5, -0.5]));
        let _ = adapter_3d.evaluate(&ParameterVector::from_slice(&[0.5, -0.5, 0.2]));
    }
    let compile_time = start_compile.elapsed();
    println!("  Warmup + compilation time: {:.2}ms\n", compile_time.as_millis());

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
        let ModelEvaluation {
            log_prob,
            gradient: grad,
            constrained_params: _,
        } = adapter_1d.evaluate(&point)?;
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
        let ModelEvaluation {
            log_prob,
            gradient: grad,
            constrained_params: _,
        } = adapter_2d.evaluate(&point)?;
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
        let ModelEvaluation {
            log_prob,
            gradient: grad,
            constrained_params: _,
        } = adapter_3d.evaluate(&point)?;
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
        let ModelEvaluation {
            log_prob,
            gradient: grad,
            constrained_params: _,
        } = adapter_5d.evaluate(&point)?;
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
        let ModelEvaluation {
            log_prob,
            gradient: grad,
            constrained_params: _,
        } = adapter_10d.evaluate(&point)?;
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
    let mut file = File::create("profiling_results/nuts_invisible_simple_flamegraph.svg")?;
    report.flamegraph(&mut file)?;
    println!("✓ Flamegraph: profiling_results/nuts_invisible_simple_flamegraph.svg");

    // Protobuf
    let profile = report.pprof()?;
    let mut pb_file = File::create("profiling_results/nuts_invisible_simple.pb")?;
    let mut content = Vec::new();
    profile.encode(&mut content)?;
    pb_file.write_all(&content)?;
    println!("✓ Profile data: profiling_results/nuts_invisible_simple.pb");

    // Text reports
    common::generate_text_reports(&report, "nuts_invisible_simple")?;

    // Summary
    println!("\nSummary:");
    println!("========");
    println!("Total warmup + compilation time: {:.2}ms", compile_time.as_millis());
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

    println!("\nSpeedup over tape-based:");
    println!("  Compare with results from profile_nuts_tape_simple");

    println!("\nCompilation amortization:");
    let total_gradients = iterations + iterations + iterations + iterations / 2 + iterations / 5;
    let compile_ns = compile_time.as_nanos() as f64;
    let per_gradient_overhead = compile_ns / f64::from(total_gradients);
    println!("  Total gradients: {total_gradients}");
    println!("  Overhead per gradient: {per_gradient_overhead:.2}ns");
    println!("  Break-even at ~{} gradients", (compile_ns / 100.0) as usize); // Assuming ~100ns speedup

    println!("\nAnalysis commands:");
    println!("  go tool pprof -http=:8080 profiling_results/nuts_invisible_simple.pb");

    Ok(())
}
