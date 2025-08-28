//! Profile the optimized autodiff implementation with direct compilation.
//!
//! This profiling binary focuses on measuring the performance of the
//! JIT-compiled autodiff system:
//! - Fast gradient computation with compiled functions
//! - Memory-efficient operation
//! - Multiple model complexities
//!
//! Expected results:
//! - Fast compilation via Cranelift JIT
//! - High-throughput gradient computation
//! - Low memory overhead

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator::auto_indexed;
use aleator::autodiff::GradientContext;
use aleator::autodiff::api::distributions::{beta, gamma, normal, uniform};
use aleator::autodiff::api::values::TrackedValue;
use aleator::linalg::ParameterVector;
use aleator::nuts::LogProbabilityModel;
use aleator::nuts::NUTSAutodiffAdapter;
use aleator::nuts::dynamics::ModelEvaluation;
use aleator_core::{ContextError, Program};
use aleator_profiling::common;
use pprof::protos::Message;
use std::fs::File;
use std::io::Write;
use std::time::Instant;

/// Test different model complexities to profile various aspects
mod models {
    use super::{ContextError, GradientContext, Program, TrackedValue, auto_indexed, beta, gamma, normal, uniform};

    /// Minimal model for baseline measurements
    #[derive(Clone)]
    pub struct MinimalModel;

    impl Program<GradientContext> for MinimalModel {
        type Output = TrackedValue;

        fn run(&self, ctx: &mut GradientContext) -> Result<TrackedValue, ContextError> {
            let x = ctx.sample("x", &normal(0.0, 1.0))?;
            ctx.observe("obs", &normal(x, 1.0), 2.0)?;
            Ok(x)
        }
    }

    /// Medium complexity with multiple parameters
    #[derive(Clone)]
    pub struct MediumModel;

    impl Program<GradientContext> for MediumModel {
        type Output = TrackedValue;

        fn run(&self, ctx: &mut GradientContext) -> Result<TrackedValue, ContextError> {
            let mut sum = TrackedValue::immediate(0.0);
            for i in 0..10 {
                let x = ctx.sample(auto_indexed(i), &normal(0.0, 1.0))?;
                sum = sum + x;
                ctx.observe(("obs", i), &normal(x, 0.5), 1.5)?;
            }
            Ok(sum)
        }
    }

    /// Complex model with transforms (Beta, Gamma distributions)
    #[derive(Clone)]
    pub struct TransformHeavyModel;

    impl Program<GradientContext> for TransformHeavyModel {
        type Output = TrackedValue;

        fn run(&self, ctx: &mut GradientContext) -> Result<TrackedValue, ContextError> {
            // Parameters requiring transforms
            let alpha = ctx.sample("alpha", &beta(2.0, 5.0))?;
            let scale = ctx.sample("scale", &gamma(3.0, 2.0))?;
            let threshold = ctx.sample("threshold", &uniform(0.0, 1.0))?;

            // Complex likelihood
            let mean = alpha * scale + threshold;
            ctx.observe("obs1", &normal(mean, scale), 2.5)?;
            let mean_plus_one = mean + TrackedValue::immediate(1.0);
            let inv_scale = TrackedValue::immediate(1.0) / scale;
            ctx.observe("obs2", &gamma(mean_plus_one, inv_scale), 3.0)?;

            Ok(mean)
        }
    }
}

fn profile_compilation_overhead() -> Result<(), Box<dyn std::error::Error>> {
    println!("\n1. Compilation Overhead Analysis");
    println!("================================");
    println!("Measuring JIT compilation time vs execution time...\n");

    // Minimal model
    {
        let model = models::MinimalModel;
        let start = Instant::now();
        let adapter = NUTSAutodiffAdapter::new(model, 1)?;
        let compile_time = start.elapsed();

        // Measure execution time
        let params = ParameterVector::from_slice(&[0.5]);
        let start = Instant::now();
        for _ in 0..1000 {
            let ModelEvaluation {
                log_prob,
                gradient: grad,
                constrained_params: _,
            } = adapter.evaluate(&params)?;
            std::hint::black_box((log_prob, grad));
        }
        let exec_time = start.elapsed() / 1000;

        println!(
            "  Minimal         - Compile: {:.1}µs, Execute: {:.1}ns, Speedup: {:.1}x",
            compile_time.as_micros(),
            exec_time.as_nanos(),
            compile_time.as_nanos() as f64 / exec_time.as_nanos() as f64
        );
    }

    // Medium model
    {
        let model = models::MediumModel;
        let start = Instant::now();
        let adapter = NUTSAutodiffAdapter::new(model, 10)?;
        let compile_time = start.elapsed();

        // Measure execution time
        let params = ParameterVector::from_slice(&[0.5; 10]);
        let start = Instant::now();
        for _ in 0..1000 {
            let ModelEvaluation {
                log_prob,
                gradient: grad,
                constrained_params: _,
            } = adapter.evaluate(&params)?;
            std::hint::black_box((log_prob, grad));
        }
        let exec_time = start.elapsed() / 1000;

        println!(
            "  Medium          - Compile: {:.1}µs, Execute: {:.1}ns, Speedup: {:.1}x",
            compile_time.as_micros(),
            exec_time.as_nanos(),
            compile_time.as_nanos() as f64 / exec_time.as_nanos() as f64
        );
    }

    // Transform-heavy model
    {
        let model = models::TransformHeavyModel;
        let start = Instant::now();
        let adapter = NUTSAutodiffAdapter::new(model, 3)?;
        let compile_time = start.elapsed();

        // Measure execution time
        let params = ParameterVector::from_slice(&[0.5, 0.5, 0.5]);
        let start = Instant::now();
        for _ in 0..1000 {
            let ModelEvaluation {
                log_prob,
                gradient: grad,
                constrained_params: _,
            } = adapter.evaluate(&params)?;
            std::hint::black_box((log_prob, grad));
        }
        let exec_time = start.elapsed() / 1000;

        println!(
            "  Transform-heavy - Compile: {:.1}µs, Execute: {:.1}ns, Speedup: {:.1}x",
            compile_time.as_micros(),
            exec_time.as_nanos(),
            compile_time.as_nanos() as f64 / exec_time.as_nanos() as f64
        );
    }

    Ok(())
}

fn profile_gradient_computation() -> Result<(), Box<dyn std::error::Error>> {
    println!("\n2. Gradient Computation Performance");
    println!("===================================");

    // Use the medium model for profiling
    let model = models::MediumModel;
    let adapter = NUTSAutodiffAdapter::new(model, 10)?;

    println!("Profiling gradient computation (100k iterations)...");

    // Start profiling
    let guard = common::create_profiler()?;

    let start = Instant::now();

    for i in 0..100_000 {
        // Vary parameters slightly
        let mut varied_params = vec![0.5; 10];
        varied_params[0] = 0.1f64.mul_add((f64::from(i) / 10000.0).sin(), 0.5);
        let params = ParameterVector::from_slice(&varied_params);
        let ModelEvaluation {
            log_prob,
            gradient: grads,
            constrained_params: _,
        } = adapter.evaluate(&params)?;
        std::hint::black_box((log_prob, grads));
    }

    let elapsed = start.elapsed();
    let per_gradient = elapsed.as_nanos() as f64 / 100_000.0;

    println!("  Total time: {:.2}s", elapsed.as_secs_f64());
    println!("  Per gradient: {per_gradient:.1}ns");
    println!("  Throughput: {:.1}M gradients/sec", 1_000.0 / per_gradient);

    // Save profiling data
    let report = guard.report().build()?;

    // Flamegraph
    let mut file = File::create("profiling_results/autodiff_optimized_flamegraph.svg")?;
    report.flamegraph(&mut file)?;

    // Protobuf
    let profile = report.pprof()?;
    let mut pb_file = File::create("profiling_results/autodiff_optimized.pb")?;
    let mut content = Vec::new();
    profile.encode(&mut content)?;
    pb_file.write_all(&content)?;

    Ok(())
}

fn profile_transform_overhead() -> Result<(), Box<dyn std::error::Error>> {
    println!("\n3. Transform Overhead Analysis");
    println!("==============================");

    // Compare models with and without transforms
    let minimal = models::MinimalModel;
    let transform_heavy = models::TransformHeavyModel;

    let minimal_adapter = NUTSAutodiffAdapter::new(minimal, 1)?;
    let transform_adapter = NUTSAutodiffAdapter::new(transform_heavy, 3)?;

    // Measure minimal model
    let params_minimal = ParameterVector::from_slice(&[0.5]);
    let start = Instant::now();
    for _ in 0..10_000 {
        let ModelEvaluation {
            log_prob,
            gradient: grad,
            constrained_params: _,
        } = minimal_adapter.evaluate(&params_minimal)?;
        std::hint::black_box((log_prob, grad));
    }
    let minimal_time = start.elapsed() / 10_000;

    // Measure transform-heavy model
    let params_transform = ParameterVector::from_slice(&[0.5, 0.5, 0.5]);
    let start = Instant::now();
    for _ in 0..10_000 {
        let ModelEvaluation {
            log_prob,
            gradient: grad,
            constrained_params: _,
        } = transform_adapter.evaluate(&params_transform)?;
        std::hint::black_box((log_prob, grad));
    }
    let transform_time = start.elapsed() / 10_000;

    println!("  Minimal (no transforms):     {:.1}ns", minimal_time.as_nanos());
    println!("  Transform-heavy (3 params):  {:.1}ns", transform_time.as_nanos());
    println!(
        "  Transform overhead:          {:.1}ns",
        (transform_time - minimal_time).as_nanos()
    );
    println!(
        "  Overhead ratio:              {:.1}x",
        transform_time.as_nanos() as f64 / minimal_time.as_nanos() as f64
    );

    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Optimized Autodiff Profiling");
    println!("============================");
    println!("Profiling JIT-compiled gradient computation\n");

    // Create results directory
    std::fs::create_dir_all("profiling_results")?;

    // Run profiling tasks
    profile_compilation_overhead()?;
    profile_gradient_computation()?;
    profile_transform_overhead()?;

    println!("\n4. Summary");
    println!("==========");
    println!("✓ JIT compilation overhead measured");
    println!("✓ Gradient computation performance profiled");
    println!("✓ Transform overhead analyzed");
    println!("\nResults saved to profiling_results/");
    println!("\nTo analyze flamegraph:");
    println!("  open profiling_results/autodiff_optimized_flamegraph.svg");
    println!("\nTo analyze with pprof:");
    println!("  go tool pprof -http=:8080 profiling_results/autodiff_optimized.pb");

    Ok(())
}
