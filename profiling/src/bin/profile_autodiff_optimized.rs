//! Profile the optimized autodiff implementation with simplified execution modes.
//!
//! This profiling binary focuses on measuring the performance improvements
//! from our recent optimizations:
//! - Simplified 2-mode execution (Tracing → Compiled)
//! - Unique function naming for recompilation support
//! - Direct gradient computation without intermediate modes
//!
//! Expected results:
//! - Faster compilation due to simplified state machine
//! - Lower overhead from removed `ExecutionMode` checks
//! - Improved gradient computation performance

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator::auto_indexed;
use aleator::autodiff::{GradientContext, GradientEngine};
use aleator_core::distributions::{beta, gamma, normal, uniform};
use aleator_core::{Context, ContextError};
use aleator_profiling::common;
use pprof::protos::Message;
use std::fs::File;
use std::io::Write;
use std::sync::Arc;
use std::time::Instant;

/// Test different model complexities to profile various aspects
mod models {
    use super::{Context, ContextError, GradientContext, auto_indexed, beta, gamma, normal, uniform};

    /// Minimal model for baseline measurements
    pub fn minimal_model(ctx: &mut GradientContext) -> Result<f64, ContextError> {
        let x = ctx.sample("x", &normal(0.0, 1.0))?;
        ctx.observe("obs", &normal(x, 1.0), 2.0)?;
        Ok(x)
    }

    /// Medium complexity with multiple parameters
    pub fn medium_model(ctx: &mut GradientContext) -> Result<f64, ContextError> {
        let mut sum = 0.0;
        for i in 0..10 {
            let x = ctx.sample(auto_indexed(i), &normal(0.0, 1.0))?;
            sum += x;
            ctx.observe(("obs", i), &normal(x, 0.5), 1.5)?;
        }
        Ok(sum)
    }

    /// Complex model with transforms (Beta, Gamma distributions)
    pub fn transform_heavy_model(ctx: &mut GradientContext) -> Result<f64, ContextError> {
        // Parameters requiring transforms
        let alpha = ctx.sample("alpha", &beta(2.0, 5.0))?;
        let scale = ctx.sample("scale", &gamma(3.0, 2.0))?;
        let threshold = ctx.sample("threshold", &uniform(0.0, 1.0))?;

        // Complex likelihood
        let mean = alpha.mul_add(scale, threshold);
        ctx.observe("obs1", &normal(mean, scale), 2.5)?;
        ctx.observe("obs2", &gamma(mean + 1.0, 1.0 / scale), 3.0)?;

        Ok(mean)
    }

    /// Dynamic model that changes structure (tests recompilation)
    pub fn dynamic_model(ctx: &mut GradientContext, iteration: usize) -> Result<f64, ContextError> {
        let base = ctx.sample("base", &normal(0.0, 1.0))?;

        // Variable number of observations based on iteration
        let n_obs = 3 + (iteration % 3);
        for i in 0..n_obs {
            ctx.observe(("dynamic", i), &normal(base, 1.0), 1.0)?;
        }

        Ok(base)
    }
}

#[allow(clippy::needless_pass_by_value)]
fn profile_compilation_overhead(engine: Arc<GradientEngine>) -> Result<(), Box<dyn std::error::Error>> {
    println!("\n1. Compilation Overhead Analysis");
    println!("================================");

    // Test compilation time for different model complexities
    let models = vec![
        (
            "Minimal",
            models::minimal_model as fn(&mut GradientContext) -> Result<f64, ContextError>,
        ),
        (
            "Medium",
            models::medium_model as fn(&mut GradientContext) -> Result<f64, ContextError>,
        ),
        (
            "Transform-heavy",
            models::transform_heavy_model as fn(&mut GradientContext) -> Result<f64, ContextError>,
        ),
    ];

    for (name, model) in models {
        let mut ctx = engine.create_context::<fn(&mut GradientContext) -> Result<f64, ContextError>>();

        // Set parameters
        let params = vec![0.5; 20]; // Enough for all models
        ctx.set_params(&params);

        // Measure compilation time (first run triggers compilation)
        let start = Instant::now();
        let _ = model(&mut ctx)?;
        ctx.complete_tracing()?;
        let compile_time = start.elapsed();

        // Measure compiled execution time
        let mut grad = vec![0.0; 20];
        let start = Instant::now();
        for _ in 0..1000 {
            ctx.reset();
            ctx.set_params(&params);
            let _ = model(&mut ctx)?;
            let _ = ctx.get_log_prob_and_gradient(&mut grad);
        }
        let exec_time = start.elapsed() / 1000;

        println!(
            "  {name:15} - Compile: {:.1}µs, Execute: {:.1}ns, Speedup: {:.1}x",
            compile_time.as_micros(),
            exec_time.as_nanos(),
            compile_time.as_nanos() as f64 / exec_time.as_nanos() as f64
        );
    }

    Ok(())
}

#[allow(clippy::needless_pass_by_value)]
fn profile_gradient_computation(engine: Arc<GradientEngine>) -> Result<(), Box<dyn std::error::Error>> {
    println!("\n2. Gradient Computation Performance");
    println!("===================================");

    let mut ctx = engine.create_context::<fn(&mut GradientContext) -> Result<f64, ContextError>>();

    // Compile the medium model
    let params = vec![0.5; 10];
    ctx.set_params(&params);
    let _ = models::medium_model(&mut ctx)?;
    ctx.complete_tracing()?;

    println!("Profiling gradient computation (100k iterations)...");

    // Start profiling
    let guard = common::create_profiler()?;

    let start = Instant::now();
    let mut grad = vec![0.0; 10];

    for i in 0..100_000 {
        // Vary parameters slightly
        let mut varied_params = params.clone();
        varied_params[0] = 0.1f64.mul_add((f64::from(i) / 10000.0).sin(), 0.5);

        ctx.set_params(&varied_params);
        let log_prob = ctx.get_log_prob_and_gradient(&mut grad);
        std::hint::black_box((log_prob, grad.as_slice()));
    }

    let elapsed = start.elapsed();
    println!("  Total time: {:.2}s", elapsed.as_secs_f64());
    println!("  Per gradient: {:.1}ns", elapsed.as_nanos() as f64 / 100_000.0);
    println!("  Throughput: {:.1}M gradients/sec", 100.0 / elapsed.as_secs_f64());

    // Save profiling results
    let report = guard.report().build()?;

    let mut file = File::create("profiling_results/autodiff_optimized_flamegraph.svg")?;
    report.flamegraph(&mut file)?;

    let profile = report.pprof()?;
    let mut pb_file = File::create("profiling_results/autodiff_optimized.pb")?;
    let mut content = Vec::new();
    profile.encode(&mut content)?;
    pb_file.write_all(&content)?;

    common::generate_text_reports(&report, "autodiff_optimized")?;

    Ok(())
}

#[allow(clippy::needless_pass_by_value)]
fn profile_dynamic_recompilation(engine: Arc<GradientEngine>) -> Result<(), Box<dyn std::error::Error>> {
    println!("\n3. Dynamic Model Recompilation");
    println!("==============================");

    let mut ctx = engine.create_context::<fn(&mut GradientContext) -> Result<f64, ContextError>>();
    let params = vec![0.5; 5];

    println!("Testing recompilation with changing model structure...");

    let start = Instant::now();
    let mut total_compilations = 0;
    let mut errors_caught = 0;

    for i in 0..30 {
        ctx.reset();
        ctx.set_params(&params);

        // This will trigger recompilation when structure changes
        match models::dynamic_model(&mut ctx, i) {
            Ok(_) => {
                // Check if we're still in tracing mode (indicates new structure)
                if ctx.mode == aleator::autodiff::ExecutionMode::Tracing {
                    ctx.complete_tracing()?;
                    total_compilations += 1;
                }

                // Get gradient
                let mut grad = vec![0.0; params.len()];
                let _ = ctx.get_log_prob_and_gradient(&mut grad);
            }
            Err(e) => {
                // Expected error when model structure changes
                if e.to_string().contains("Dynamic model structure detected") {
                    errors_caught += 1;
                    // Reset and retrace with new structure
                    ctx.reset();
                    ctx.set_params(&params);
                    ctx.mode = aleator::autodiff::ExecutionMode::Tracing;
                    let _ = models::dynamic_model(&mut ctx, i)?;
                    ctx.complete_tracing()?;
                    total_compilations += 1;
                } else {
                    return Err(e.into());
                }
            }
        }
    }

    let elapsed = start.elapsed();
    println!("  Total time: {:.2}ms", elapsed.as_millis());
    println!("  Compilations triggered: {total_compilations}");
    println!("  Dynamic structure changes detected: {errors_caught}");
    println!(
        "  Average time per iteration: {:.1}µs",
        elapsed.as_micros() as f64 / 30.0
    );

    Ok(())
}

#[allow(clippy::needless_pass_by_value)]
fn profile_transform_overhead(engine: Arc<GradientEngine>) -> Result<(), Box<dyn std::error::Error>> {
    println!("\n4. Transform Overhead Analysis");
    println!("==============================");

    // Compare models with and without transforms
    let mut ctx_normal = engine.create_context::<fn(&mut GradientContext) -> Result<f64, ContextError>>();
    let mut ctx_transform = engine.create_context::<fn(&mut GradientContext) -> Result<f64, ContextError>>();

    // Compile both models
    let params = vec![0.5; 20];

    ctx_normal.set_params(&params);
    let _ = models::medium_model(&mut ctx_normal)?;
    ctx_normal.complete_tracing()?;

    ctx_transform.set_params(&params);
    let _ = models::transform_heavy_model(&mut ctx_transform)?;
    ctx_transform.complete_tracing()?;

    // Measure performance difference
    let mut grad = vec![0.0; 20];

    let start = Instant::now();
    for _ in 0..10_000 {
        ctx_normal.set_params(&params);
        let _ = ctx_normal.get_log_prob_and_gradient(&mut grad);
    }
    let normal_time = start.elapsed();

    let start = Instant::now();
    for _ in 0..10_000 {
        ctx_transform.set_params(&params);
        let _ = ctx_transform.get_log_prob_and_gradient(&mut grad);
    }
    let transform_time = start.elapsed();

    println!(
        "  Normal distributions: {:.1}ns/gradient",
        normal_time.as_nanos() as f64 / 10_000.0
    );
    println!(
        "  With transforms: {:.1}ns/gradient",
        transform_time.as_nanos() as f64 / 10_000.0
    );
    println!(
        "  Transform overhead: {:.1}%",
        (transform_time.as_nanos() as f64 / normal_time.as_nanos() as f64 - 1.0) * 100.0
    );

    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Optimized Autodiff Profiling");
    println!("============================");
    println!("Profiling the simplified 2-mode autodiff system\n");

    // Create results directory
    std::fs::create_dir_all("profiling_results")?;

    // Create gradient engine
    let engine = Arc::new(GradientEngine::new());

    // Run profiling analyses
    profile_compilation_overhead(Arc::clone(&engine))?;
    profile_gradient_computation(Arc::clone(&engine))?;
    profile_dynamic_recompilation(Arc::clone(&engine))?;
    profile_transform_overhead(engine)?;

    println!("\n✓ Profiling complete!");
    println!("\nResults saved to:");
    println!("  - profiling_results/autodiff_optimized_flamegraph.svg");
    println!("  - profiling_results/autodiff_optimized.pb");
    println!("\nInteractive analysis:");
    println!("  go tool pprof -http=:8080 profiling_results/autodiff_optimized.pb");

    Ok(())
}
