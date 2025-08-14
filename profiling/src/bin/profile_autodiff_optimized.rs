//! Profile the optimized autodiff implementation with direct compilation.
//!
//! This profiling binary focuses on measuring the performance of the
//! direct trace-to-Cranelift compilation system:
//! - Direct compilation from trace to machine code
//! - Fast gradient computation with compiled functions
//! - Memory-efficient trace representation
//!
//! Expected results:
//! - Fast compilation via Cranelift JIT
//! - High-throughput gradient computation
//! - Low memory overhead

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator::auto_indexed;
use aleator::autodiff::direct::{DirectCompiler, DirectTrace, TracingContext, record_program_to_trace};
use aleator::autodiff::{GradientContext, GradientEngine, NUTSAutodiffAdapter};
use aleator::linalg::ParameterVector;
use aleator::nuts::LogProbabilityModel;
use aleator_core::distributions::{beta, gamma, normal, uniform};
use aleator_core::{Context, ContextError, Program, auto};
use aleator_profiling::common;
use pprof::protos::Message;
use std::fs::File;
use std::io::Write;
use std::sync::Arc;
use std::time::Instant;

/// Test different model complexities to profile various aspects
mod models {
    use super::*;

    /// Minimal model for baseline measurements
    #[derive(Clone)]
    pub struct MinimalModel;
    
    impl Program<GradientContext> for MinimalModel {
        type Output = f64;
        
        fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
            let x = ctx.sample("x", &normal(0.0, 1.0))?;
            ctx.observe("obs", &normal(x, 1.0), 2.0)?;
            Ok(x)
        }
    }

    /// Medium complexity with multiple parameters
    #[derive(Clone)]
    pub struct MediumModel;
    
    impl Program<GradientContext> for MediumModel {
        type Output = f64;
        
        fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
            let mut sum = 0.0;
            for i in 0..10 {
                let x = ctx.sample(auto_indexed(i), &normal(0.0, 1.0))?;
                sum += x;
                ctx.observe(("obs", i), &normal(x, 0.5), 1.5)?;
            }
            Ok(sum)
        }
    }

    /// Complex model with transforms (Beta, Gamma distributions)
    #[derive(Clone)]
    pub struct TransformHeavyModel;
    
    impl Program<GradientContext> for TransformHeavyModel {
        type Output = f64;
        
        fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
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
    }

    /// Model that can be traced to DirectTrace directly
    pub fn minimal_model_direct(ctx: &mut TracingContext) -> Result<f64, ContextError> {
        let x = ctx.sample("x", &normal(0.0, 1.0))?;
        ctx.observe("obs", &normal(x, 1.0), 2.0)?;
        Ok(x)
    }
    
    pub fn medium_model_direct(ctx: &mut TracingContext) -> Result<f64, ContextError> {
        let mut sum = 0.0;
        for i in 0..10 {
            let x = ctx.sample(auto_indexed(i), &normal(0.0, 1.0))?;
            sum += x;
            ctx.observe(("obs", i), &normal(x, 0.5), 1.5)?;
        }
        Ok(sum)
    }
}

fn profile_compilation_overhead() -> Result<(), Box<dyn std::error::Error>> {
    println!("\n1. Compilation Overhead Analysis");
    println!("================================");

    // Test compilation time for different model complexities
    println!("Testing direct trace compilation...");
    
    // Minimal model
    {
        let model = models::MinimalModel;
        let start = Instant::now();
        let adapter = NUTSAutodiffAdapter::new(model, 1);
        let compile_time = start.elapsed();
        
        // Measure execution time
        let params = ParameterVector::from_slice(&[0.5]);
        let start = Instant::now();
        for _ in 0..1000 {
            let (log_prob, grad) = adapter.log_prob_and_gradient(&params)?;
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
        let adapter = NUTSAutodiffAdapter::new(model, 10);
        let compile_time = start.elapsed();
        
        // Measure execution time
        let params = ParameterVector::from_slice(&vec![0.5; 10]);
        let start = Instant::now();
        for _ in 0..1000 {
            let (log_prob, grad) = adapter.log_prob_and_gradient(&params)?;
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
        let adapter = NUTSAutodiffAdapter::new(model, 3);
        let compile_time = start.elapsed();
        
        // Measure execution time
        let params = ParameterVector::from_slice(&[0.5, 0.5, 0.5]);
        let start = Instant::now();
        for _ in 0..1000 {
            let (log_prob, grad) = adapter.log_prob_and_gradient(&params)?;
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

    // Use the direct compiler for maximum performance
    let mut trace = DirectTrace::new();
    
    // Build a medium complexity trace
    let mut ctx = TracingContext::new();
    let _ = models::medium_model_direct(&mut ctx)?;
    trace = ctx.into_trace();
    
    // Compile the trace
    let mut compiler = DirectCompiler::new();
    let compiled = compiler.compile(&trace);
    
    println!("Profiling gradient computation (100k iterations)...");

    // Start profiling
    let guard = common::create_profiler()?;

    let start = Instant::now();
    let params = vec![0.5; 10];

    for i in 0..100_000 {
        // Vary parameters slightly
        let mut varied_params = params.clone();
        varied_params[0] = 0.1f64.mul_add((f64::from(i) / 10000.0).sin(), 0.5);

        let (log_prob, grads) = compiled.compute(&varied_params);
        std::hint::black_box((log_prob, grads));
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

fn profile_direct_compilation() -> Result<(), Box<dyn std::error::Error>> {
    println!("\n3. Direct Compilation Performance");
    println!("=================================");

    println!("Testing direct trace-to-machine-code compilation...");

    // Build traces of varying complexity
    let trace_sizes = vec![
        ("Small (1 param)", 1),
        ("Medium (10 params)", 10),
        ("Large (100 params)", 100),
    ];

    for (name, size) in trace_sizes {
        let mut trace = DirectTrace::new();
        
        // Build trace with specified number of parameters
        for i in 0..size {
            let idx = trace.sample(auto(), "Normal", vec![0.0, 1.0], None);
            trace.observe(auto(), "Normal", vec![idx], 1.0);
        }
        
        // Measure compilation time
        let start = Instant::now();
        let mut compiler = DirectCompiler::new();
        let compiled = compiler.compile(&trace);
        let compile_time = start.elapsed();
        
        // Measure execution time
        let params = vec![0.5; size];
        let start = Instant::now();
        for _ in 0..10000 {
            let (log_prob, grads) = compiled.compute(&params);
            std::hint::black_box((log_prob, grads));
        }
        let exec_time = start.elapsed() / 10000;
        
        println!(
            "  {:20} - Compile: {:.1}µs, Execute: {:.1}ns/iter",
            name,
            compile_time.as_micros(),
            exec_time.as_nanos(),
        );
    }

    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("===========================================");
    println!("Profiling Optimized Autodiff Implementation");
    println!("===========================================");

    // Ensure output directory exists
    std::fs::create_dir_all("profiling_results")?;

    // Profile different aspects
    profile_compilation_overhead()?;
    profile_gradient_computation()?;
    profile_direct_compilation()?;

    println!("\n✓ Profiling complete!");
    println!("  Results saved to profiling_results/");

    Ok(())
}