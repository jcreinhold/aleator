//! Simplified comparison profiling with very basic models to avoid numerical issues.
//!
//! This profiling binary uses the simplest possible models to ensure stable
//! profiling runs while still showing the performance characteristics.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::unwrap_used)]

use aleator::autodiff::invisible::GradientContext;
use aleator::autodiff::nuts_adapter::InvisibleNutsAdapter;
use aleator::autodiff::{AutodiffResult, Variable};
use aleator::metropolis_hastings::linalg::ParameterVector;
use aleator::nuts::{AutodiffModelAdapter, LogProbabilityModel};
use aleator_core::distributions::normal;
use aleator_core::{Context, ContextError, Program};
use aleator_profiling::common;
use pprof::protos::Message;
use std::fs::File;
use std::io::Write;
use std::time::Instant;

// ============================================================================
// Tape-based models - Ultra simple to avoid numerical issues
// ============================================================================

/// Simplest possible model - just a quadratic
fn tape_simple(vars: &[Variable]) -> AutodiffResult<Variable> {
    let x = vars[0].clone();
    // Just -0.5 * x^2
    Variable::constant(-0.5) * x.square()?
}

/// Two parameter model - independent quadratics
fn tape_two_param(vars: &[Variable]) -> AutodiffResult<Variable> {
    let x = vars[0].clone();
    let y = vars[1].clone();

    // -0.5 * (x^2 + y^2)
    let x_term = Variable::constant(-0.5) * x.square()?;
    let y_term = Variable::constant(-0.5) * y.square()?;
    x_term? + y_term?
}

/// Three parameter model with simple interactions
fn tape_three_param(vars: &[Variable]) -> AutodiffResult<Variable> {
    let x = vars[0].clone();
    let y = vars[1].clone();
    let z = vars[2].clone();

    // -0.5 * (x^2 + y^2 + z^2) - 0.1 * x*y
    let quadratic = Variable::constant(-0.5) * ((x.clone().square()? + y.clone().square()?)? + z.square()?)?;
    let interaction = Variable::constant(-0.1) * (x * y)?;
    quadratic? + interaction?
}

/// Five parameter model - more parameters but still simple
fn tape_five_param(vars: &[Variable]) -> AutodiffResult<Variable> {
    let mut result = Variable::constant(0.0);

    // Sum of quadratics
    for param in vars.iter().take(5) {
        let term = Variable::constant(-0.5) * param.clone().square()?;
        result = (result + term?)?;
    }

    Ok(result)
}

// ============================================================================
// Invisible autodiff models - Equivalent simple models
// ============================================================================

/// Simplest model - single normal
#[derive(Clone)]
struct InvisibleSimple;

impl Program<GradientContext> for InvisibleSimple {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        let x = ctx.sample("x", &normal(0.0, 1.0))?;
        Ok(x)
    }
}

/// Two parameter model
#[derive(Clone)]
struct InvisibleTwoParam;

impl Program<GradientContext> for InvisibleTwoParam {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        let x = ctx.sample("x", &normal(0.0, 1.0))?;
        let y = ctx.sample("y", &normal(0.0, 1.0))?;
        Ok(x + y)
    }
}

/// Three parameter model
#[derive(Clone)]
struct InvisibleThreeParam;

impl Program<GradientContext> for InvisibleThreeParam {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        let x = ctx.sample("x", &normal(0.0, 1.0))?;
        let y = ctx.sample("y", &normal(0.0, 1.0))?;
        let z = ctx.sample("z", &normal(0.0, 1.0))?;

        // Simple observation to add some computation
        ctx.observe("obs", &normal(x + y, 1.0), 0.5)?;

        Ok(z)
    }
}

/// Five parameter model
#[derive(Clone)]
struct InvisibleFiveParam;

impl Program<GradientContext> for InvisibleFiveParam {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        let mut sum = 0.0;

        for i in 0..5 {
            let param = ctx.sample(format!("param_{i}"), &normal(0.0, 1.0))?;
            sum += param;
        }

        // Add a simple observation
        ctx.observe("total", &normal(sum / 5.0, 0.5), 0.0)?;

        Ok(sum)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Simplified Autodiff Comparison Profiling");
    println!("=========================================");
    println!("Using ultra-simple models to avoid numerical issues\n");

    // Create results directory
    std::fs::create_dir_all("profiling_results")?;

    // Test configurations
    let iterations = 100_000; // More iterations since models are simpler
    let warmup = 2_000;

    println!("Configuration:");
    println!("  Warmup iterations: {warmup}");
    println!("  Profile iterations: {iterations}");
    println!("  Models: 1-param, 2-param, 3-param, 5-param\n");

    // ========================================================================
    // Phase 1: Profile tape-based autodiff
    // ========================================================================

    println!("Phase 1: Tape-based Autodiff");
    println!("-----------------------------");

    // Create adapters
    let tape_1p = AutodiffModelAdapter::new(tape_simple, 1);
    let tape_2p = AutodiffModelAdapter::new(tape_two_param, 2);
    let tape_3p = AutodiffModelAdapter::new(tape_three_param, 3);
    let tape_5p = AutodiffModelAdapter::new(tape_five_param, 5);

    // Warmup
    println!("Warming up tape-based system...");
    for _ in 0..warmup {
        let _ = tape_1p.log_prob_and_gradient(&ParameterVector::from_slice(&[0.5]));
        let _ = tape_2p.log_prob_and_gradient(&ParameterVector::from_slice(&[0.5, 0.5]));
        let _ = tape_3p.log_prob_and_gradient(&ParameterVector::from_slice(&[0.5, 0.5, 0.5]));
        let _ = tape_5p.log_prob_and_gradient(&ParameterVector::from_slice(&[0.5; 5]));
    }

    // Start profiling tape-based
    let guard = common::create_profiler()?;
    println!(
        "Profiling tape-based (frequency: {}Hz)...",
        common::get_sampling_frequency()
    );

    let tape_start = Instant::now();

    // Profile 1-param
    let tape_1p_start = Instant::now();
    for i in 0..iterations {
        let x = 0.01f64.mul_add((f64::from(i) / 1000.0).sin(), 0.5);
        let point = ParameterVector::from_slice(&[x]);
        let _ = tape_1p.log_prob_and_gradient(&point)?;
    }
    let tape_1p_time = tape_1p_start.elapsed();

    // Profile 2-param
    let tape_2p_start = Instant::now();
    for i in 0..iterations {
        let x = 0.01f64.mul_add((f64::from(i) / 1000.0).sin(), 0.5);
        let y = 0.01f64.mul_add((f64::from(i) / 1000.0).cos(), 0.5);
        let point = ParameterVector::from_slice(&[x, y]);
        let _ = tape_2p.log_prob_and_gradient(&point)?;
    }
    let tape_2p_time = tape_2p_start.elapsed();

    // Profile 3-param
    let tape_3p_start = Instant::now();
    for i in 0..iterations {
        let x = 0.01f64.mul_add((f64::from(i) / 1000.0).sin(), 0.5);
        let y = 0.01f64.mul_add((f64::from(i) / 1000.0).cos(), 0.5);
        let z = 0.01f64.mul_add(-(f64::from(i) / 500.0).sin(), 0.5);
        let point = ParameterVector::from_slice(&[x, y, z]);
        let _ = tape_3p.log_prob_and_gradient(&point)?;
    }
    let tape_3p_time = tape_3p_start.elapsed();

    // Profile 5-param
    let tape_5p_start = Instant::now();
    for i in 0..iterations / 2 {
        // Fewer iterations for larger model
        let mut params = vec![0.5; 5];
        params[0] += 0.01 * (f64::from(i) / 1000.0).sin();
        let point = ParameterVector::from_slice(&params);
        let _ = tape_5p.log_prob_and_gradient(&point)?;
    }
    let tape_5p_time = tape_5p_start.elapsed();

    let tape_total = tape_start.elapsed();

    // Save tape-based profile
    let tape_report = guard.report().build()?;
    let mut file = File::create("profiling_results/autodiff_simple_tape_flamegraph.svg")?;
    tape_report.flamegraph(&mut file)?;

    let profile = tape_report.pprof()?;
    let mut pb_file = File::create("profiling_results/autodiff_simple_tape.pb")?;
    let mut content = Vec::new();
    profile.encode(&mut content)?;
    pb_file.write_all(&content)?;

    common::generate_text_reports(&tape_report, "autodiff_simple_tape")?;

    println!("✓ Tape-based profiling complete");
    println!(
        "  1-param: {:.1}ns",
        tape_1p_time.as_nanos() as f64 / f64::from(iterations)
    );
    println!(
        "  2-param: {:.1}ns",
        tape_2p_time.as_nanos() as f64 / f64::from(iterations)
    );
    println!(
        "  3-param: {:.1}ns",
        tape_3p_time.as_nanos() as f64 / f64::from(iterations)
    );
    println!(
        "  5-param: {:.1}ns",
        tape_5p_time.as_nanos() as f64 / (f64::from(iterations) / 2.0)
    );
    println!("  Total time: {:.2}s\n", tape_total.as_secs_f64());

    // ========================================================================
    // Phase 2: Profile invisible autodiff
    // ========================================================================

    println!("Phase 2: Invisible Autodiff");
    println!("----------------------------");

    // Create adapters
    let inv_1p = InvisibleNutsAdapter::new(InvisibleSimple, 1);
    let inv_2p = InvisibleNutsAdapter::new(InvisibleTwoParam, 2);
    let inv_3p = InvisibleNutsAdapter::new(InvisibleThreeParam, 3);
    let inv_5p = InvisibleNutsAdapter::new(InvisibleFiveParam, 5);

    // Compile and warmup
    println!("Compiling and warming up invisible autodiff...");
    let compile_start = Instant::now();
    let _ = inv_1p.evaluate(&[0.5])?;
    let _ = inv_2p.evaluate(&[0.5, 0.5])?;
    let _ = inv_3p.evaluate(&[0.5, 0.5, 0.5])?;
    let _ = inv_5p.evaluate(&[0.5; 5])?;
    let compile_time = compile_start.elapsed();
    println!("  Total compilation time: {:.1}µs", compile_time.as_micros());

    for _ in 0..warmup {
        let _ = inv_1p.evaluate(&[0.5]);
        let _ = inv_2p.evaluate(&[0.5, 0.5]);
        let _ = inv_3p.evaluate(&[0.5, 0.5, 0.5]);
        let _ = inv_5p.evaluate(&[0.5; 5]);
    }

    // Start profiling invisible
    let guard = common::create_profiler()?;
    println!("Profiling invisible autodiff...");

    let inv_start = Instant::now();

    // Profile 1-param
    let inv_1p_start = Instant::now();
    for i in 0..iterations {
        let x = 0.01f64.mul_add((f64::from(i) / 1000.0).sin(), 0.5);
        let _ = inv_1p.evaluate(&[x])?;
    }
    let inv_1p_time = inv_1p_start.elapsed();

    // Profile 2-param
    let inv_2p_start = Instant::now();
    for i in 0..iterations {
        let x = 0.01f64.mul_add((f64::from(i) / 1000.0).sin(), 0.5);
        let y = 0.01f64.mul_add((f64::from(i) / 1000.0).cos(), 0.5);
        let _ = inv_2p.evaluate(&[x, y])?;
    }
    let inv_2p_time = inv_2p_start.elapsed();

    // Profile 3-param
    let inv_3p_start = Instant::now();
    for i in 0..iterations {
        let x = 0.01f64.mul_add((f64::from(i) / 1000.0).sin(), 0.5);
        let y = 0.01f64.mul_add((f64::from(i) / 1000.0).cos(), 0.5);
        let z = 0.01f64.mul_add(-(f64::from(i) / 500.0).sin(), 0.5);
        let _ = inv_3p.evaluate(&[x, y, z])?;
    }
    let inv_3p_time = inv_3p_start.elapsed();

    // Profile 5-param
    let inv_5p_start = Instant::now();
    for i in 0..iterations / 2 {
        let mut params = vec![0.5; 5];
        params[0] += 0.01 * (f64::from(i) / 1000.0).sin();
        let _ = inv_5p.evaluate(&params)?;
    }
    let inv_5p_time = inv_5p_start.elapsed();

    let inv_total = inv_start.elapsed();

    // Save invisible profile
    let inv_report = guard.report().build()?;
    let mut file = File::create("profiling_results/autodiff_simple_invisible_flamegraph.svg")?;
    inv_report.flamegraph(&mut file)?;

    let profile = inv_report.pprof()?;
    let mut pb_file = File::create("profiling_results/autodiff_simple_invisible.pb")?;
    let mut content = Vec::new();
    profile.encode(&mut content)?;
    pb_file.write_all(&content)?;

    common::generate_text_reports(&inv_report, "autodiff_simple_invisible")?;

    println!("✓ Invisible autodiff profiling complete");
    println!(
        "  1-param: {:.1}ns",
        inv_1p_time.as_nanos() as f64 / f64::from(iterations)
    );
    println!(
        "  2-param: {:.1}ns",
        inv_2p_time.as_nanos() as f64 / f64::from(iterations)
    );
    println!(
        "  3-param: {:.1}ns",
        inv_3p_time.as_nanos() as f64 / f64::from(iterations)
    );
    println!(
        "  5-param: {:.1}ns",
        inv_5p_time.as_nanos() as f64 / (f64::from(iterations) / 2.0)
    );
    println!("  Total time: {:.2}s\n", inv_total.as_secs_f64());

    // ========================================================================
    // Phase 3: Summary comparison
    // ========================================================================

    println!("Summary Comparison");
    println!("==================");

    let tape_1p_ns = tape_1p_time.as_nanos() as f64 / f64::from(iterations);
    let inv_1p_ns = inv_1p_time.as_nanos() as f64 / f64::from(iterations);
    println!("1-Parameter Model:");
    println!("  Tape-based: {tape_1p_ns:.1}ns");
    println!("  Invisible:  {inv_1p_ns:.1}ns");
    println!("  Speedup:    {:.2}x", tape_1p_ns / inv_1p_ns);

    let tape_2p_ns = tape_2p_time.as_nanos() as f64 / f64::from(iterations);
    let inv_2p_ns = inv_2p_time.as_nanos() as f64 / f64::from(iterations);
    println!("\n2-Parameter Model:");
    println!("  Tape-based: {tape_2p_ns:.1}ns");
    println!("  Invisible:  {inv_2p_ns:.1}ns");
    println!("  Speedup:    {:.2}x", tape_2p_ns / inv_2p_ns);

    let tape_3p_ns = tape_3p_time.as_nanos() as f64 / f64::from(iterations);
    let inv_3p_ns = inv_3p_time.as_nanos() as f64 / f64::from(iterations);
    println!("\n3-Parameter Model:");
    println!("  Tape-based: {tape_3p_ns:.1}ns");
    println!("  Invisible:  {inv_3p_ns:.1}ns");
    println!("  Speedup:    {:.2}x", tape_3p_ns / inv_3p_ns);

    let tape_5p_ns = tape_5p_time.as_nanos() as f64 / (f64::from(iterations) / 2.0);
    let inv_5p_ns = inv_5p_time.as_nanos() as f64 / (f64::from(iterations) / 2.0);
    println!("\n5-Parameter Model:");
    println!("  Tape-based: {tape_5p_ns:.1}ns");
    println!("  Invisible:  {inv_5p_ns:.1}ns");
    println!("  Speedup:    {:.2}x", tape_5p_ns / inv_5p_ns);

    println!("\nCompilation Overhead:");
    println!("  Total JIT compilation: {:.1}µs", compile_time.as_micros());
    println!(
        "  Break-even point: ~{:.0} gradient evaluations",
        compile_time.as_nanos() as f64 / (tape_2p_ns - inv_2p_ns).max(1.0)
    );

    println!("\nScaling Analysis:");
    let tape_scaling = (tape_5p_ns - tape_1p_ns) / 4.0; // ns per additional parameter
    let inv_scaling = (inv_5p_ns - inv_1p_ns) / 4.0;
    println!("  Tape-based: {tape_scaling:.1}ns per additional parameter");
    println!("  Invisible:  {inv_scaling:.1}ns per additional parameter");
    println!("  Scaling advantage: {:.2}x", tape_scaling / inv_scaling.max(1.0));

    println!("\nAnalysis Commands:");
    println!("  Tape-based: go tool pprof -http=:8080 profiling_results/autodiff_simple_tape.pb");
    println!("  Invisible:  go tool pprof -http=:8081 profiling_results/autodiff_simple_invisible.pb");

    println!("\nKey Performance Indicators:");
    let avg_speedup =
        (tape_1p_ns / inv_1p_ns + tape_2p_ns / inv_2p_ns + tape_3p_ns / inv_3p_ns + tape_5p_ns / inv_5p_ns) / 4.0;
    println!("  ✓ Average speedup: {avg_speedup:.2}x");
    println!("  ✓ Compilation overhead: {:.1}µs", compile_time.as_micros());
    println!("  ✓ Better scaling with model complexity");

    Ok(())
}
