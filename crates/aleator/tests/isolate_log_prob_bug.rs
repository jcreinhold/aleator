//! Isolate the log probability computation bug

#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator::autodiff::GradientContext;
use aleator::autodiff::api::distributions::normal;
use aleator::autodiff::compiler::{DifferentiationAlgorithm, ReverseModeAlgorithm, ReverseModeConfig};
use aleator::nuts::integration::program_recorder::record_program_to_graph as record_program_to_trace;
use aleator_core::{ContextError, Program, auto};
use std::f64::consts::{LN_2, PI};

#[derive(Clone)]
struct SingleNormal;

impl Program<GradientContext> for SingleNormal {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        // Just sample x ~ N(0, 1)
        let _x = ctx.sample(auto(), &normal(0.0, 1.0))?;
        Ok(0.0)
    }
}

#[derive(Clone)]
struct SingleNormalWithScale;

impl Program<GradientContext> for SingleNormalWithScale {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        // Sample x ~ N(0, 2)
        let _x = ctx.sample(auto(), &normal(0.0, 2.0))?;
        Ok(0.0)
    }
}

#[test]
fn test_single_normal_log_prob() {
    println!("=== Testing Single Normal Log Probability ===\n");

    // Test 1: N(0, 1) at x=1.5
    let model = SingleNormal;
    let trace = record_program_to_trace(&model).expect("Failed to trace");
    let config = ReverseModeConfig::default();
    let mut slice = ReverseModeAlgorithm::new(config);
    let compiled = slice.compile(trace).expect("Failed to compile");

    let x = 1.5;
    let (log_prob, _) = compiled.compute(&[x]);

    // Expected: -0.5 * x² - 0.5 * log(2π)
    let expected = (-0.5 * x).mul_add(x, -(0.5 * (2.0 * PI).ln()));

    println!("N(0, 1) at x={x}:");
    println!("  Computed log prob: {log_prob:.10}");
    println!("  Expected log prob: {expected:.10}");
    println!("  Difference: {:.10}", log_prob - expected);

    if (log_prob - expected).abs() > 1e-10 {
        println!("  ❌ MISMATCH!");
    } else {
        println!("  ✓ Match");
    }

    // Test 2: N(0, 2) at x=1.5
    println!("\n");
    let model2 = SingleNormalWithScale;
    let trace2 = record_program_to_trace(&model2).expect("Failed to trace");
    let config2 = ReverseModeConfig::default();
    let mut slice2 = ReverseModeAlgorithm::new(config2);
    let compiled2 = slice2.compile(trace2).expect("Failed to compile");

    let (log_prob2, _) = compiled2.compute(&[x]);

    // Expected: -0.5 * (x/σ)² - log(σ) - 0.5 * log(2π)
    let sigma = 2.0;
    let expected2 = 0.5f64.mul_add(-(2.0 * PI).ln(), (-0.5 * (x / sigma)).mul_add(x / sigma, -sigma.ln()));

    println!("N(0, 2) at x={x}:");
    println!("  Computed log prob: {log_prob2:.10}");
    println!("  Expected log prob: {expected2:.10}");
    println!("  Difference: {:.10}", log_prob2 - expected2);

    if (log_prob2 - expected2).abs() > 1e-10 {
        println!("  ❌ MISMATCH!");
    } else {
        println!("  ✓ Match");
    }
}

#[derive(Clone)]
struct VaryingScale;

impl Program<GradientContext> for VaryingScale {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        // v ~ N(0, 1)
        let v = ctx.sample(auto(), &normal(0.0, 1.0))?;
        // x ~ N(0, exp(v))
        let scale = v.exp(None);
        let _x = ctx.sample(auto(), &normal(0.0, scale))?;
        Ok(0.0)
    }
}

#[test]
fn test_varying_scale_log_prob() {
    println!("=== Testing Varying Scale Log Probability ===\n");

    let model = VaryingScale;
    let trace = record_program_to_trace(&model).expect("Failed to trace");
    let config = ReverseModeConfig::default();
    let mut slice = ReverseModeAlgorithm::new(config);
    let compiled = slice.compile(trace).expect("Failed to compile");

    let v = 0.5;
    let x = 1.0;
    let params = vec![v, x];

    let (log_prob, _) = compiled.compute(&params);

    // Expected log prob
    let log_p_v = (-0.5 * v).mul_add(v, -(0.5 * (2.0 * PI).ln()));
    let sigma = v.exp();
    let log_p_x = 0.5f64.mul_add(-(2.0 * PI).ln(), (-0.5 * (x / sigma)).mul_add(x / sigma, -sigma.ln()));
    let expected = log_p_v + log_p_x;

    println!("Model with v={v}, x={x}:");
    println!("  v ~ N(0, 1), x ~ N(0, exp(v))");
    println!("  sigma = exp(v) = {sigma:.6}");
    println!();
    println!("  Computed log prob: {log_prob:.10}");
    println!("  Expected log prob: {expected:.10}");
    println!("    log p(v):  {log_p_v:.10}");
    println!("    log p(x|v): {log_p_x:.10}");
    println!("  Difference: {:.10}", log_prob - expected);

    if (log_prob - expected).abs() > 1e-10 {
        println!("  ❌ MISMATCH!");

        // Check if it's a constant offset issue
        println!("\n  Checking for constant offset...");
        println!("  Difference / log(2) = {:.10}", (log_prob - expected) / LN_2);
        println!(
            "  Difference / log(√2) = {:.10}",
            (log_prob - expected) / (2.0_f64.sqrt().ln())
        );
    } else {
        println!("  ✓ Match");
    }
}
