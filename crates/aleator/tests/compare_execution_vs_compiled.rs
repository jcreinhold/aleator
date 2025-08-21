//! Compare execution mode vs compiled mode log probabilities

#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator::autodiff::GradientContext;
use aleator::autodiff::api::distributions::normal;
use aleator::autodiff::compiler::{DifferentiationAlgorithm, ReverseModeAlgorithm, ReverseModeConfig};
use aleator::nuts::integration::program_recorder::record_program_to_graph as record_program_to_trace;
use aleator_core::{ContextError, Program};

#[derive(Clone)]
struct HierarchicalModel;

impl Program<GradientContext> for HierarchicalModel {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        let v = ctx.sample("v", &normal(0.0, 1.0))?;
        let scale = v.exp(None);
        let _x = ctx.sample("x", &normal(0.0, scale))?;
        Ok(0.0)
    }
}

#[test]
fn test_execution_vs_compiled() {
    println!("\n=== Comparing Execution vs Compiled Modes ===\n");

    let model = HierarchicalModel;

    // Test values
    let v_val = 0.5f64;
    let x_val = 1.0f64;

    // 1. Execution mode - manually compute log prob
    println!("1. Manual calculation:");
    let log_p_v = (-0.5 * v_val).mul_add(v_val, -(0.5 * (2.0 * std::f64::consts::PI).ln()));
    let sigma = v_val.exp();
    let log_p_x = 0.5f64.mul_add(
        -(2.0 * std::f64::consts::PI).ln(),
        (-0.5 * (x_val / sigma)).mul_add(x_val / sigma, -sigma.ln()),
    );
    let manual_total = log_p_v + log_p_x;
    println!("   log p(v) = {log_p_v:.10}");
    println!("   log p(x|v) = {log_p_x:.10}");
    println!("   Total = {manual_total:.10}");

    // 2. Try to test execution mode directly (if we can mock the sampling)
    // This is tricky because we can't control what values are sampled
    // So we'll skip this for now

    // 3. Compiled mode
    println!("\n2. Compiled mode:");
    let trace = record_program_to_trace(&model).expect("Failed to trace");
    let config = ReverseModeConfig::default();
    let mut slice = ReverseModeAlgorithm::new(config);
    let compiled = slice.compile(trace).expect("Failed to compile");

    let (compiled_log_prob, gradients) = compiled.compute(&[v_val, x_val]);
    println!("   Total = {compiled_log_prob:.10}");
    println!("   Gradients: {gradients:?}");

    // Compare
    println!("\n3. Comparison:");
    let difference = compiled_log_prob - manual_total;
    println!("   Difference = {difference:.10}");

    if difference.abs() > 1e-8 {
        println!("   ❌ MISMATCH!");

        // Try to understand the pattern
        println!("\n   Analysis:");

        // Check if it could be related to log(sigma)
        println!("   Difference / log(sigma) = {:.10}", difference / sigma.ln());

        // Check if it could be exp(v) related
        println!("   Difference / exp(v) = {:.10}", difference / sigma);

        // Check if it matches any standard constant
        let log_2 = 2.0_f64.ln();
        let _log_e = 1.0_f64.exp().ln(); // Should be 1
        println!("   Difference / log(2) = {:.10}", difference / log_2);
        println!("   Difference / 1 = {difference:.10}");

        // Maybe it's related to the derivative of exp
        // d/dv[exp(v)] = exp(v), so gradient contribution might be involved
        println!("   exp(v) - 1 = {:.10}", sigma - 1.0);
        println!("   Difference / (exp(v) - 1) = {:.10}", difference / (sigma - 1.0));
    } else {
        println!("   ✓ Match!");
    }
}

#[test]
fn test_varying_scales() {
    println!("\n=== Testing Different Scale Values ===\n");

    let model = HierarchicalModel;
    let trace = record_program_to_trace(&model).expect("Failed to trace");
    let config = ReverseModeConfig::default();
    let mut slice = ReverseModeAlgorithm::new(config);
    let compiled = slice.compile(trace).expect("Failed to compile");

    // Test with different v values to see if pattern emerges
    let x_val = 1.0; // Keep x fixed
    let v_values: Vec<f64> = vec![0.0, 0.5, 1.0, -0.5];

    for v_val in v_values {
        let sigma = v_val.exp();

        // Manual calculation
        let log_p_v = (-0.5 * v_val).mul_add(v_val, -(0.5 * (2.0 * std::f64::consts::PI).ln()));
        let log_p_x = 0.5f64.mul_add(
            -(2.0 * std::f64::consts::PI).ln(),
            (-0.5 * (x_val / sigma)).mul_add(x_val / sigma, -sigma.ln()),
        );
        let manual = log_p_v + log_p_x;

        // Compiled
        let (compiled, _) = compiled.compute(&[v_val, x_val]);

        let diff = compiled - manual;

        println!("v={v_val:.1}, σ=exp(v)={sigma:.4}: diff = {diff:.10}");

        // See if diff/sigma or diff*sigma is constant
        if v_val != 0.0 {
            println!("  diff/σ = {:.10}, diff*σ = {:.10}", diff / sigma, diff * sigma);
        }
    }
}
