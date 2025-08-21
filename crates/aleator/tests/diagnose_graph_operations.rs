//! Diagnose what operations are generated in the computation graph

#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator::autodiff::GradientContext;
use aleator::autodiff::api::distributions::normal;
use aleator::autodiff::compiler::{DifferentiationAlgorithm, ReverseModeAlgorithm, ReverseModeConfig};
use aleator::nuts::integration::program_recorder::record_program_to_graph as record_program_to_trace;
use aleator_core::{ContextError, Program};

/// Minimal model: just v ~ N(0,1)
#[derive(Clone)]
struct SingleParam;

impl Program<GradientContext> for SingleParam {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        let _v = ctx.sample("v", &normal(0.0, 1.0))?;
        Ok(0.0)
    }
}

/// Hierarchical: v ~ N(0,1), x ~ N(0, exp(v))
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
fn diagnose_single_param() {
    println!("\n=== Single Parameter Model ===\n");

    let model = SingleParam;
    let graph = record_program_to_trace(&model).expect("Failed to trace");

    println!("Graph has {} parameters", graph.num_parameters);

    // Now compile and test
    let config = ReverseModeConfig::default();
    let mut slice = ReverseModeAlgorithm::new(config);
    let compiled = slice.compile(graph).expect("Failed to compile");

    let v = 0.5;
    let (log_prob, _) = compiled.compute(&[v]);

    // Expected: just log p(v) under N(0,1)
    let expected = (-0.5 * v).mul_add(v, -(0.5 * (2.0 * std::f64::consts::PI).ln()));

    println!("\nLog probability check:");
    println!("  v = {v}");
    println!("  Computed: {log_prob:.10}");
    println!("  Expected: {expected:.10}");
    println!("  Difference: {:.10}", log_prob - expected);

    if (log_prob - expected).abs() > 1e-10 {
        println!("  ❌ MISMATCH!");
    } else {
        println!("  ✓ Correct!");
    }
}

#[test]
fn diagnose_hierarchical() {
    println!("\n=== Hierarchical Model ===\n");

    let model = HierarchicalModel;
    let graph = record_program_to_trace(&model).expect("Failed to trace");

    println!("Graph has {} parameters", graph.num_parameters);

    // Compile and test
    let config = ReverseModeConfig::default();
    let mut slice = ReverseModeAlgorithm::new(config);
    let compiled = slice.compile(graph).expect("Failed to compile");

    let v = 0.5;
    let x = 1.0;
    let (log_prob, _) = compiled.compute(&[v, x]);

    // Expected
    let log_p_v = (-0.5 * v).mul_add(v, -(0.5 * (2.0 * std::f64::consts::PI).ln()));
    let sigma = v.exp();
    let log_p_x = 0.5f64.mul_add(
        -(2.0 * std::f64::consts::PI).ln(),
        (-0.5 * (x / sigma)).mul_add(x / sigma, -sigma.ln()),
    );
    let expected = log_p_v + log_p_x;

    println!("\nLog probability check:");
    println!("  v={v}, x={x}");
    println!("  Computed: {log_prob:.10}");
    println!("  Expected: {expected:.10}");
    println!("  Difference: {:.10}", log_prob - expected);

    if (log_prob - expected).abs() > 1e-10 {
        println!("  ❌ MISMATCH!");

        // Try to understand the difference
        let const_offset = log_prob - expected;
        println!("\n  Analyzing constant offset:");
        println!("    Offset = {const_offset:.10}");
        println!(
            "    Offset / -0.5*ln(2π) = {:.10}",
            const_offset / (-0.5 * (2.0 * std::f64::consts::PI).ln())
        );
    } else {
        println!("  ✓ Correct!");
    }
}
