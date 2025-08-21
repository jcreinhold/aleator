//! Minimal test to isolate the hierarchical model bug

#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator::autodiff::GradientContext;
use aleator::autodiff::api::distributions::normal;
use aleator::autodiff::api::values::Value;
use aleator::autodiff::compiler::{DifferentiationAlgorithm, ReverseModeAlgorithm, ReverseModeConfig};
use aleator::nuts::integration::program_recorder::record_program_to_graph as record_program_to_trace;
use aleator_core::{ContextError, Program};

/// Most minimal hierarchical model possible
#[derive(Clone)]
struct MinimalHierarchical;

impl Program<GradientContext> for MinimalHierarchical {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        // v ~ N(0, 1)
        let v = ctx.sample("v", &normal(0.0, 1.0))?;

        // Create scale that depends on v
        // This is where the bug might be - when scale depends on a parameter
        let scale = if v.is_immediate() {
            // In execution mode, v is immediate, compute exp directly
            Value::immediate(v.as_f64().exp())
        } else {
            // In recording mode, v is a node, use exp operation
            v.exp(None)
        };

        // x ~ N(0, scale)
        let _x = ctx.sample("x", &normal(0.0, scale))?;

        Ok(0.0)
    }
}

#[test]
fn test_constant_vs_dependent_scale() {
    println!("\n=== Testing Constant vs Dependent Scale ===\n");

    // Test 1: Model with constant scale (should work)
    #[derive(Clone)]
    struct ConstantScale;

    impl Program<GradientContext> for ConstantScale {
        type Output = f64;

        fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
            let _v = ctx.sample("v", &normal(0.0, 1.0))?;
            let _x = ctx.sample("x", &normal(0.0, 1.6487))?; // exp(0.5) as constant
            Ok(0.0)
        }
    }

    let model1 = ConstantScale;
    let trace1 = record_program_to_trace(&model1).expect("Failed to trace");
    let config = ReverseModeConfig::default();
    let mut slice = ReverseModeAlgorithm::new(config);
    let compiled1 = slice.compile(trace1).expect("Failed to compile");

    let v = 0.5;
    let x = 1.0;
    let (log_prob1, _) = compiled1.compute(&[v, x]);

    // Expected for constant scale model
    let log_p_v = (-0.5_f64 * v).mul_add(v, -(0.5_f64 * (2.0 * std::f64::consts::PI).ln()));
    let sigma: f64 = 1.6487; // exp(0.5)
    let log_p_x = 0.5f64.mul_add(
        -(2.0 * std::f64::consts::PI).ln(),
        (-0.5_f64 * (x / sigma)).mul_add(x / sigma, -sigma.ln()),
    );
    let expected1 = log_p_v + log_p_x;

    println!("Constant scale model:");
    println!("  Computed: {log_prob1:.10}");
    println!("  Expected: {expected1:.10}");
    println!("  Difference: {:.10}", log_prob1 - expected1);

    // Test 2: Model with dependent scale (has bug)
    let model2 = MinimalHierarchical;
    let trace2 = record_program_to_trace(&model2).expect("Failed to trace");
    let config2 = ReverseModeConfig::default();
    let mut slice2 = ReverseModeAlgorithm::new(config2);
    let compiled2 = slice2.compile(trace2).expect("Failed to compile");

    let (log_prob2, _) = compiled2.compute(&[v, x]);

    // Expected is the same as above
    let sigma_dynamic = v.exp();
    let log_p_x_dynamic = 0.5f64.mul_add(
        -(2.0 * std::f64::consts::PI).ln(),
        (-0.5 * (x / sigma_dynamic)).mul_add(x / sigma_dynamic, -sigma_dynamic.ln()),
    );
    let expected2 = log_p_v + log_p_x_dynamic;

    println!("\nDependent scale model:");
    println!("  Computed: {log_prob2:.10}");
    println!("  Expected: {expected2:.10}");
    println!("  Difference: {:.10}", log_prob2 - expected2);

    // Compare the two
    println!("\nComparison:");
    println!("  Difference between models: {:.10}", log_prob2 - log_prob1);
    println!("  Both should be: {expected1:.10}");

    if (log_prob1 - expected1).abs() < 1e-10 {
        println!("  ✓ Constant scale model is correct");
    } else {
        println!("  ❌ Constant scale model has error");
    }

    if (log_prob2 - expected2).abs() < 1e-10 {
        println!("  ✓ Dependent scale model is correct");
    } else {
        println!("  ❌ Dependent scale model has error");
    }
}

#[test]
fn test_special_case_v_zero() {
    println!("\n=== Testing Special Case v=0 (scale=1) ===\n");

    let model = MinimalHierarchical;
    let trace = record_program_to_trace(&model).expect("Failed to trace");
    let config = ReverseModeConfig::default();
    let mut slice = ReverseModeAlgorithm::new(config);
    let compiled = slice.compile(trace).expect("Failed to compile");

    // When v=0, exp(v)=1, so this should be identical to two independent N(0,1)
    let v = 0.0;
    let x = 1.0;

    let (log_prob, _) = compiled.compute(&[v, x]);

    // Expected: two independent N(0,1)
    let log_p_v = (-0.5 * v).mul_add(v, -(0.5 * (2.0 * std::f64::consts::PI).ln()));
    let log_p_x = (-0.5 * x).mul_add(x, -(0.5 * (2.0 * std::f64::consts::PI).ln()));
    let expected = log_p_v + log_p_x;

    println!("With v=0 (so scale=exp(0)=1):");
    println!("  Computed: {log_prob:.10}");
    println!("  Expected: {expected:.10}");
    println!("  Difference: {:.10}", log_prob - expected);

    if (log_prob - expected).abs() < 1e-10 {
        println!("  ✓ Special case v=0 is correct!");
    } else {
        println!("  ❌ Even v=0 case has error");
    }
}
