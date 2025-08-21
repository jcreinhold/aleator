//! Phase 4a: Forward Pass JIT Compilation Tests
//!
//! These tests verify that the JIT compiler correctly generates code for the forward pass:
//! - Log PDFs are accumulated correctly for probabilistic models
//! - Direct outputs are returned for mathematical functions
//! - Constraint transforms are applied correctly
//! - Operations are executed in topological order

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator_autodiff::compiler::algorithms::reverse_mode::compile::JitCompiler;
use aleator_autodiff::compiler::shared::ir::{ComputationPattern, Constraint, GraphBuilder, OpType};
use aleator_autodiff::{GradientContext, api::Value, api::distributions::normal};
use aleator_core::{ContextError, Program};

#[test]
fn test_forward_pass_accumulates_log_pdfs() {
    // Create a simple probabilistic model
    #[derive(Clone)]
    struct SimpleModel;

    impl Program<GradientContext> for SimpleModel {
        type Output = ();

        fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
            // Two parameters with normal priors
            let a = ctx.sample("a", &normal(0.0, 1.0))?;
            let b = ctx.sample("b", &normal(0.0, 1.0))?;

            // Observation
            ctx.observe("obs", &normal(a + b, 1.0), 2.0)?;

            Ok(())
        }
    }

    // Record the model
    let model = SimpleModel;
    let mut ctx = GradientContext::new_recording();
    let builder_ptr = ctx.graph_builder_mut().unwrap() as *mut _;

    unsafe {
        Value::with_builder(&mut *builder_ptr, || {
            model.run(&mut ctx).unwrap();
        });
    }

    let graph = ctx.build_graph().unwrap();

    // Verify pattern is LogProbAccumulation
    match &graph.pattern {
        ComputationPattern::LogProbAccumulation { log_pdf_terms } => {
            assert!(!log_pdf_terms.is_empty(), "Should have log PDF terms");
        }
        ComputationPattern::DirectOutput { .. } => panic!("Expected LogProbAccumulation pattern"),
    }

    // Compile and execute forward pass
    let mut compiler = JitCompiler::new();
    let compiled = compiler.compile_graph(&graph).unwrap();

    // Test with specific parameter values
    let params = vec![1.0f64, 1.0]; // a=1, b=1

    let (log_prob, _gradients) = compiled.compute(&params);

    // Verify log probability is computed correctly
    // log P(a=1 | N(0,1)) + log P(b=1 | N(0,1)) + log P(obs=2 | N(a+b=2, 1))
    // Each normal log PDF: -0.5 * ((x-μ)/σ)^2 - 0.5*log(2π) - log(σ)
    let expected_log_prob = 0.5f64.mul_add(
        -(2.0f64 * std::f64::consts::PI).ln(),
        (0.5f64 * 0.0f64).mul_add(
            -0.0f64,
            0.5f64.mul_add(
                -(2.0f64 * std::f64::consts::PI).ln(),
                (0.5f64 * 1.0f64).mul_add(
                    -1.0f64,
                    (-0.5f64 * 1.0f64).mul_add(1.0f64, -(0.5f64 * (2.0f64 * std::f64::consts::PI).ln())) - 0.0f64,
                ),
            ) - 0.0f64,
        ),
    ) - 0.0f64; // obs (perfect match)

    assert!(
        (log_prob - expected_log_prob).abs() < 1e-10,
        "Log prob mismatch: got {log_prob}, expected {expected_log_prob}"
    );
}

#[test]
fn test_forward_pass_direct_output() {
    // Create a mathematical function graph
    let mut builder = GraphBuilder::new();

    let x = builder.add_parameter(0, Constraint::Unconstrained);
    let y = builder.add_parameter(1, Constraint::Unconstrained);

    // f(x, y) = x^2 + 2*y
    let x_squared = builder.add_operation(OpType::Mul, vec![x, x]);
    let two = builder.add_constant(2.0);
    let two_y = builder.add_operation(OpType::Mul, vec![two, y]);
    let result = builder.add_operation(OpType::Add, vec![x_squared, two_y]);

    builder.mark_as_direct_output(result);

    let graph = builder.build().unwrap();

    // Verify pattern is DirectOutput
    match &graph.pattern {
        ComputationPattern::DirectOutput { output_node } => {
            assert_eq!(*output_node, result);
        }
        ComputationPattern::LogProbAccumulation { .. } => panic!("Expected DirectOutput pattern"),
    }

    // Compile and execute
    let mut compiler = JitCompiler::new();
    let compiled = compiler.compile_graph(&graph).unwrap();

    // Test with x=3, y=4: f(3,4) = 9 + 8 = 17
    let params = vec![3.0, 4.0];

    let (output, _gradients) = compiled.compute(&params);
    assert!(
        (output - 17.0).abs() < 1e-10,
        "Output mismatch: got {output}, expected 17"
    );
}

#[test]
fn test_forward_pass_constraint_transforms() {
    let mut builder = GraphBuilder::new();

    // Parameters with different constraints
    let unconstrained = builder.add_parameter(0, Constraint::Unconstrained);
    let positive = builder.add_parameter(1, Constraint::Positive);
    let unit_interval = builder.add_parameter(2, Constraint::UnitInterval);

    // Use all parameters
    let sum1 = builder.add_operation(OpType::Add, vec![unconstrained, positive]);
    let result = builder.add_operation(OpType::Add, vec![sum1, unit_interval]);

    builder.mark_as_direct_output(result);

    let graph = builder.build().unwrap();

    // Compile
    let mut compiler = JitCompiler::new();
    let compiled = compiler.compile_graph(&graph).unwrap();

    // Test constraint transforms
    // Unconstrained: identity transform
    // Positive: exp transform
    // UnitInterval: sigmoid transform
    let params = vec![
        1.0f64, // unconstrained -> 1.0
        0.0,    // positive -> exp(0) = 1.0
        0.0,    // unit_interval -> sigmoid(0) = 0.5
    ];

    let (output, _gradients) = compiled.compute(&params);
    let expected = 1.0f64 + 1.0 + 0.5;

    assert!(
        (output - expected).abs() < 1e-10,
        "Constraint transform failed: got {output}, expected {expected}"
    );
}

#[test]
fn test_forward_pass_topological_order() {
    // Create a graph with complex dependencies
    let mut builder = GraphBuilder::new();

    let x = builder.add_parameter(0, Constraint::Unconstrained);
    let y = builder.add_parameter(1, Constraint::Unconstrained);

    // Build a diamond dependency pattern
    //     x    y
    //      \  /
    //       add
    //      /  \
    //    exp  neg
    //      \  /
    //       mul
    let sum = builder.add_operation(OpType::Add, vec![x, y]);
    let exp_sum = builder.add_operation(OpType::Exp, vec![sum]);
    let neg_sum = builder.add_operation(OpType::Neg, vec![sum]);
    let result = builder.add_operation(OpType::Mul, vec![exp_sum, neg_sum]);

    builder.mark_as_direct_output(result);

    let graph = builder.build().unwrap();

    // Compile and execute
    let mut compiler = JitCompiler::new();
    let compiled = compiler.compile_graph(&graph).unwrap();

    // Test with x=1, y=2
    // sum = 3
    // exp_sum = exp(3) ≈ 20.0855
    // neg_sum = -3
    // result = exp(3) * (-3) ≈ -60.2566
    let params = vec![1.0f64, 2.0];

    let (output, _gradients) = compiled.compute(&params);
    let expected = 3.0_f64.exp() * (-3.0);

    assert!(
        (output - expected).abs() < 1e-4,
        "Topological order failed: got {output}, expected {expected}"
    );
}

#[test]
fn test_forward_pass_with_constants() {
    let mut builder = GraphBuilder::new();

    let x = builder.add_parameter(0, Constraint::Unconstrained);
    let pi = builder.add_constant(std::f64::consts::PI);
    let two = builder.add_constant(2.0);

    // f(x) = 2 * sin(x + π)
    let x_plus_pi = builder.add_operation(OpType::Add, vec![x, pi]);
    let sin_val = builder.add_operation(OpType::Sin, vec![x_plus_pi]);
    let result = builder.add_operation(OpType::Mul, vec![two, sin_val]);

    builder.mark_as_direct_output(result);

    let graph = builder.build().unwrap();

    // Compile and execute
    let mut compiler = JitCompiler::new();
    let compiled = compiler.compile_graph(&graph).unwrap();

    // Test with x=0: 2 * sin(π) = 0
    let params = vec![0.0f64];

    let (output, _gradients) = compiled.compute(&params);
    assert!(output.abs() < 1e-10, "Expected 0, got {output}");

    // Test with x=π/2: 2 * sin(3π/2) = -2
    let params = vec![std::f64::consts::PI / 2.0];
    let (output, _gradients) = compiled.compute(&params);
    assert!((output + 2.0).abs() < 1e-4, "Expected -2, got {output}");
}

#[test]
fn test_forward_pass_hierarchical_model() {
    // Test a more complex hierarchical model
    #[derive(Clone)]
    struct HierarchicalModel;

    impl Program<GradientContext> for HierarchicalModel {
        type Output = ();

        fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
            // Hyperprior
            let tau = ctx.sample("tau", &aleator_autodiff::api::distributions::gamma(2.0, 2.0))?;

            // Prior conditional on hyperprior
            let std_mu = (Value::immediate(1.0) / tau).sqrt(None);
            let mu = ctx.sample("mu", &normal(0.0, std_mu))?;

            // Observations
            let std_obs = (Value::immediate(1.0) / tau).sqrt(None);
            ctx.observe("obs1", &normal(mu, std_obs), 1.0)?;
            ctx.observe("obs2", &normal(mu, std_obs), 1.2)?;

            Ok(())
        }
    }

    // Record model
    let model = HierarchicalModel;
    let mut ctx = GradientContext::new_recording();
    let builder_ptr = ctx.graph_builder_mut().unwrap() as *mut _;

    unsafe {
        Value::with_builder(&mut *builder_ptr, || {
            model.run(&mut ctx).unwrap();
        });
    }

    let graph = ctx.build_graph().unwrap();

    // Compile
    let mut compiler = JitCompiler::new();
    let compiled = compiler.compile_graph(&graph).unwrap();

    // Execute with specific values
    // tau = 1 (unconstrained space, will be exp-transformed)
    // mu = 0
    let params = vec![1.0f64, 0.0];

    let (log_prob, _gradients) = compiled.compute(&params);

    // Log probability should be finite and reasonable
    assert!(log_prob.is_finite(), "Log probability should be finite");
    assert!(log_prob < 0.0, "Log probability should be negative for typical values");
}

#[test]
fn test_forward_pass_empty_model() {
    // Edge case: model with no parameters
    let builder = GraphBuilder::new();
    let graph = builder.build().unwrap();

    // Should compile successfully
    let mut compiler = JitCompiler::new();
    let compiled = compiler.compile_graph(&graph).unwrap();

    // Execute with empty parameters
    let params = vec![];

    let (output, _gradients) = compiled.compute(&params);

    // Empty model should return 0
    assert!(output.abs() < 1e-10, "Empty model should return 0, got {output}");
}

#[test]
fn test_forward_pass_all_operations() {
    // Test that all supported operations work correctly
    let mut builder = GraphBuilder::new();

    let x = builder.add_parameter(0, Constraint::Unconstrained);
    let y = builder.add_parameter(1, Constraint::Unconstrained);

    // Test each operation type
    let add = builder.add_operation(OpType::Add, vec![x, y]);
    let sub = builder.add_operation(OpType::Sub, vec![x, y]);
    let mul = builder.add_operation(OpType::Mul, vec![x, y]);
    let div = builder.add_operation(OpType::Div, vec![x, y]);
    let neg = builder.add_operation(OpType::Neg, vec![x]);
    let exp = builder.add_operation(OpType::Exp, vec![x]);
    let log = builder.add_operation(OpType::Log, vec![exp]); // log(exp(x)) = x
    let sqrt = builder.add_operation(OpType::Sqrt, vec![mul]); // sqrt(x*y)
    let abs = builder.add_operation(OpType::Abs, vec![neg]); // abs(-x) = |x|

    // Combine results
    let sum1 = builder.add_operation(OpType::Add, vec![add, sub]);
    let sum2 = builder.add_operation(OpType::Add, vec![div, log]);
    let sum3 = builder.add_operation(OpType::Add, vec![sqrt, abs]);
    let sum4 = builder.add_operation(OpType::Add, vec![sum1, sum2]);
    let result = builder.add_operation(OpType::Add, vec![sum4, sum3]);

    builder.mark_as_direct_output(result);

    let graph = builder.build().unwrap();

    // Compile and execute
    let mut compiler = JitCompiler::new();
    let compiled = compiler.compile_graph(&graph).unwrap();

    // Test with x=2, y=3
    let params = vec![2.0f64, 3.0];

    let (output, _gradients) = compiled.compute(&params);

    // Calculate expected value
    let x_val: f64 = 2.0;
    let y_val: f64 = 3.0;
    let add_val = x_val + y_val; // 5
    let sub_val = x_val - y_val; // -1
    let mul_val = x_val * y_val; // 6
    let div_val = x_val / y_val; // 0.666...
    let log_val = x_val; // log(exp(x)) = x = 2
    let sqrt_val = mul_val.sqrt(); // sqrt(6) ≈ 2.449
    let abs_val = x_val.abs(); // abs(-2) = 2

    let expected = add_val + sub_val + div_val + log_val + sqrt_val + abs_val;

    assert!(
        (output - expected).abs() < 1e-8,
        "Operations test failed: got {output}, expected {expected}"
    );
}
