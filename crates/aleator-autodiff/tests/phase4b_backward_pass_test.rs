//! Phase 4b: Backward Pass JIT Compilation Tests
//!
//! These tests verify that the JIT compiler correctly generates code for gradient computation:
//! - Gradients are computed correctly via reverse-mode autodiff
//! - Chain rule is applied correctly for composite functions
//! - Constraint transform Jacobians are included in gradients
//! - Log PDF gradients are accumulated correctly

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator_autodiff::compiler::algorithms::reverse_mode::compile::JitCompiler;
use aleator_autodiff::compiler::shared::ir::{Constraint, GraphBuilder, OpType};
use aleator_autodiff::{GradientContext, api::Value, api::distributions::normal};
use aleator_core::{ContextError, Program};

#[test]
fn test_backward_pass_simple_gradient() {
    // Test gradient of f(x) = x^2 at x=3
    // df/dx = 2x = 6
    let mut builder = GraphBuilder::new();

    let x = builder.add_parameter(0, Constraint::Unconstrained);
    let x_squared = builder.add_operation(OpType::Mul, vec![x, x]);

    builder.mark_as_direct_output(x_squared);

    let graph = builder.build().unwrap();

    // Compile and compute gradient
    let mut compiler = JitCompiler::new();
    let compiled = compiler.compile_graph(&graph).unwrap();

    let params = vec![3.0];
    let (output, gradients) = compiled.compute(&params);

    assert!((output - 9.0).abs() < 1e-10, "f(3) = 9");
    assert!((gradients[0] - 6.0).abs() < 1e-10, "df/dx at x=3 should be 6");
}

#[test]
fn test_backward_pass_chain_rule() {
    // Test gradient of f(x) = sin(x^2) at x=π/2
    // df/dx = cos(x^2) * 2x
    let mut builder = GraphBuilder::new();

    let x = builder.add_parameter(0, Constraint::Unconstrained);
    let x_squared = builder.add_operation(OpType::Mul, vec![x, x]);
    let sin_x_squared = builder.add_operation(OpType::Sin, vec![x_squared]);

    builder.mark_as_direct_output(sin_x_squared);

    let graph = builder.build().unwrap();

    // Compile and compute gradient
    let mut compiler = JitCompiler::new();
    let compiled = compiler.compile_graph(&graph).unwrap();

    let x_val = std::f64::consts::PI / 2.0;
    let params = vec![x_val];
    let (output, gradients) = compiled.compute(&params);

    // Verify output
    let x_squared_val = x_val * x_val;
    let expected_output = x_squared_val.sin();
    assert!(
        (output - expected_output).abs() < 1e-6,
        "f(π/2) = sin((π/2)^2) = {expected_output}"
    );

    // Verify gradient
    let expected_grad = x_squared_val.cos() * 2.0 * x_val;
    assert!(
        (gradients[0] - expected_grad).abs() < 1e-6,
        "df/dx at x=π/2 should be {expected_grad}"
    );
}

#[test]
fn test_backward_pass_multiple_parameters() {
    // Test gradient of f(x, y) = x*y + x^2
    // ∂f/∂x = y + 2x
    // ∂f/∂y = x
    let mut builder = GraphBuilder::new();

    let x = builder.add_parameter(0, Constraint::Unconstrained);
    let y = builder.add_parameter(1, Constraint::Unconstrained);

    let xy = builder.add_operation(OpType::Mul, vec![x, y]);
    let x_squared = builder.add_operation(OpType::Mul, vec![x, x]);
    let result = builder.add_operation(OpType::Add, vec![xy, x_squared]);

    builder.mark_as_direct_output(result);

    let graph = builder.build().unwrap();

    // Compile
    let mut compiler = JitCompiler::new();
    let compiled = compiler.compile_graph(&graph).unwrap();

    // Test at x=2, y=3
    let params = vec![2.0, 3.0];
    let (output, gradients) = compiled.compute(&params);

    // f(2,3) = 2*3 + 2^2 = 6 + 4 = 10
    assert!((output - 10.0).abs() < 1e-10, "f(2,3) = 10");

    // ∂f/∂x = 3 + 2*2 = 7
    assert!((gradients[0] - 7.0).abs() < 1e-10, "∂f/∂x at (2,3) = 7");

    // ∂f/∂y = 2
    assert!((gradients[1] - 2.0).abs() < 1e-10, "∂f/∂y at (2,3) = 2");
}

#[test]
fn test_backward_pass_constraint_jacobian() {
    // Test that constraint transforms include Jacobian in gradient
    // For positive constraint: transform is exp(x), Jacobian is exp(x)
    // So gradient should be multiplied by exp(x)

    let mut builder = GraphBuilder::new();

    let x = builder.add_parameter(0, Constraint::Positive);

    // Simple identity function - gradient should be 1 * Jacobian
    builder.mark_as_direct_output(x);

    let graph = builder.build().unwrap();

    // Compile
    let mut compiler = JitCompiler::new();
    let compiled = compiler.compile_graph(&graph).unwrap();

    // Test at unconstrained value 0 -> constrained value exp(0) = 1
    let params = vec![0.0];
    let (output, gradients) = compiled.compute(&params);

    // Output should be exp(0) = 1
    assert!((output - 1.0).abs() < 1e-10, "exp(0) = 1");

    // Gradient should be 1 * exp(0) = 1 (chain rule with Jacobian)
    assert!((gradients[0] - 1.0).abs() < 1e-10, "Gradient with Jacobian should be 1");

    // Test at unconstrained value 1 -> constrained value exp(1) ≈ 2.718
    let params = vec![1.0];
    let (output, gradients) = compiled.compute(&params);

    // Output should be exp(1)
    let exp_1 = 1.0_f64.exp();
    assert!((output - exp_1).abs() < 1e-10, "exp(1) = {exp_1}");

    // Gradient should be 1 * exp(1) (Jacobian)
    assert!(
        (gradients[0] - exp_1).abs() < 1e-10,
        "Gradient with Jacobian should be exp(1) = {exp_1}"
    );
}

#[test]
fn test_backward_pass_log_pdf_accumulation() {
    // Test gradient computation for probabilistic model
    #[derive(Clone)]
    struct SimpleModel;

    impl Program<GradientContext> for SimpleModel {
        type Output = ();

        fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
            // Single parameter with normal prior
            let mu = ctx.sample("mu", &normal(0.0, 1.0))?;

            // Observation
            ctx.observe("obs", &normal(mu, 1.0), 1.0)?;

            Ok(())
        }
    }

    // Record model
    let model = SimpleModel;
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

    // Test gradient at mu=0.5
    let params = vec![0.5];
    let (log_prob, gradients) = compiled.compute(&params);

    // Log probability computation:
    // Prior: -0.5 * (0.5)^2 - 0.5*log(2π) = -0.125 - 0.9189...
    // Likelihood: -0.5 * (1-0.5)^2 - 0.5*log(2π) = -0.125 - 0.9189...
    let expected_log_prob = 0.5f64.mul_add(
        -(2.0 * std::f64::consts::PI).ln(),
        0.5f64.mul_add(
            -0.25,
            (-0.5f64).mul_add(0.25, -(0.5 * (2.0 * std::f64::consts::PI).ln())),
        ),
    );

    assert!(
        (log_prob - expected_log_prob).abs() < 1e-10,
        "Log prob mismatch: got {log_prob}, expected {expected_log_prob}"
    );

    // Gradient computation:
    // ∂log P(mu)/∂mu = -mu (from prior) + (obs - mu) (from likelihood)
    // = -0.5 + (1.0 - 0.5) = -0.5 + 0.5 = 0
    assert!(
        gradients[0].abs() < 1e-10,
        "Gradient should be 0 at mu=0.5, got {}",
        gradients[0]
    );

    // Test at different point to verify non-zero gradient
    let params = vec![0.0];
    let (_log_prob, gradients) = compiled.compute(&params);

    // At mu=0: gradient = -0 + (1-0) = 1
    assert!(
        (gradients[0] - 1.0).abs() < 1e-10,
        "Gradient at mu=0 should be 1, got {}",
        gradients[0]
    );
}

#[test]
fn test_backward_pass_division_gradient() {
    // Test gradient of f(x, y) = x / y
    // ∂f/∂x = 1/y
    // ∂f/∂y = -x/y^2
    let mut builder = GraphBuilder::new();

    let x = builder.add_parameter(0, Constraint::Unconstrained);
    let y = builder.add_parameter(1, Constraint::Unconstrained);

    let quotient = builder.add_operation(OpType::Div, vec![x, y]);

    builder.mark_as_direct_output(quotient);

    let graph = builder.build().unwrap();

    // Compile
    let mut compiler = JitCompiler::new();
    let compiled = compiler.compile_graph(&graph).unwrap();

    // Test at x=6, y=3
    let params = vec![6.0, 3.0];
    let (output, gradients) = compiled.compute(&params);

    // f(6,3) = 6/3 = 2
    assert!((output - 2.0).abs() < 1e-10, "6/3 = 2");

    // ∂f/∂x = 1/3 ≈ 0.333...
    assert!(
        (gradients[0] - 1.0 / 3.0).abs() < 1e-10,
        "∂f/∂x = 1/3, got {}",
        gradients[0]
    );

    // ∂f/∂y = -6/9 = -2/3 ≈ -0.666...
    assert!(
        (gradients[1] + 2.0 / 3.0).abs() < 1e-10,
        "∂f/∂y = -2/3, got {}",
        gradients[1]
    );
}

#[test]
fn test_backward_pass_exp_log_gradient() {
    // Test gradient of composite exp and log functions
    // f(x) = exp(log(x)) = x (identity)
    // df/dx = 1
    let mut builder = GraphBuilder::new();

    let x = builder.add_parameter(0, Constraint::Unconstrained);
    let log_x = builder.add_operation(OpType::Log, vec![x]);
    let exp_log_x = builder.add_operation(OpType::Exp, vec![log_x]);

    builder.mark_as_direct_output(exp_log_x);

    let graph = builder.build().unwrap();

    // Compile
    let mut compiler = JitCompiler::new();
    let compiled = compiler.compile_graph(&graph).unwrap();

    // Test at x=2
    let params = vec![2.0];
    let (output, gradients) = compiled.compute(&params);

    // exp(log(2)) = 2
    assert!((output - 2.0).abs() < 1e-10, "exp(log(2)) = 2");

    // Gradient should be 1 (identity function)
    assert!(
        (gradients[0] - 1.0).abs() < 1e-10,
        "d(exp(log(x)))/dx = 1, got {}",
        gradients[0]
    );
}

#[test]
fn test_backward_pass_hierarchical_model_gradients() {
    // Test gradient computation for hierarchical model
    #[derive(Clone)]
    struct HierarchicalModel;

    impl Program<GradientContext> for HierarchicalModel {
        type Output = ();

        fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
            // Hyperprior on precision
            let tau = ctx.sample("tau", &aleator_autodiff::api::distributions::gamma(2.0, 2.0))?;

            // Prior conditional on hyperprior
            let std_mu = (Value::immediate(1.0) / tau).sqrt(None);
            let mu = ctx.sample("mu", &normal(0.0, std_mu))?;

            // Single observation for simpler gradient check
            let std_obs = (Value::immediate(1.0) / tau).sqrt(None);
            ctx.observe("obs", &normal(mu, std_obs), 1.0)?;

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

    // Test gradients
    // tau=0 (unconstrained) -> exp(0)=1 (constrained)
    // mu=0
    let params = vec![0.0, 0.0];
    let (_log_prob, gradients) = compiled.compute(&params);

    // Gradients should be finite
    assert!(gradients[0].is_finite(), "tau gradient should be finite");
    assert!(gradients[1].is_finite(), "mu gradient should be finite");

    // With tau=1 and mu=0, observation at 1.0:
    // mu gradient should push mu toward observation
    assert!(
        gradients[1] > 0.0,
        "mu gradient should be positive (pushing toward obs=1), got {}",
        gradients[1]
    );
}

#[test]
fn test_backward_pass_zero_gradient_paths() {
    // Test that gradients correctly handle paths that don't depend on parameters
    let mut builder = GraphBuilder::new();

    let x = builder.add_parameter(0, Constraint::Unconstrained);
    let _y = builder.add_parameter(1, Constraint::Unconstrained);

    // Result only depends on x, not y
    let two = builder.add_constant(2.0);
    let two_x = builder.add_operation(OpType::Mul, vec![two, x]);

    builder.mark_as_direct_output(two_x);

    let graph = builder.build().unwrap();

    // Compile
    let mut compiler = JitCompiler::new();
    let compiled = compiler.compile_graph(&graph).unwrap();

    let params = vec![3.0, 5.0];
    let (output, gradients) = compiled.compute(&params);

    // f(x,y) = 2*x = 6
    assert!((output - 6.0).abs() < 1e-10, "2*3 = 6");

    // ∂f/∂x = 2
    assert!((gradients[0] - 2.0).abs() < 1e-10, "∂f/∂x = 2");

    // ∂f/∂y = 0 (y doesn't affect output)
    assert!(gradients[1].abs() < 1e-10, "∂f/∂y = 0");
}
