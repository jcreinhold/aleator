//! Integration tests for forward-mode automatic differentiation.

use aleator_autodiff::infrastructure::ir::{Constraint, GraphBuilder, OpType};
use std::sync::Arc;

/// Test basic forward-mode operations with elementary functions.
#[test]
fn test_forward_mode_elementary_ops() {
    // Test exp(x)
    let mut builder = GraphBuilder::new();
    let x = builder.add_parameter(0, Constraint::Unconstrained);
    let y = builder.add_operation(OpType::Exp, vec![x]);
    builder.mark_as_direct_output(y);
    let graph = Arc::new(builder.build().unwrap());

    // Verify graph structure
    assert_eq!(graph.num_parameters, 1);

    // TODO: Once forward-mode compilation is exposed in public API,
    // add actual gradient computation tests here
}

/// Test forward-mode with trigonometric functions.
#[test]
fn test_forward_mode_trig_functions() {
    let mut builder = GraphBuilder::new();
    let x = builder.add_parameter(0, Constraint::Unconstrained);

    // sin(x) + cos(x)
    let sin_x = builder.add_operation(OpType::Sin, vec![x]);
    let cos_x = builder.add_operation(OpType::Cos, vec![x]);
    let result = builder.add_operation(OpType::Add, vec![sin_x, cos_x]);
    builder.mark_as_direct_output(result);

    let graph = Arc::new(builder.build().unwrap());
    assert_eq!(graph.num_parameters, 1);

    // Expected derivative: cos(x) - sin(x)
    // TODO: Test actual gradient computation
}

/// Test forward-mode with composite functions.
#[test]
fn test_forward_mode_composite() {
    let mut builder = GraphBuilder::new();
    let x = builder.add_parameter(0, Constraint::Unconstrained);
    let y = builder.add_parameter(1, Constraint::Unconstrained);

    // f(x, y) = x^2 + y^2
    let x_sq = builder.add_operation(OpType::Mul, vec![x, x]);
    let y_sq = builder.add_operation(OpType::Mul, vec![y, y]);
    let sum = builder.add_operation(OpType::Add, vec![x_sq, y_sq]);
    builder.mark_as_direct_output(sum);

    let graph = Arc::new(builder.build().unwrap());
    assert_eq!(graph.num_parameters, 2);

    // Expected gradients: [2x, 2y]
    // TODO: Test Jacobian computation
}

/// Test forward-mode with constrained parameters.
#[test]
fn test_forward_mode_constraints() {
    let mut builder = GraphBuilder::new();

    // Positive constraint
    let x = builder.add_parameter(0, Constraint::Positive);
    let log_x = builder.add_operation(OpType::Log, vec![x]);
    builder.mark_as_direct_output(log_x);

    let graph = Arc::new(builder.build().unwrap());
    assert_eq!(graph.num_parameters, 1);

    // With positive constraint: x = exp(u), so d(log(x))/du = d(log(exp(u)))/du = 1
    // TODO: Test gradient with constraint transformation
}

/// Test forward-mode with distribution operations.
#[test]
fn test_forward_mode_distributions() {
    let mut builder = GraphBuilder::new();

    // Normal distribution log PDF
    let x = builder.add_parameter(0, Constraint::Unconstrained);
    let mean = builder.add_constant(0.0);
    let std = builder.add_constant(1.0);
    let log_pdf = builder.add_operation(OpType::NormalLogPdf, vec![x, mean, std]);
    builder.mark_as_log_pdf_term(log_pdf);

    let graph = Arc::new(builder.build().unwrap());
    assert_eq!(graph.num_parameters, 1);

    // Expected gradient: -x (for standard normal)
    // TODO: Test gradient computation for distributions
}

/// Test forward-mode with multiple outputs (for Jacobian).
#[test]
fn test_forward_mode_jacobian() {
    let mut builder = GraphBuilder::new();
    let x = builder.add_parameter(0, Constraint::Unconstrained);
    let y = builder.add_parameter(1, Constraint::Unconstrained);

    // Multiple outputs: [x+y, x*y, x^2]
    let sum = builder.add_operation(OpType::Add, vec![x, y]);
    let _prod = builder.add_operation(OpType::Mul, vec![x, y]);
    let _x_sq = builder.add_operation(OpType::Mul, vec![x, x]);

    // For testing, we'll use the sum as the main output
    builder.mark_as_direct_output(sum);

    let graph = Arc::new(builder.build().unwrap());
    assert_eq!(graph.num_parameters, 2);

    // Jacobian would be:
    // [ 1,  1 ]  for x+y
    // [ y,  x ]  for x*y
    // [ 2x, 0 ]  for x^2
    // TODO: Test full Jacobian computation
}

/// Test forward-mode with special functions.
#[test]
fn test_forward_mode_special_functions() {
    let mut builder = GraphBuilder::new();
    let x = builder.add_parameter(0, Constraint::Positive);

    // LogGamma function
    let log_gamma = builder.add_operation(OpType::LogGamma, vec![x]);
    builder.mark_as_direct_output(log_gamma);

    let graph = Arc::new(builder.build().unwrap());
    assert_eq!(graph.num_parameters, 1);

    // Derivative of log_gamma is digamma (psi function)
    // TODO: Test gradient computation
}

/// Test forward-mode with discrete distributions.
#[test]
fn test_forward_mode_discrete_distributions() {
    let mut builder = GraphBuilder::new();

    // Bernoulli log PMF
    let x = builder.add_constant(1.0); // outcome
    let p = builder.add_parameter(0, Constraint::UnitInterval);
    let log_pmf = builder.add_operation(OpType::BernoulliLogPmf, vec![x, p]);
    builder.mark_as_log_pdf_term(log_pmf);

    let graph = Arc::new(builder.build().unwrap());
    assert_eq!(graph.num_parameters, 1);

    // For x=1: d(log(p))/dp = 1/p (in unconstrained space with sigmoid transform)
    // TODO: Test gradient computation
}

/// Test forward-mode with min/max operations.
#[test]
fn test_forward_mode_minmax() {
    let mut builder = GraphBuilder::new();
    let x = builder.add_parameter(0, Constraint::Unconstrained);
    let y = builder.add_parameter(1, Constraint::Unconstrained);

    // max(x, y)
    let max_val = builder.add_operation(OpType::Max, vec![x, y]);
    builder.mark_as_direct_output(max_val);

    let graph = Arc::new(builder.build().unwrap());
    assert_eq!(graph.num_parameters, 2);

    // Derivative: [1, 0] if x > y, [0, 1] if y > x
    // TODO: Test gradient computation
}

/// Test forward-mode performance characteristics.
#[test]
#[ignore] // Performance test - run with --ignored
fn test_forward_mode_performance() {
    // Create a graph with many parameters
    let mut builder = GraphBuilder::new();
    let num_params = 100;

    let mut params = Vec::new();
    for i in 0..num_params {
        params.push(builder.add_parameter(i, Constraint::Unconstrained));
    }

    // Sum all parameters
    let mut sum = params[0];
    for &p in &params[1..] {
        sum = builder.add_operation(OpType::Add, vec![sum, p]);
    }
    builder.mark_as_direct_output(sum);

    let graph = Arc::new(builder.build().unwrap());
    assert_eq!(graph.num_parameters, num_params);

    // TODO: Benchmark forward-mode vs reverse-mode for this case
    // Forward mode should be slower here (many parameters, one output)
}
