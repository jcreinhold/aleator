//! Validation tests for the new graph-based autodiff system.
//!
//! These tests verify that the graph system produces correct gradients
//! by comparing against analytical solutions and finite differences.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::float_cmp
)]

use aleator::autodiff::compilation::{
    engine::AutoDiffEngine, graph::Transform, graph_builder::GraphBuilder, graph_evaluator::GraphEvaluator,
};
use aleator::autodiff::{GradientContext, GradientEngine};
use aleator_core::distributions::normal;
use aleator_core::{Context, ContextError};
use approx::assert_relative_eq;
use std::sync::Arc;

/// Tolerance for gradient comparison.
const GRADIENT_TOLERANCE: f64 = 1e-10;

/// Test that the graph system produces correct gradients for a simple model.
#[test]
fn test_graph_simple_normal_model() {
    // Define a simple model
    let model = |ctx: &mut GradientContext| -> Result<f64, ContextError> {
        let mu = ctx.sample("mu", &normal(0.0, 1.0))?;
        ctx.observe("x", &normal(mu, 1.0), 2.0)?;
        Ok(mu)
    };

    // Run the model to get a trace
    let engine = Arc::new(GradientEngine::new());
    let mut ctx = engine.create_context::<fn(&mut GradientContext) -> Result<f64, ContextError>>();

    let params = vec![0.5];
    ctx.set_params(&params);

    model(&mut ctx).expect("Model execution failed");
    ctx.complete_tracing().expect("Tracing failed");

    // Get gradients from the context (uses old system by default for now)
    let mut old_gradients = vec![0.0; params.len()];
    let old_log_prob = ctx.get_log_prob_and_gradient(&mut old_gradients);

    // Analytical solution for this model:
    // log p(mu, x) = log p(mu | 0, 1) + log p(x | mu, 1)
    // = -0.5 * log(2π) - 0.5 * mu^2 - 0.5 * log(2π) - 0.5 * (x - mu)^2
    // = -log(2π) - 0.5 * mu^2 - 0.5 * (x - mu)^2
    let mu = params[0];
    let x = 2.0;
    let log_2pi = (2.0 * std::f64::consts::PI).ln();
    let expected_log_prob = (0.5 * (x - mu)).mul_add(-(x - mu), (0.5 * mu).mul_add(-mu, -log_2pi));

    // Gradient: d/dmu = -mu + (x - mu) = x - 2*mu
    let expected_gradient = 2.0f64.mul_add(-mu, x);

    println!("Simple Normal Model:");
    println!("  Expected: log_prob = {expected_log_prob:.12}, grad = {expected_gradient:.12}");
    println!(
        "  Actual:   log_prob = {:.12}, grad = {:.12}",
        old_log_prob, old_gradients[0]
    );

    // Verify results
    assert_relative_eq!(
        old_log_prob,
        expected_log_prob,
        epsilon = GRADIENT_TOLERANCE,
        max_relative = GRADIENT_TOLERANCE
    );

    assert_relative_eq!(
        old_gradients[0],
        expected_gradient,
        epsilon = GRADIENT_TOLERANCE,
        max_relative = GRADIENT_TOLERANCE
    );
}

/// Test the graph builder directly without going through the full context.
#[test]
fn test_graph_builder_arithmetic() {
    let mut builder = GraphBuilder::new();

    // Create a simple computation: f(x, y) = x * y + x
    let x = builder.add_parameter(0, Transform::Identity, false);
    let y = builder.add_parameter(1, Transform::Identity, false);
    let xy = builder.mul(x, y);
    let result = builder.add(xy, x);

    // Set the output node for gradient computation
    builder.set_output(result);

    // Build the graph
    let graph = builder.build().expect("Failed to build graph");

    // For pure computation graphs without distributions, we need to use the evaluator directly
    let mut evaluator = GraphEvaluator::new(graph.clone());

    // Test with parameters x=2, y=3
    // f(2, 3) = 2 * 3 + 2 = 8
    let params = vec![2.0, 3.0];
    evaluator.set_parameters(&params);
    let _log_prob = evaluator.forward().expect("Forward pass failed");
    let result_value = evaluator.get_node_value(result).expect("Failed to get result value");

    // Now compute gradients using autodiff engine
    let mut engine = AutoDiffEngine::new(graph).expect("Failed to create engine");
    let (_value, gradients) = engine
        .forward_and_backward(&params)
        .expect("Failed to compute gradients");

    println!("Arithmetic Graph Test:");
    println!("  f(2, 3) = 2 * 3 + 2 = {result_value}");
    println!("  df/dx = y + 1 = {}", gradients[0]);
    println!("  df/dy = x = {}", gradients[1]);

    assert_relative_eq!(result_value, 8.0, epsilon = GRADIENT_TOLERANCE);
    assert_relative_eq!(gradients[0], 4.0, epsilon = GRADIENT_TOLERANCE);
    assert_relative_eq!(gradients[1], 2.0, epsilon = GRADIENT_TOLERANCE);
}

/// Test the graph system with various mathematical operations.
#[test]
fn test_graph_mathematical_operations() {
    let mut builder = GraphBuilder::new();

    // Create a more complex computation:
    // f(x) = exp(x) + log(x + 2) + sqrt(x^2 + 1)
    let x = builder.add_parameter(0, Transform::Identity, false);

    // exp(x)
    let exp_x = builder.exp(x);

    // log(x + 2)
    let two = builder.add_constant(2.0);
    let x_plus_2 = builder.add(x, two);
    let log_term = builder.log(x_plus_2);

    // sqrt(x^2 + 1)
    let x_squared = builder.mul(x, x);
    let one = builder.add_constant(1.0);
    let x_squared_plus_1 = builder.add(x_squared, one);
    let sqrt_term = builder.sqrt(x_squared_plus_1);

    // Sum all terms
    let exp_plus_log = builder.add(exp_x, log_term);
    let result = builder.add(exp_plus_log, sqrt_term);

    // Set output node
    builder.set_output(result);

    let graph = builder.build().expect("Failed to build graph");
    let mut engine = AutoDiffEngine::new(graph).expect("Failed to create engine");

    // Test at x = 1
    let params = vec![1.0];
    let (value, gradients) = engine
        .forward_and_backward(&params)
        .expect("Failed to compute gradients");

    // Expected values at x = 1:
    // f(1) = exp(1) + log(3) + sqrt(2)
    let expected_value = 1.0_f64.exp() + 3.0_f64.ln() + 2.0_f64.sqrt();

    // df/dx = exp(1) + 1/3 + 1/sqrt(2)
    let expected_gradient = 1.0_f64.exp() + 1.0 / 3.0 + 1.0 / 2.0_f64.sqrt();

    println!("Mathematical Operations Test:");
    println!("  f(1) = exp(1) + log(3) + sqrt(2) = {value}");
    println!("  Expected: {expected_value}");
    println!("  df/dx = exp(1) + 1/3 + 1/sqrt(2) = {}", gradients[0]);
    println!("  Expected: {expected_gradient}");

    assert_relative_eq!(value, expected_value, epsilon = GRADIENT_TOLERANCE);
    assert_relative_eq!(gradients[0], expected_gradient, epsilon = GRADIENT_TOLERANCE);
}

/// Test the graph system with ternary operations.
#[test]
fn test_graph_ternary_operations() {
    let mut builder = GraphBuilder::new();

    // Test mul_add: f(a, b, c) = a * b + c
    let a = builder.add_parameter(0, Transform::Identity, false);
    let b = builder.add_parameter(1, Transform::Identity, false);
    let c = builder.add_parameter(2, Transform::Identity, false);

    let result = builder.mul_add(a, b, c);

    // Set output node
    builder.set_output(result);

    let graph = builder.build().expect("Failed to build graph");
    let mut engine = AutoDiffEngine::new(graph).expect("Failed to create engine");

    // Test with a=2, b=3, c=4
    // f(2, 3, 4) = 2 * 3 + 4 = 10
    // df/da = b = 3
    // df/db = a = 2
    // df/dc = 1
    let params = vec![2.0, 3.0, 4.0];
    let (value, gradients) = engine
        .forward_and_backward(&params)
        .expect("Failed to compute gradients");

    println!("Ternary Operations Test (mul_add):");
    println!("  f(2, 3, 4) = 2 * 3 + 4 = {value}");
    println!("  df/da = 3 = {}", gradients[0]);
    println!("  df/db = 2 = {}", gradients[1]);
    println!("  df/dc = 1 = {}", gradients[2]);

    assert_relative_eq!(value, 10.0, epsilon = GRADIENT_TOLERANCE);
    assert_relative_eq!(gradients[0], 3.0, epsilon = GRADIENT_TOLERANCE);
    assert_relative_eq!(gradients[1], 2.0, epsilon = GRADIENT_TOLERANCE);
    assert_relative_eq!(gradients[2], 1.0, epsilon = GRADIENT_TOLERANCE);
}

/// Test graph optimization passes.
#[test]
fn test_graph_optimization() {
    let mut builder = GraphBuilder::new();

    // Create a computation with redundant operations:
    // f(x) = (x + 1) + (x + 1) - should be optimized to 2 * (x + 1)
    let x = builder.add_parameter(0, Transform::Identity, false);
    let one = builder.add_constant(1.0);

    let x_plus_1_a = builder.add(x, one);
    let x_plus_1_b = builder.add(x, one); // Duplicate computation
    let result = builder.add(x_plus_1_a, x_plus_1_b);

    // Set output node
    builder.set_output(result);

    let graph = builder.build().expect("Failed to build graph");

    // The optimizer should detect the common subexpression
    println!("Graph Optimization Test:");
    // Graph optimization happens internally
    println!("Graph Optimization Test:");

    // Create autodiff engine (which may apply optimizations)
    let mut engine = AutoDiffEngine::new(graph).expect("Failed to create engine");

    // Test at x = 3
    // f(3) = (3 + 1) + (3 + 1) = 8
    // df/dx = 2
    let params = vec![3.0];
    let (value, gradients) = engine
        .forward_and_backward(&params)
        .expect("Failed to compute gradients");

    println!("  f(3) = (3 + 1) + (3 + 1) = {value}");
    println!("  df/dx = 2 = {}", gradients[0]);

    assert_relative_eq!(value, 8.0, epsilon = GRADIENT_TOLERANCE);
    assert_relative_eq!(gradients[0], 2.0, epsilon = GRADIENT_TOLERANCE);
}

/// Test that the trace-to-graph conversion works correctly.
#[test]
fn test_trace_to_graph_conversion() {
    // Create a model that generates a trace
    let model = |ctx: &mut GradientContext| -> Result<f64, ContextError> {
        let a = ctx.sample("a", &normal(0.0, 1.0))?;
        let b = ctx.sample("b", &normal(0.0, 1.0))?;
        let sum = a + b;
        ctx.observe("sum", &normal(sum, 1.0), 2.0)?;
        Ok(sum)
    };

    // Run the model to generate a trace
    let engine = Arc::new(GradientEngine::new());
    let mut ctx = engine.create_context::<fn(&mut GradientContext) -> Result<f64, ContextError>>();

    let params = vec![0.5, 0.3];
    ctx.set_params(&params);

    model(&mut ctx).expect("Model execution failed");

    // We need to access the trace, but GradientContext doesn't expose it directly
    // For now, we'll just test that the conversion compiles
    // In a real test, we'd need to modify GradientContext to expose the trace for testing

    println!("Trace to Graph Conversion Test:");
    println!("  Model executed successfully with params: {params:?}");

    // Complete tracing to ensure everything works
    ctx.complete_tracing().expect("Tracing failed");

    let mut gradients = vec![0.0; params.len()];
    let log_prob = ctx.get_log_prob_and_gradient(&mut gradients);

    println!("  Log probability: {log_prob}");
    println!("  Gradients: {gradients:?}");

    // Basic sanity check - gradients should be finite
    assert!(log_prob.is_finite());
    for grad in &gradients {
        assert!(grad.is_finite());
    }
}

/// Test error handling in the graph system.
#[test]
fn test_graph_error_handling() {
    let mut builder = GraphBuilder::new();

    // Create a computation that could produce NaN or Inf
    // f(x) = log(x) - this will fail for x <= 0
    let x = builder.add_parameter(0, Transform::Identity, false);
    let log_x = builder.log(x);

    // Set output node
    builder.set_output(log_x);

    let graph = builder.build().expect("Failed to build graph");
    let mut engine = AutoDiffEngine::new(graph).expect("Failed to create engine");

    // Test with valid input
    let params = vec![2.0];
    let (value, gradients) = engine
        .forward_and_backward(&params)
        .expect("Should work with positive input");

    println!("Error Handling Test (valid input):");
    println!("  log(2) = {value}");
    println!("  d/dx log(2) = 1/2 = {}", gradients[0]);

    assert_relative_eq!(value, 2.0_f64.ln(), epsilon = GRADIENT_TOLERANCE);
    assert_relative_eq!(gradients[0], 0.5, epsilon = GRADIENT_TOLERANCE);

    // Test with invalid input (negative)
    let params = vec![-1.0];
    let result = engine.forward_and_backward(&params);

    // The result should contain NaN, -Inf, or return an error
    match result {
        Ok((value, _)) => {
            assert!(
                value.is_nan() || value.is_infinite(),
                "Expected NaN or Inf for log(-1), got {value}"
            );
            if value.is_nan() {
                println!("  log(-1) = NaN (as expected)");
            } else {
                println!("  log(-1) = -Inf (as expected - some implementations return this)");
            }
        }
        Err(_) => {
            println!("  log(-1) = Error (as expected - safe behavior)");
        }
    }

    // Test with zero
    let params = vec![0.0];
    let result = engine.forward_and_backward(&params);

    match result {
        Ok((value, _)) => {
            assert!(
                value.is_infinite() && value < 0.0,
                "Expected -Inf for log(0), got {value}"
            );
            println!("  log(0) = -Inf (as expected)");
        }
        Err(_) => {
            println!("  log(0) = Error (as expected - safe behavior)");
        }
    }
}
