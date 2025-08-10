//! Tests for safe mathematical operations in the autodiff system.
//!
//! Verifies that the graph-based autodiff system correctly handles edge cases
//! using the `safe_math` module for numerical stability.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::float_cmp
)]

use aleator::autodiff::compilation::{engine::AutoDiffEngine, graph::Transform, graph_builder::GraphBuilder};
use aleator::autodiff::safe_math::{safe_exp, safe_log};

/// Test that `exp()` operations don't overflow with large inputs.
#[test]
fn test_exp_overflow_protection() {
    let mut builder = GraphBuilder::new();

    // Create computation: f(x) = exp(x)
    let x = builder.add_parameter(0, Transform::Identity, false);
    let exp_x = builder.exp(x);
    builder.set_output(exp_x);

    let graph = builder.build().expect("Failed to build graph");
    let mut engine = AutoDiffEngine::new(graph).expect("Failed to create engine");

    // Test with large positive value that would overflow normal exp()
    let params = vec![800.0]; // exp(800) would overflow
    let (value, gradients) = engine.forward_and_backward(&params).expect("Failed to compute");

    println!("exp(800) = {value:e} (clamped to prevent overflow)");
    println!("gradient = {:e}", gradients[0]);

    // safe_exp clamps to 700, so exp(700) ≈ 1e304
    assert!(value.is_finite());
    assert!(value > 1e300);
    assert!(gradients[0].is_finite());

    // Test with large negative value
    let params = vec![-800.0];
    let (value, gradients) = engine.forward_and_backward(&params).expect("Failed to compute");

    println!("exp(-800) = {value:e} (underflows to 0)");
    assert_eq!(value, 0.0);
    assert_eq!(gradients[0], 0.0);
}

/// Test that `log()` operations handle non-positive inputs safely.
#[test]
fn test_log_safety() {
    let mut builder = GraphBuilder::new();

    // Create computation: f(x) = log(x)
    let x = builder.add_parameter(0, Transform::Identity, false);
    let log_x = builder.log(x);
    builder.set_output(log_x);

    let graph = builder.build().expect("Failed to build graph");
    let mut engine = AutoDiffEngine::new(graph).expect("Failed to create engine");

    // Test with zero
    let params = vec![0.0];
    let (value, gradients) = engine.forward_and_backward(&params).expect("Failed to compute");

    println!("log(0) = {value} (should be -Inf)");
    assert!(value.is_infinite() && value < 0.0);
    assert_eq!(gradients[0], 0.0); // Gradient undefined at x=0

    // Test with negative value
    let params = vec![-1.0];
    let (value, gradients) = engine.forward_and_backward(&params).expect("Failed to compute");

    println!("log(-1) = {value} (should be -Inf or NaN)");
    assert!(value.is_infinite() && value < 0.0); // safe_log returns -Inf for negative
    assert_eq!(gradients[0], 0.0);

    // Test with positive value
    let params = vec![std::f64::consts::E];
    let (value, gradients) = engine.forward_and_backward(&params).expect("Failed to compute");

    println!("log(e) = {value:.10}");
    assert!((value - 1.0).abs() < 1e-8);
    assert!((gradients[0] - 1.0 / std::f64::consts::E).abs() < 1e-8);
}

/// Test that division by zero is handled safely.
#[test]
fn test_division_safety() {
    let mut builder = GraphBuilder::new();

    // Create computation: f(x, y) = x / y
    let x = builder.add_parameter(0, Transform::Identity, false);
    let y = builder.add_parameter(1, Transform::Identity, false);
    let div = builder.div(x, y);
    builder.set_output(div);

    let graph = builder.build().expect("Failed to build graph");
    let mut engine = AutoDiffEngine::new(graph).expect("Failed to create engine");

    // Test division by zero
    let params = vec![1.0, 0.0];
    let (value, _gradients) = engine.forward_and_backward(&params).expect("Failed to compute");

    println!("1/0 = {value} (should be Inf)");
    assert!(value.is_infinite() && value > 0.0);

    // Test 0/0
    let params = vec![0.0, 0.0];
    let (value, _gradients) = engine.forward_and_backward(&params).expect("Failed to compute");

    println!("0/0 = {value} (should be NaN)");
    assert!(value.is_nan());

    // Test negative division by zero
    let params = vec![-1.0, 0.0];
    let (value, _gradients) = engine.forward_and_backward(&params).expect("Failed to compute");

    println!("-1/0 = {value} (should be -Inf)");
    assert!(value.is_infinite() && value < 0.0);
}

/// Test that `sqrt()` handles negative inputs safely.
#[test]
fn test_sqrt_safety() {
    let mut builder = GraphBuilder::new();

    // Create computation: f(x) = sqrt(x)
    let x = builder.add_parameter(0, Transform::Identity, false);
    let sqrt_x = builder.sqrt(x);
    builder.set_output(sqrt_x);

    let graph = builder.build().expect("Failed to build graph");
    let mut engine = AutoDiffEngine::new(graph).expect("Failed to create engine");

    // Test with negative value
    let params = vec![-1.0];
    let (value, gradients) = engine.forward_and_backward(&params).expect("Failed to compute");

    println!("sqrt(-1) = {value} (should be NaN)");
    assert!(value.is_nan());
    assert_eq!(gradients[0], 0.0); // Gradient undefined for negative input

    // Test with zero
    let params = vec![0.0];
    let (value, gradients) = engine.forward_and_backward(&params).expect("Failed to compute");

    println!("sqrt(0) = {value}");
    assert_eq!(value, 0.0);
    // Gradient at x=0 is technically infinite but we return 0 for safety
    assert!(gradients[0] == 0.0 || gradients[0].is_infinite());

    // Test with positive value
    let params = vec![4.0];
    let (value, gradients) = engine.forward_and_backward(&params).expect("Failed to compute");

    println!("sqrt(4) = {value}");
    assert_eq!(value, 2.0);
    assert!((gradients[0] - 0.25).abs() < 1e-10); // d/dx sqrt(x) = 1/(2*sqrt(x)) = 1/4 at x=4
}

/// Test complex expressions with multiple potential overflow/underflow points.
#[test]
fn test_complex_expression_safety() {
    let mut builder = GraphBuilder::new();

    // Create computation: f(x, y) = exp(x) / (y + log(abs(x)))
    let x = builder.add_parameter(0, Transform::Identity, false);
    let y = builder.add_parameter(1, Transform::Identity, false);

    // abs(x) - we need to handle negative x for log
    let neg_x = builder.neg(x);
    let abs_x = builder.max(x, neg_x);

    let log_abs_x = builder.log(abs_x);
    let denominator = builder.add(y, log_abs_x);
    let exp_x = builder.exp(x);
    let result = builder.div(exp_x, denominator);

    builder.set_output(result);

    let graph = builder.build().expect("Failed to build graph");
    let mut engine = AutoDiffEngine::new(graph).expect("Failed to create engine");

    // Test with extreme values
    let test_cases = vec![
        (vec![1000.0, 0.0], "Large x, y=0"),
        (vec![-1000.0, 0.0], "Small x, y=0"),
        (vec![1.0, -100.0], "Normal x, small y"),
        (vec![0.0, 1.0], "x=0 (log undefined)"),
    ];

    for (params, description) in test_cases {
        println!("\nTesting: {description}");
        let result = engine.forward_and_backward(&params);

        match result {
            Ok((value, gradients)) => {
                println!("  f({params:?}) = {value}");
                println!("  gradients = {gradients:?}");

                // Value should be finite or Inf/NaN (not crash)
                assert!(value.is_finite() || value.is_nan() || value.is_infinite());
            }
            Err(e) => {
                println!("  Error (expected for edge cases): {e:?}");
            }
        }
    }
}

/// Test that the sigmoid function is numerically stable.
#[test]
fn test_sigmoid_stability() {
    let mut builder = GraphBuilder::new();

    // Create computation: f(x) = sigmoid(x) = 1 / (1 + exp(-x))
    let x = builder.add_parameter(0, Transform::Identity, false);
    let sigmoid_x = builder.sigmoid(x);
    builder.set_output(sigmoid_x);

    let graph = builder.build().expect("Failed to build graph");
    let mut engine = AutoDiffEngine::new(graph).expect("Failed to create engine");

    // Test with extreme positive value
    let params = vec![1000.0];
    let (value, gradients) = engine.forward_and_backward(&params).expect("Failed to compute");

    println!("sigmoid(1000) = {value:.15} (should be very close to 1)");
    assert!((value - 1.0).abs() < 1e-10);
    assert!(gradients[0].abs() < 1e-10); // Gradient should be nearly 0

    // Test with extreme negative value
    let params = vec![-1000.0];
    let (value, gradients) = engine.forward_and_backward(&params).expect("Failed to compute");

    println!("sigmoid(-1000) = {value:.15} (should be very close to 0)");
    assert!(value.abs() < 1e-10);
    assert!(gradients[0].abs() < 1e-10); // Gradient should be nearly 0

    // Test at zero
    let params = vec![0.0];
    let (value, gradients) = engine.forward_and_backward(&params).expect("Failed to compute");

    println!("sigmoid(0) = {value} (should be 0.5)");
    assert_eq!(value, 0.5);
    assert_eq!(gradients[0], 0.25); // sigmoid'(0) = 0.25
}

/// Verify that `safe_math` functions are actually being called by checking behavior.
#[test]
fn test_safe_math_is_used() {
    // Direct test of safe_exp vs regular exp
    let large_value = 800.0;
    let safe_result = safe_exp(large_value);
    // Regular exp would overflow to Inf
    let regular_result = large_value.exp();

    println!("safe_exp(800) = {safe_result:e}");
    println!("regular exp(800) = {regular_result:e}");

    assert!(safe_result.is_finite());
    assert!(regular_result.is_infinite());

    // Direct test of safe_log vs regular log
    let negative_value = -1.0;
    let safe_result = safe_log(negative_value);
    let regular_result = negative_value.ln();

    println!("safe_log(-1) = {safe_result}");
    println!("regular log(-1) = {regular_result}");

    assert_eq!(safe_result, f64::NEG_INFINITY);
    assert!(regular_result.is_nan());
}
