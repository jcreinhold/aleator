//! Integration tests for ternary operations in the autodiff system.

#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use aleator::autodiff::compilation::{
    autodiff_engine::AutoDiffEngine, graph_builder::GraphBuilder, graph_evaluator::GraphEvaluator,
};
use approx::assert_relative_eq;

#[test]
fn test_mul_add_operation() {
    // Test fused multiply-add: a * b + c
    let mut builder = GraphBuilder::new();

    // Create parameters: a, b, c
    let a = builder.add_parameter(0, aleator::autodiff::compilation::graph::Transform::Identity, false);
    let b = builder.add_parameter(1, aleator::autodiff::compilation::graph::Transform::Identity, false);
    let c = builder.add_parameter(2, aleator::autodiff::compilation::graph::Transform::Identity, false);

    // Create mul_add operation: a * b + c
    let result = builder.mul_add(a, b, c);

    // Add a distribution node to seed gradients
    let mu = builder.add_constant(0.0);
    let sigma = builder.add_constant(1.0);
    let _log_prob = builder.normal_log_pdf(result, mu, sigma);

    let graph = builder.build().unwrap();

    // Test forward evaluation
    let mut evaluator = GraphEvaluator::new(graph.clone());
    evaluator.set_parameters(&[2.0, 3.0, 4.0]); // a=2, b=3, c=4
    evaluator.forward().unwrap();

    let result_value = evaluator.get_node_value(result).unwrap();
    assert_relative_eq!(result_value, 2.0_f64.mul_add(3.0, 4.0)); // Should be 10.0

    // Test gradients
    let mut engine = AutoDiffEngine::new(graph).unwrap();
    let (_log_prob, gradients) = engine.forward_and_backward(&[2.0, 3.0, 4.0]).unwrap();

    // For Normal(10; 0, 1), ∂log_pdf/∂result = -(10-0)/1 = -10
    // For f(a,b,c) = a * b + c = 10:
    // ∂f/∂a = b = 3.0
    // ∂f/∂b = a = 2.0
    // ∂f/∂c = 1.0
    // By chain rule: ∂log_pdf/∂a = -10 * 3 = -30, ∂log_pdf/∂b = -10 * 2 = -20, ∂log_pdf/∂c = -10
    assert_relative_eq!(gradients[0], -30.0, epsilon = 1e-10);
    assert_relative_eq!(gradients[1], -20.0, epsilon = 1e-10);
    assert_relative_eq!(gradients[2], -10.0, epsilon = 1e-10);
}

#[test]
fn test_mul_sub_operation() {
    // Test fused multiply-subtract: a * b - c
    let mut builder = GraphBuilder::new();

    let a = builder.add_parameter(0, aleator::autodiff::compilation::graph::Transform::Identity, false);
    let b = builder.add_parameter(1, aleator::autodiff::compilation::graph::Transform::Identity, false);
    let c = builder.add_parameter(2, aleator::autodiff::compilation::graph::Transform::Identity, false);

    let result = builder.mul_sub(a, b, c);

    // Add a distribution node to seed gradients
    let mu = builder.add_constant(0.0);
    let sigma = builder.add_constant(1.0);
    let _log_prob = builder.normal_log_pdf(result, mu, sigma);

    let graph = builder.build().unwrap();

    // Test forward evaluation
    let mut evaluator = GraphEvaluator::new(graph.clone());
    evaluator.set_parameters(&[5.0, 4.0, 3.0]); // a=5, b=4, c=3
    evaluator.forward().unwrap();

    let result_value = evaluator.get_node_value(result).unwrap();
    assert_relative_eq!(result_value, 5.0_f64.mul_add(4.0, -3.0)); // Should be 17.0

    // Test gradients
    let mut engine = AutoDiffEngine::new(graph).unwrap();
    let (_log_prob, gradients) = engine.forward_and_backward(&[5.0, 4.0, 3.0]).unwrap();

    // For Normal(17; 0, 1), ∂log_pdf/∂result = -(17-0)/1 = -17
    // For f(a,b,c) = a * b - c = 17:
    // ∂f/∂a = b = 4.0
    // ∂f/∂b = a = 5.0
    // ∂f/∂c = -1.0
    // By chain rule: ∂log_pdf/∂a = -17 * 4 = -68, ∂log_pdf/∂b = -17 * 5 = -85, ∂log_pdf/∂c = -17 * (-1) = 17
    assert_relative_eq!(gradients[0], -68.0, epsilon = 1e-10);
    assert_relative_eq!(gradients[1], -85.0, epsilon = 1e-10);
    assert_relative_eq!(gradients[2], 17.0, epsilon = 1e-10);
}

#[test]
fn test_clamp_operation() {
    // Test clamp operation: clamp(x, min, max)
    let mut builder = GraphBuilder::new();

    let x = builder.add_parameter(0, aleator::autodiff::compilation::graph::Transform::Identity, false);
    let min_val = builder.add_constant(1.0);
    let max_val = builder.add_constant(5.0);

    let result = builder.clamp(x, min_val, max_val);

    // Add a distribution node to seed gradients
    let mu = builder.add_constant(2.5); // Center of [1, 5]
    let sigma = builder.add_constant(1.0);
    let _log_prob = builder.normal_log_pdf(result, mu, sigma);

    let graph = builder.build().unwrap();

    // Test clamping below minimum
    let mut evaluator = GraphEvaluator::new(graph.clone());
    evaluator.set_parameters(&[0.5]); // x=0.5, should clamp to 1.0
    evaluator.forward().unwrap();
    assert_relative_eq!(evaluator.get_node_value(result).unwrap(), 1.0);

    // Test value in range
    evaluator.set_parameters(&[3.0]); // x=3.0, should remain 3.0
    evaluator.forward().unwrap();
    assert_relative_eq!(evaluator.get_node_value(result).unwrap(), 3.0);

    // Test clamping above maximum
    evaluator.set_parameters(&[7.0]); // x=7.0, should clamp to 5.0
    evaluator.forward().unwrap();
    assert_relative_eq!(evaluator.get_node_value(result).unwrap(), 5.0);

    // Test gradients
    let mut engine = AutoDiffEngine::new(graph).unwrap();

    // When x=3.0 is in range [1,5], gradient passes through
    // clamp(3, 1, 5) = 3, Normal(3; 2.5, 1), ∂log_pdf/∂result = -(3-2.5)/1 = -0.5
    let (_log_prob, gradients) = engine.forward_and_backward(&[3.0]).unwrap();
    assert_relative_eq!(gradients[0], -0.5, epsilon = 1e-10);

    // When x=0.5 is clamped to min=1, gradient is 0
    let (_log_prob, gradients) = engine.forward_and_backward(&[0.5]).unwrap();
    assert_relative_eq!(gradients[0], 0.0, epsilon = 1e-10);

    // When x=7.0 is clamped to max=5, gradient is 0
    let (_log_prob, gradients) = engine.forward_and_backward(&[7.0]).unwrap();
    assert_relative_eq!(gradients[0], 0.0, epsilon = 1e-10);
}

#[test]
fn test_nested_ternary_operations() {
    // Test composing ternary operations: clamp(mul_add(a, b, c), min, max)
    let mut builder = GraphBuilder::new();

    let a = builder.add_parameter(0, aleator::autodiff::compilation::graph::Transform::Identity, false);
    let b = builder.add_parameter(1, aleator::autodiff::compilation::graph::Transform::Identity, false);
    let c = builder.add_parameter(2, aleator::autodiff::compilation::graph::Transform::Identity, false);

    let min_val = builder.add_constant(0.0);
    let max_val = builder.add_constant(10.0);

    // First compute mul_add
    let mul_add_result = builder.mul_add(a, b, c);
    // Then clamp the result
    let final_result = builder.clamp(mul_add_result, min_val, max_val);

    // Add a distribution node to seed gradients
    let mu = builder.add_constant(5.0); // Center of [0, 10]
    let sigma = builder.add_constant(1.0);
    let _log_prob = builder.normal_log_pdf(final_result, mu, sigma);

    let graph = builder.build().unwrap();

    // Test forward evaluation
    let mut evaluator = GraphEvaluator::new(graph.clone());
    evaluator.set_parameters(&[2.0, 3.0, 3.0]); // a=2, b=3, c=3 -> 2*3+3=9 (in range)
    evaluator.forward().unwrap();

    let result_value = evaluator.get_node_value(final_result).unwrap();
    assert_relative_eq!(result_value, 9.0);

    // Test with clamping
    evaluator.set_parameters(&[5.0, 3.0, 2.0]); // a=5, b=3, c=2 -> 5*3+2=17 (clamped to 10)
    evaluator.forward().unwrap();

    let result_value = evaluator.get_node_value(final_result).unwrap();
    assert_relative_eq!(result_value, 10.0);

    // Test gradients when not clamped
    let mut engine = AutoDiffEngine::new(graph).unwrap();
    let (_log_prob, gradients) = engine.forward_and_backward(&[2.0, 3.0, 3.0]).unwrap();
    // Result = 2*3+3 = 9, clamp(9, 0, 10) = 9
    // Normal(9; 5, 1), ∂log_pdf/∂result = -(9-5)/1 = -4
    // Gradients should flow through both operations
    // ∂result/∂a = b = 3, ∂result/∂b = a = 2, ∂result/∂c = 1
    // By chain rule: ∂log_pdf/∂a = -4 * 3 = -12, ∂log_pdf/∂b = -4 * 2 = -8, ∂log_pdf/∂c = -4
    assert_relative_eq!(gradients[0], -12.0, epsilon = 1e-10); // ∂f/∂a
    assert_relative_eq!(gradients[1], -8.0, epsilon = 1e-10); // ∂f/∂b
    assert_relative_eq!(gradients[2], -4.0, epsilon = 1e-10); // ∂f/∂c
}
