//! Integration tests for the vertical slice architecture.
//!
//! These tests validate that each slice (tape-based, reverse-mode, etc.)
//! correctly implements the full pipeline from model to gradients.

#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator_autodiff::compiler::algorithms::{
    AlgorithmSelector, ModelComplexity,
    reverse_mode::{ReverseModeAlgorithm, ReverseModeConfig},
    tape_based::{TapeBasedAlgorithm, TapeConfig},
};
use aleator_autodiff::compiler::shared::ir::{Constraint, Graph, OpType};

/// Helper to create a simple linear model graph: y = 2*x + 3
fn create_linear_model_graph() -> Graph {
    let mut builder = aleator_autodiff::compiler::shared::ir::GraphBuilder::new();

    // Add parameter x
    let x = builder.add_parameter(0, Constraint::Unconstrained);

    // Add constant 2
    let two = builder.add_constant(2.0);

    // Compute 2*x
    let two_x = builder.add_operation(OpType::Mul, vec![two, x]);

    // Add constant 3
    let three = builder.add_constant(3.0);

    // Compute 2*x + 3
    let y = builder.add_operation(OpType::Add, vec![two_x, three]);

    // Mark y as output
    builder.mark_as_direct_output(y);

    builder.build().unwrap()
}

/// Helper to create a quadratic model graph: y = x^2
fn create_quadratic_model_graph() -> Graph {
    let mut builder = aleator_autodiff::compiler::shared::ir::GraphBuilder::new();

    // Add parameter x
    let x = builder.add_parameter(0, Constraint::Unconstrained);

    // Compute x^2
    let x_squared = builder.add_operation(OpType::Mul, vec![x, x]);

    // Mark as output
    builder.mark_as_direct_output(x_squared);

    builder.build().unwrap()
}

/// Test that the tape-based slice correctly computes gradients.
#[test]
#[ignore = "Needs proper GradientContext setup - requires model function"]
fn test_tape_based_slice_linear_model() {
    // Create slice
    let config = TapeConfig::default();
    // Test that TapeBasedSlice can be created with the config
    TapeBasedAlgorithm::new(config);

    // Create a simple linear model graph
    let _graph = create_linear_model_graph();

    // TODO: Need to implement proper tracing with a model function
    // For now, just return to avoid compilation errors

    // Expected behavior when implemented:
    // Execute with x = 2
    // y = 2*2 + 3 = 7
    // Gradient of y with respect to x is 2 (coefficient of x)
}

/// Test that the tape-based slice correctly computes gradients for quadratic.
#[test]
#[ignore = "Needs proper GradientContext setup - requires model function"]
fn test_tape_based_slice_quadratic_model() {
    let config = TapeConfig::default();
    // Test that TapeBasedSlice can be created with the config
    TapeBasedAlgorithm::new(config);

    let _graph = create_quadratic_model_graph();
    // TODO: Need to implement proper tracing with a model function

    // Expected behavior when implemented:
    // Execute with x = 3
    // y = 3^2 = 9
    // dy/dx = 2x = 6
}

/// Test automatic slice selection based on model complexity.
#[test]
fn test_slice_selector() {
    let selector = AlgorithmSelector::default();

    // Test that selector can be created
    // Note: actual slice selection would require registered slices
    // which isn't fully implemented yet

    // For now, just test that we can query for different complexities
    let simple = selector.select(ModelComplexity::Simple);
    let complex = selector.select(ModelComplexity::Complex);
    let moderate = selector.select(ModelComplexity::Moderate);

    // Currently returns None since no slices are registered
    assert!(simple.is_none());
    assert!(complex.is_none());
    assert!(moderate.is_none());
}

/// Test that slices correctly handle parameter constraints.
#[test]
#[ignore = "Needs proper GradientContext setup - requires model function"]
fn test_slice_with_positive_constraint() {
    let config = TapeConfig::default();
    // Test that TapeBasedSlice can be created with the config
    TapeBasedAlgorithm::new(config);

    // Model with positive constraint: y = log(x)
    let mut builder = aleator_autodiff::compiler::shared::ir::GraphBuilder::new();

    // Parameter with positive constraint
    let x = builder.add_parameter(0, Constraint::Positive);

    // Compute log(x)
    let log_x = builder.add_operation(OpType::Log, vec![x]);

    builder.mark_as_direct_output(log_x);
    let _graph = builder.build().unwrap();

    // TODO: Need to implement proper tracing with a model function

    // Expected behavior when implemented:
    // Execute with x = 0 in unconstrained space
    // This maps to exp(0) = 1 in constrained space
    // log(1) = 0
    // Gradient accounts for constraint transformation
    // d/d(unconstrained) log(exp(unconstrained)) = 1
}

/// Test multiple parameters
#[test]
#[ignore = "Needs proper GradientContext setup - requires model function"]
fn test_multiple_parameters() {
    let config = TapeConfig::default();
    // Test that TapeBasedSlice can be created with the config
    TapeBasedAlgorithm::new(config);

    // Model: z = x + y
    let mut builder = aleator_autodiff::compiler::shared::ir::GraphBuilder::new();

    let x = builder.add_parameter(0, Constraint::Unconstrained);
    let y = builder.add_parameter(1, Constraint::Unconstrained);
    let z = builder.add_operation(OpType::Add, vec![x, y]);

    builder.mark_as_direct_output(z);
    let _graph = builder.build().unwrap();

    // TODO: Need to implement proper tracing with a model function

    // Expected behavior when implemented:
    // Execute with x = 2, y = 3
    // z = 5.0
    // Both gradients should be 1
}

/// Test chain rule with nested operations
#[test]
#[ignore = "Needs proper GradientContext setup - requires model function"]
fn test_chain_rule() {
    let config = TapeConfig::default();
    // Test that TapeBasedSlice can be created with the config
    TapeBasedAlgorithm::new(config);

    // Model: y = sin(x^2)
    let mut builder = aleator_autodiff::compiler::shared::ir::GraphBuilder::new();

    let x = builder.add_parameter(0, Constraint::Unconstrained);
    let x_squared = builder.add_operation(OpType::Mul, vec![x, x]);
    let sin_x_squared = builder.add_operation(OpType::Sin, vec![x_squared]);

    builder.mark_as_direct_output(sin_x_squared);
    let _graph = builder.build().unwrap();

    // TODO: Need to implement proper tracing with a model function

    // Expected behavior when implemented:
    // Execute at x = 1
    // y = sin(1) ≈ 0.841
    // dy/dx = cos(x^2) * 2x = cos(1) * 2 ≈ 1.081
}

/// Test that error handling works correctly
#[test]
#[ignore = "Needs proper GradientContext setup - requires model function"]
fn test_parameter_count_mismatch() {
    let config = TapeConfig::default();
    // Test that TapeBasedSlice can be created with the config
    TapeBasedAlgorithm::new(config);

    let _graph = create_linear_model_graph();
    // TODO: Need to implement proper tracing with a model function

    // Expected behavior when implemented:
    // Try to execute with wrong number of parameters
    // Should return an error
}

/// Test optimization in reverse-mode slice
#[test]
#[ignore = "ReverseModeSlice requires proper gradient context setup"]
fn test_reverse_mode_optimization() {
    // Create model with optimization opportunities
    let mut builder = aleator_autodiff::compiler::shared::ir::GraphBuilder::new();

    let x = builder.add_parameter(0, Constraint::Unconstrained);
    let one = builder.add_constant(1.0);
    let zero = builder.add_constant(0.0);

    // y = x * 1 (should optimize to x)
    let x_times_one = builder.add_operation(OpType::Mul, vec![x, one]);

    // z = y + 0 (should optimize to y)
    let z = builder.add_operation(OpType::Add, vec![x_times_one, zero]);

    builder.mark_as_direct_output(z);
    let _graph = builder.build().unwrap();

    // Test with optimization enabled
    let config = ReverseModeConfig {
        enable_jit_optimization: true,
        use_simd: false,
        enable_caching: false,
        max_cache_size_mb: 0,
    };
    let _slice = ReverseModeAlgorithm::new(config);

    // TODO: Need to implement proper tracing with a model function
    // Expected behavior: Value should be 5, gradient should be 1
}

/// Test that unit interval constraints work correctly
#[test]
#[ignore = "Needs proper GradientContext setup - requires model function"]
fn test_unit_interval_constraint() {
    let config = TapeConfig::default();
    // Test that TapeBasedSlice can be created with the config
    TapeBasedAlgorithm::new(config);

    let mut builder = aleator_autodiff::compiler::shared::ir::GraphBuilder::new();

    // Parameter with unit interval constraint
    let p = builder.add_parameter(0, Constraint::UnitInterval);

    // Just output the parameter value
    builder.mark_as_direct_output(p);
    let _graph = builder.build().unwrap();

    // TODO: Need to implement proper tracing with a model function

    // Expected behavior when implemented:
    // Test at unconstrained value 0 (maps to 0.5 in [0,1])
    // logit^{-1}(0) = 1/(1+exp(-0)) = 0.5
    // Gradient includes Jacobian adjustment
    // d/dx sigmoid(x) = sigmoid(x) * (1 - sigmoid(x)) = 0.5 * 0.5 = 0.25
}
