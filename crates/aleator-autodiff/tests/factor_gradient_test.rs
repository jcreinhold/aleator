//! Tests for factor gradient computation in autodiff.

#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator_autodiff::api::context::{ExecutionMode, GradientContext};
use aleator_autodiff::api::distributions::normal;
use aleator_autodiff::api::values::TrackedValue;
use aleator_core::auto;
use approx::assert_relative_eq;

#[test]
fn test_factor_in_execution_mode() {
    let mut ctx = GradientContext::new_recording();
    ctx.mode = ExecutionMode::Execution;

    // Initial log probability should be 0
    assert_relative_eq!(ctx.log_prob, 0.0);

    // Add a factor contribution
    let log_prob = TrackedValue::immediate(2.5);
    ctx.factor(auto(), log_prob).unwrap();
    assert_relative_eq!(ctx.log_prob, 2.5);

    // Add another factor
    let log_prob2 = TrackedValue::immediate(-1.0);
    ctx.factor(auto(), log_prob2).unwrap();
    assert_relative_eq!(ctx.log_prob, 1.5);
}

#[test]
fn test_factor_rejects_non_finite_in_execution() {
    let mut ctx = GradientContext::new_recording();
    ctx.mode = ExecutionMode::Execution;

    // NaN should be rejected
    let result = ctx.factor(auto(), TrackedValue::immediate(f64::NAN));
    assert!(result.is_err());

    // Infinity should be rejected
    let result = ctx.factor(auto(), TrackedValue::immediate(f64::INFINITY));
    assert!(result.is_err());
}

#[test]
fn test_factor_in_recording_mode() {
    let mut ctx = GradientContext::new_recording();

    // Sample a parameter
    let mu = ctx.sample(auto(), &normal(0.0, 1.0)).unwrap();

    // In recording mode, we can only use immediate values or nodes directly
    // For a realistic test, just add a simple factor based on the parameter
    let result = ctx.factor(auto(), mu);
    assert!(result.is_ok());

    // Should be able to build a graph
    let graph = ctx.into_graph();
    assert!(graph.is_ok());
}

#[test]
fn test_factor_with_immediate_value() {
    // Test that factor works with immediate values
    let mut ctx = GradientContext::new_recording();

    // Sample a parameter
    let _theta = ctx.sample(auto(), &normal(0.0, 1.0)).unwrap();

    // Add a factor with an immediate value
    let factor_value = TrackedValue::immediate(2.5);
    let result = ctx.factor(auto(), factor_value);
    assert!(result.is_ok());

    // Should be able to build a graph
    let graph = ctx.into_graph();
    assert!(graph.is_ok());
}
