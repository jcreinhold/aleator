//! Test the Value API with `GradientContext`
//!
//! Since `GradientContext` is decoupled from the Context trait,
//! we test it separately with its own Value-based distributions.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use aleator::autodiff::api::distributions::normal;
use aleator::autodiff::api::values::Value;
use aleator::autodiff::{GradientContext, GradientEngine};
use aleator_core::{ContextError, Program};
use approx::assert_relative_eq;
use std::sync::Arc;

/// A model that works with `GradientContext`
#[derive(Clone)]
struct SimpleModel;

impl Program<GradientContext> for SimpleModel {
    type Output = Value;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        // Sample returns Value type for gradient contexts
        let mu = ctx.sample("mu", &normal(0.0, 1.0))?;

        // Observe some data
        ctx.observe("x", &normal(mu.clone(), 1.0), 2.0)?;

        Ok(mu)
    }
}

#[test]
fn test_gradient_context_execution_mode() {
    let engine = Arc::new(GradientEngine::new());
    let mut ctx = GradientContext::new::<SimpleModel>(engine);
    let model = SimpleModel;

    // Run the model in execution mode
    let result = model.run(&mut ctx).unwrap();

    // In execution mode, we can extract the f64 value
    let value = result.as_f64();
    assert!(value.is_finite());

    // Check that log probability was accumulated
    assert!(ctx.log_prob.is_finite());
}

#[test]
fn test_gradient_context_recording_mode() {
    // Create a context in recording mode
    let mut ctx = GradientContext::new_recording();
    let model = SimpleModel;

    // Run the model in recording mode
    let result = model.run(&mut ctx).unwrap();

    // In recording mode, result is a Node
    assert!(result.is_node());

    // Complete tracing
    ctx.complete_tracing().unwrap();

    // Build the graph
    let graph = ctx.into_graph().unwrap();

    // Check that the graph was built
    assert!(graph.num_parameters() > 0);
}

#[test]
fn test_value_operations() {
    // Test Value operations in execution mode
    let a = Value::immediate(3.0);
    let b = Value::immediate(4.0);

    // Test arithmetic
    let sum = a.clone() + b.clone();
    assert_relative_eq!(sum.as_f64(), 7.0);

    let product = a.clone() * b;
    assert_relative_eq!(product.as_f64(), 12.0);

    // Test mathematical functions
    let exp_a = a.exp(None);
    assert!((exp_a.as_f64() - 3.0_f64.exp()).abs() < 1e-10);
}
