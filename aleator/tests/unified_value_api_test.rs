//! Test the unified Value API with generic Context trait

use aleator::autodiff::{GradientContext, GradientEngine};
use aleator::forward_sampling::ForwardSamplingContext;
use aleator_core::{Context, ContextError, Program, auto, distributions::normal};
use std::sync::Arc;

/// A simple model that works with any Context
struct SimpleModel;

impl<C: Context> Program<C> for SimpleModel {
    type Output = C::SampleValue;

    fn run(&self, ctx: &mut C) -> Result<Self::Output, ContextError> {
        // Sample returns the Context's SampleValue type
        let mu = ctx.sample(auto(), &normal(0.0, 1.0))?;

        // For non-gradient contexts, this is f64
        // For gradient contexts, this is Value
        Ok(mu)
    }
}

#[test]
fn test_forward_context_returns_f64() {
    let mut ctx = ForwardSamplingContext::new();
    let model = SimpleModel;

    // Run the model
    let result = model.run(&mut ctx).unwrap();

    // For forward sampling, result is f64
    let _value: f64 = result; // Type annotation to verify it's f64

    // Check that we got a reasonable value
    assert!(result.is_finite());
}

#[test]
fn test_gradient_context_returns_value() {
    let engine = Arc::new(GradientEngine::new());
    let mut ctx = GradientContext::new::<SimpleModel>(engine);
    let model = SimpleModel;

    // Run the model in execution mode
    let result = model.run(&mut ctx).unwrap();

    // For gradient context, result is Value
    // We can extract the f64 if needed
    let value = result.as_f64();
    assert!(value.is_finite());
}

#[test]
fn test_gradient_context_recording_mode() {
    let mut ctx = GradientContext::new_recording();
    let model = SimpleModel;

    // Run the model in recording mode
    let result = model.run(&mut ctx).unwrap();

    // In recording mode, we get a Value that represents a graph node
    assert!(result.is_node());
}

/// Model that uses Value operations (only works with GradientContext)
struct ValueOperationsModel;

impl Program<GradientContext> for ValueOperationsModel {
    type Output = aleator::autodiff::value::Value;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        // Sample returns Value
        let log_sigma = ctx.sample(auto(), &normal(0.0, 1.0))?;

        // In execution mode, operations work directly
        // In recording mode, we'd need the graph builder
        // For now, just return log_sigma
        Ok(log_sigma)
    }
}

#[test]
fn test_value_operations_in_gradient_context() {
    let engine = Arc::new(GradientEngine::new());
    let mut ctx = GradientContext::new::<ValueOperationsModel>(engine);
    let model = ValueOperationsModel;

    // Run the model
    let result = model.run(&mut ctx).unwrap();

    // In execution mode, we get a Value
    let value = result.as_f64();
    assert!(value.is_finite());
}

#[test]
fn test_value_operations_recording_mode() {
    let mut ctx = GradientContext::new_recording();
    let model = ValueOperationsModel;

    // Run the model in recording mode
    let result = model.run(&mut ctx).unwrap();

    // Result should be a graph node
    assert!(result.is_node());

    // We should be able to build the graph
    let graph = ctx.into_graph().unwrap();

    // The graph should have nodes (at least the parameter)
    assert!(graph.num_nodes() >= 1);
}
