//! Phase 1: Model Definition Tests
//!
//! These tests verify that models are correctly defined and that the
//! Program trait works as expected with `GradientContext`.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator_autodiff::compiler::shared::ir::ComputationPattern;
use aleator_autodiff::{
    GradientContext,
    api::distributions::{gamma, normal},
};
use aleator_core::{ContextError, Program};

/// Simple model with one parameter
#[derive(Clone)]
struct SingleParameter {
    observation: f64,
}

impl Program<GradientContext> for SingleParameter {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        let mu = ctx.sample("mu", &normal(0.0, 1.0))?;
        ctx.observe("obs", &normal(mu, 1.0), self.observation)?;
        Ok(())
    }
}

/// Hierarchical model with multiple parameters
#[derive(Clone)]
struct HierarchicalModel {
    observations: Vec<f64>,
}

impl Program<GradientContext> for HierarchicalModel {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        // Hyperprior on precision
        let tau = ctx.sample("tau", &gamma(2.0, 2.0))?;

        // Prior on mean given precision
        let std_mu = (aleator_autodiff::api::Value::immediate(1.0) / tau).sqrt(None);
        let mu = ctx.sample("mu", &normal(aleator_autodiff::api::Value::immediate(0.0), std_mu))?;

        // Likelihood
        let std_obs = (aleator_autodiff::api::Value::immediate(1.0) / tau).sqrt(None);
        for (i, &obs) in self.observations.iter().enumerate() {
            ctx.observe(format!("obs_{i}"), &normal(mu, std_obs), obs)?;
        }

        Ok(())
    }
}

#[test]
fn test_single_parameter_model_definition() {
    let model = SingleParameter { observation: 1.5 };

    // Test recording mode
    let mut ctx = GradientContext::new_recording();

    // Run model with thread-local builder
    let builder_ptr = ctx.graph_builder_mut().unwrap() as *mut _;
    let result = unsafe { aleator_autodiff::api::Value::with_builder(&mut *builder_ptr, || model.run(&mut ctx)) };
    assert!(result.is_ok(), "Model should run successfully in recording mode");

    // Build graph and verify structure
    let graph = ctx.build_graph().unwrap();
    assert_eq!(graph.num_parameters, 1, "Should have 1 parameter");
    println!("Single parameter model has {} nodes", graph.nodes.len());
}

#[test]
fn test_hierarchical_model_definition() {
    let model = HierarchicalModel {
        observations: vec![1.0, 1.2, 0.8, 1.1],
    };

    // Test recording mode
    let mut ctx = GradientContext::new_recording();

    // Run model with thread-local builder
    let builder_ptr = ctx.graph_builder_mut().unwrap() as *mut _;
    let result = unsafe { aleator_autodiff::api::Value::with_builder(&mut *builder_ptr, || model.run(&mut ctx)) };
    assert!(result.is_ok(), "Hierarchical model should run successfully");

    // Build graph and verify structure
    let graph = ctx.build_graph().unwrap();
    assert_eq!(graph.num_parameters, 2, "Should have 2 parameters");
    println!("Hierarchical model has {} nodes", graph.nodes.len());
}

#[test]
fn test_model_with_value_operations() {
    use aleator_autodiff::api::Value;

    // Test Value operations outside of model execution
    let a = Value::immediate(2.0);
    let b = Value::immediate(3.0);

    // These should work with immediate values
    let sum = a + b;
    assert!((sum.as_f64() - 5.0).abs() < 1e-10);

    let product = a * b;
    assert!((product.as_f64() - 6.0).abs() < 1e-10);

    let division = b / a;
    assert!((division.as_f64() - 1.5).abs() < 1e-10);

    let sqrt_val = a.sqrt(None);
    assert!((sqrt_val.as_f64() - 2.0_f64.sqrt()).abs() < 1e-10);
}

#[test]
fn test_model_parameter_count() {
    let model = HierarchicalModel {
        observations: vec![1.0, 1.2],
    };

    // Recording mode to check parameter count
    let mut ctx = GradientContext::new_recording();

    // Run model with thread-local builder set
    let builder_ptr = ctx.graph_builder_mut().unwrap() as *mut _;
    unsafe {
        aleator_autodiff::api::Value::with_builder(&mut *builder_ptr, || {
            model.run(&mut ctx).unwrap();
        });
    }

    // Build graph and check parameter count
    let graph = ctx.build_graph().unwrap();
    assert_eq!(graph.num_parameters, 2, "Hierarchical model should have 2 parameters");

    // Check that we have log PDF terms
    match &graph.pattern {
        ComputationPattern::LogProbAccumulation { log_pdf_terms } => {
            assert!(!log_pdf_terms.is_empty(), "Should have log PDF terms");
            println!("Number of log PDF terms: {}", log_pdf_terms.len());
        }
        ComputationPattern::DirectOutput { .. } => panic!("Expected LogProbAccumulation pattern"),
    }
}
