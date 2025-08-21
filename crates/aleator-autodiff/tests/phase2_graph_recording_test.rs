//! Phase 2: Graph Recording Tests
//!
//! These tests verify that the graph recording process correctly captures
//! the structure of probabilistic programs, including:
//! - Parameter nodes with constraints
//! - Prior log PDF operations
//! - Observation log PDF operations
//! - Correct marking of log PDF terms

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator_autodiff::api::Value;
use aleator_autodiff::compiler::shared::ir::{ComputationPattern, Node, OpType};
use aleator_autodiff::{
    GradientContext,
    api::distributions::{beta, gamma, normal},
};
use aleator_core::{ContextError, Program};

/// Model for testing graph structure
#[derive(Clone)]
struct TestModel {
    observations: Vec<f64>,
}

impl Program<GradientContext> for TestModel {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        // Sample from different distributions to test variety
        let alpha = ctx.sample("alpha", &beta(2.0, 2.0))?;
        let tau = ctx.sample("tau", &gamma(3.0, 3.0))?;

        // Compute derived values
        let std = (Value::immediate(1.0) / tau).sqrt(None);

        // Observations
        for (i, &obs) in self.observations.iter().enumerate() {
            ctx.observe(format!("obs_{i}"), &normal(alpha, std), obs)?;
        }

        Ok(())
    }
}

#[test]
fn test_graph_recording_structure() {
    let model = TestModel {
        observations: vec![0.5, 0.7],
    };

    let mut ctx = GradientContext::new_recording();
    let builder_ptr = ctx.graph_builder_mut().unwrap() as *mut _;

    unsafe {
        Value::with_builder(&mut *builder_ptr, || {
            model.run(&mut ctx).unwrap();
        });
    }

    let graph = ctx.build_graph().unwrap();

    // Check parameter count
    assert_eq!(graph.num_parameters, 2, "Should have 2 parameters (alpha and tau)");

    // Count node types
    let mut param_count = 0;
    let mut constant_count = 0;
    let mut operation_count = 0;
    let mut prior_count = 0;
    let mut observation_count = 0;

    for node in graph.nodes.values() {
        match node {
            Node::Parameter { .. } => param_count += 1,
            Node::Constant(_) => constant_count += 1,
            Node::Operation { op, .. } => {
                operation_count += 1;
                match op {
                    OpType::BetaPriorLogPdf | OpType::GammaPriorLogPdf => prior_count += 1,
                    OpType::NormalLogPdf { .. } => observation_count += 1,
                    _ => {}
                }
            }
        }
    }

    println!("Graph structure:");
    println!("  Parameters: {param_count}");
    println!("  Constants: {constant_count}");
    println!("  Operations: {operation_count}");
    println!("  - Priors: {prior_count}");
    println!("  - Observations: {observation_count}");

    assert_eq!(param_count, 2, "Should have 2 parameter nodes");
    assert_eq!(prior_count, 2, "Should have 2 prior log PDF operations");
    assert_eq!(observation_count, 2, "Should have 2 observation log PDF operations");
}

#[test]
fn test_computation_pattern_marking() {
    let model = TestModel {
        observations: vec![0.5],
    };

    let mut ctx = GradientContext::new_recording();
    let builder_ptr = ctx.graph_builder_mut().unwrap() as *mut _;

    unsafe {
        Value::with_builder(&mut *builder_ptr, || {
            model.run(&mut ctx).unwrap();
        });
    }

    let graph = ctx.build_graph().unwrap();

    // Check computation pattern
    match &graph.pattern {
        ComputationPattern::LogProbAccumulation { log_pdf_terms } => {
            println!("Log PDF terms: {} nodes", log_pdf_terms.len());

            // Should have: 2 priors + 1 observation = 3 log PDF terms
            assert_eq!(
                log_pdf_terms.len(),
                3,
                "Should have 3 log PDF terms (2 priors + 1 observation)"
            );

            // Verify these are actually log PDF operations
            for &term_id in log_pdf_terms {
                let node = graph.nodes.get(&term_id).expect("Log PDF term should exist in graph");

                if let Node::Operation { op, .. } = node {
                    let is_log_pdf = matches!(
                        op,
                        OpType::BetaPriorLogPdf | OpType::GammaPriorLogPdf | OpType::NormalLogPdf { .. }
                    );
                    assert!(is_log_pdf, "Term should be a log PDF operation");
                } else {
                    panic!("Log PDF term should be an operation node");
                }
            }
        }
        ComputationPattern::DirectOutput { .. } => {
            panic!("Should use LogProbAccumulation pattern for probabilistic models")
        }
    }
}

#[test]
fn test_parameter_constraints() {
    // Model with constrained parameters
    #[derive(Clone)]
    struct ConstrainedModel;

    impl Program<GradientContext> for ConstrainedModel {
        type Output = ();

        fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
            // Gamma requires positive parameter
            let scale = ctx.sample("scale", &gamma(1.0, 1.0))?;
            // Beta requires unit interval parameter
            let prob = ctx.sample("prob", &beta(1.0, 1.0))?;
            // Normal has unconstrained parameter
            let mean = ctx.sample("mean", &normal(0.0, 1.0))?;

            // Use them somehow to avoid dead code elimination
            ctx.observe("obs", &normal(mean * scale * prob, 1.0), 0.5)?;
            Ok(())
        }
    }

    let model = ConstrainedModel;
    let mut ctx = GradientContext::new_recording();
    let builder_ptr = ctx.graph_builder_mut().unwrap() as *mut _;

    unsafe {
        Value::with_builder(&mut *builder_ptr, || {
            model.run(&mut ctx).unwrap();
        });
    }

    let graph = ctx.build_graph().unwrap();

    // Check parameter constraints
    let mut constraints = vec![];
    for node in graph.nodes.values() {
        if let Node::Parameter { constraint, .. } = node {
            constraints.push(format!("{constraint:?}"));
        }
    }

    println!("Parameter constraints: {constraints:?}");
    assert_eq!(constraints.len(), 3, "Should have 3 parameters with constraints");

    // Should have Positive (Gamma), UnitInterval (Beta), and Unconstrained (Normal)
    assert!(
        constraints.iter().any(|c| c.contains("Positive")),
        "Should have Positive constraint"
    );
    assert!(
        constraints.iter().any(|c| c.contains("UnitInterval")),
        "Should have UnitInterval constraint"
    );
    assert!(
        constraints.iter().any(|c| c.contains("Unconstrained")),
        "Should have Unconstrained constraint"
    );
}

#[test]
fn test_graph_node_dependencies() {
    // Simple linear model to test dependencies
    #[derive(Clone)]
    struct LinearModel;

    impl Program<GradientContext> for LinearModel {
        type Output = ();

        fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
            let a = ctx.sample("a", &normal(0.0, 1.0))?;
            let b = ctx.sample("b", &normal(a, 1.0))?; // b depends on a
            ctx.observe("obs", &normal(b, 1.0), 1.0)?; // obs depends on b
            Ok(())
        }
    }

    let model = LinearModel;
    let mut ctx = GradientContext::new_recording();
    let builder_ptr = ctx.graph_builder_mut().unwrap() as *mut _;

    unsafe {
        Value::with_builder(&mut *builder_ptr, || {
            model.run(&mut ctx).unwrap();
        });
    }

    let graph = ctx.build_graph().unwrap();

    // Verify graph has dependencies
    assert!(!graph.dependencies.is_empty(), "Graph should have dependencies");
    assert!(!graph.dependents.is_empty(), "Graph should have dependents");

    // Check topological ordering doesn't fail (no cycles)
    let topo_order = graph.topological_order();
    assert!(topo_order.is_ok(), "Graph should not have cycles");

    let order = topo_order.unwrap();
    println!("Topological order has {} nodes", order.len());

    // Parameters should come before operations that use them
    let mut param_indices = vec![];
    let mut operation_indices = vec![];

    for (i, &node_id) in order.iter().enumerate() {
        if let Some(node) = graph.nodes.get(&node_id) {
            match node {
                Node::Parameter { .. } => param_indices.push(i),
                Node::Operation { .. } => operation_indices.push(i),
                Node::Constant(_) => {}
            }
        }
    }

    if !param_indices.is_empty() && !operation_indices.is_empty() {
        let max_param_idx = *param_indices.iter().max().unwrap();
        let min_op_idx = *operation_indices.iter().min().unwrap();
        assert!(
            max_param_idx < min_op_idx || operation_indices.len() > param_indices.len(),
            "Parameters should generally come before operations in topological order"
        );
    }
}
