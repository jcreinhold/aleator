//! Phase 3: Graph Optimization Tests
//!
//! These tests verify that the graph optimizer correctly handles:
//! - Preserving log PDF terms in the computation pattern
//! - Updating node references when nodes are merged or removed
//! - Maintaining graph integrity after optimization

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator_autodiff::api::Value;
use aleator_autodiff::compiler::algorithms::reverse_mode::optimize::{GraphOptimizer, OptimizerConfig};
use aleator_autodiff::compiler::shared::ir::{ComputationPattern, Constraint, GraphBuilder, OpType};
use aleator_autodiff::{GradientContext, api::distributions::normal};
use aleator_core::{ContextError, Program};

#[test]
fn test_optimizer_preserves_log_pdf_terms() {
    // Create a graph with log PDF terms
    let mut builder = GraphBuilder::new();

    // Add parameters
    let p1 = builder.add_parameter(0, Constraint::Unconstrained);
    let p2 = builder.add_parameter(1, Constraint::Unconstrained);

    // Add constants
    let zero = builder.add_constant(0.0);
    let one = builder.add_constant(1.0);

    // Add prior log PDFs
    let prior1 = builder.add_operation(OpType::NormalPriorLogPdf, vec![p1, zero, one]);
    let prior2 = builder.add_operation(OpType::NormalPriorLogPdf, vec![p2, zero, one]);

    // Mark them as log PDF terms
    builder.mark_as_log_pdf_term(prior1);
    builder.mark_as_log_pdf_term(prior2);

    let mut graph = builder.build().unwrap();

    // Verify initial state
    match &graph.pattern {
        ComputationPattern::LogProbAccumulation { log_pdf_terms } => {
            assert_eq!(
                log_pdf_terms.len(),
                2,
                "Should have 2 log PDF terms before optimization"
            );
            assert!(log_pdf_terms.contains(&prior1));
            assert!(log_pdf_terms.contains(&prior2));
        }
        ComputationPattern::DirectOutput { .. } => panic!("Expected LogProbAccumulation pattern"),
    }

    // Run optimizer
    let optimizer = GraphOptimizer::with_config(OptimizerConfig::default());
    let stats = optimizer.optimize(&mut graph);
    println!(
        "Optimization stats: {} total optimizations",
        stats.total_optimizations()
    );

    // Verify pattern is still valid after optimization
    match &graph.pattern {
        ComputationPattern::LogProbAccumulation { log_pdf_terms } => {
            // Log PDF terms should still exist (or be properly remapped)
            assert!(
                !log_pdf_terms.is_empty(),
                "Should still have log PDF terms after optimization"
            );

            // Verify all referenced nodes exist
            for &term in log_pdf_terms {
                assert!(
                    graph.nodes.contains_key(&term),
                    "Log PDF term {term:?} should exist in optimized graph"
                );
            }
        }
        ComputationPattern::DirectOutput { .. } => panic!("Pattern should remain LogProbAccumulation"),
    }
}

#[test]
fn test_optimizer_merges_duplicate_constants() {
    let mut builder = GraphBuilder::new();

    // Add duplicate constants
    let c1 = builder.add_constant(1.0);
    let c2 = builder.add_constant(1.0); // Duplicate
    let _ = builder.add_constant(2.0);

    // Add a parameter and operations using the constants
    let p = builder.add_parameter(0, Constraint::Unconstrained);
    let op1 = builder.add_operation(OpType::Add, vec![p, c1]);
    let op2 = builder.add_operation(OpType::Add, vec![p, c2]);

    // Mark as log PDF terms to test reference updates
    builder.mark_as_log_pdf_term(op1);
    builder.mark_as_log_pdf_term(op2);

    let mut graph = builder.build().unwrap();
    let initial_node_count = graph.nodes.len();

    // Run constant folding
    let optimizer = GraphOptimizer::with_config(OptimizerConfig::minimal());
    let stats = optimizer.optimize(&mut graph);

    println!("Merged {} constants", stats.constants_folded);
    println!("Nodes: {} -> {}", initial_node_count, graph.nodes.len());

    // Graph should have fewer nodes (c2 merged with c1)
    assert!(
        graph.nodes.len() < initial_node_count,
        "Should have fewer nodes after merging duplicate constants"
    );

    // Verify pattern references are updated
    match &graph.pattern {
        ComputationPattern::LogProbAccumulation { log_pdf_terms } => {
            for &term in log_pdf_terms {
                assert!(
                    graph.nodes.contains_key(&term),
                    "Term {term:?} should exist after optimization"
                );
            }
        }
        ComputationPattern::DirectOutput { .. } => panic!("Expected LogProbAccumulation"),
    }
}

#[test]
fn test_optimizer_removes_dead_code() {
    let mut builder = GraphBuilder::new();

    // Add nodes
    let p = builder.add_parameter(0, Constraint::Unconstrained);
    let c1 = builder.add_constant(1.0);
    let c2 = builder.add_constant(2.0);

    // Create a used operation
    let used_op = builder.add_operation(OpType::Add, vec![p, c1]);
    builder.mark_as_log_pdf_term(used_op);

    // Create an unused operation (dead code)
    let _unused_op = builder.add_operation(OpType::Mul, vec![p, c2]);
    // Don't mark it as output - it's dead code

    let mut graph = builder.build().unwrap();
    let initial_node_count = graph.nodes.len();

    // Run dead code elimination
    let optimizer = GraphOptimizer::with_config(OptimizerConfig::default());
    let stats = optimizer.optimize(&mut graph);

    println!("Removed {} dead nodes", stats.dead_nodes_removed);

    // Should have removed the unused operation
    assert!(stats.dead_nodes_removed > 0, "Should remove dead nodes");
    assert!(
        graph.nodes.len() < initial_node_count,
        "Graph should be smaller after DCE"
    );

    // Used operation should still exist
    assert!(
        graph.nodes.contains_key(&used_op),
        "Used operation should not be removed"
    );
}

#[test]
fn test_pattern_integrity_after_cse() {
    // Test that Common Subexpression Elimination updates patterns correctly
    let mut builder = GraphBuilder::new();

    let p = builder.add_parameter(0, Constraint::Unconstrained);
    let c = builder.add_constant(1.0);

    // Create duplicate operations
    let op1 = builder.add_operation(OpType::Add, vec![p, c]);
    let op2 = builder.add_operation(OpType::Add, vec![p, c]); // Exact duplicate

    // Mark both as log PDF terms
    builder.mark_as_log_pdf_term(op1);
    builder.mark_as_log_pdf_term(op2);

    let mut graph = builder.build().unwrap();

    // Verify initial state
    match &graph.pattern {
        ComputationPattern::LogProbAccumulation { log_pdf_terms } => {
            assert_eq!(log_pdf_terms.len(), 2, "Should start with 2 terms");
        }
        ComputationPattern::DirectOutput { .. } => panic!("Expected LogProbAccumulation"),
    }

    // Run CSE
    let optimizer = GraphOptimizer::with_config(OptimizerConfig::aggressive());
    let stats = optimizer.optimize(&mut graph);

    println!("CSE merges: {}", stats.cse_merges);

    // After CSE, duplicates should be merged
    match &graph.pattern {
        ComputationPattern::LogProbAccumulation { log_pdf_terms } => {
            // Both references should now point to the same node
            // or one should be removed
            for &term in log_pdf_terms {
                assert!(
                    graph.nodes.contains_key(&term),
                    "All pattern references should be valid after CSE"
                );
            }
        }
        ComputationPattern::DirectOutput { .. } => panic!("Pattern should remain LogProbAccumulation"),
    }
}

#[test]
fn test_complex_model_optimization() {
    // Test with a real model
    #[derive(Clone)]
    struct ComplexModel;

    impl Program<GradientContext> for ComplexModel {
        type Output = ();

        fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
            // Multiple parameters with the same prior
            let a = ctx.sample("a", &normal(0.0, 1.0))?;
            let b = ctx.sample("b", &normal(0.0, 1.0))?; // Same prior parameters
            let c = ctx.sample("c", &normal(1.0, 2.0))?; // Different prior

            // Some computation
            let sum = a + b;
            let product = sum * c;

            // Multiple observations
            ctx.observe("obs1", &normal(product, 1.0), 1.5)?;
            ctx.observe("obs2", &normal(product, 1.0), 1.5)?; // Duplicate observation

            Ok(())
        }
    }

    let model = ComplexModel;
    let mut ctx = GradientContext::new_recording();
    let builder_ptr = ctx.graph_builder_mut().unwrap() as *mut _;

    unsafe {
        Value::with_builder(&mut *builder_ptr, || {
            model.run(&mut ctx).unwrap();
        });
    }

    let mut graph = ctx.build_graph().unwrap();
    let initial_nodes = graph.nodes.len();

    // Get initial pattern info
    let initial_terms = match &graph.pattern {
        ComputationPattern::LogProbAccumulation { log_pdf_terms } => log_pdf_terms.len(),
        ComputationPattern::DirectOutput { .. } => panic!("Expected LogProbAccumulation"),
    };

    println!("Before optimization: {initial_nodes} nodes, {initial_terms} log PDF terms");

    // Optimize
    let optimizer = GraphOptimizer::with_config(OptimizerConfig::aggressive());
    let stats = optimizer.optimize(&mut graph);

    let final_nodes = graph.nodes.len();
    let final_terms = match &graph.pattern {
        ComputationPattern::LogProbAccumulation { log_pdf_terms } => log_pdf_terms.len(),
        ComputationPattern::DirectOutput { .. } => panic!("Expected LogProbAccumulation"),
    };

    println!("After optimization: {final_nodes} nodes, {final_terms} log PDF terms");
    println!("Optimization stats:");
    println!("  Constants folded: {}", stats.constants_folded);
    println!("  Dead nodes removed: {}", stats.dead_nodes_removed);
    println!("  CSE merges: {}", stats.cse_merges);

    // Graph should be smaller but still valid
    assert!(
        final_nodes <= initial_nodes,
        "Optimization shouldn't increase graph size"
    );

    // Validate the graph
    assert!(graph.validate().is_ok(), "Optimized graph should be valid");

    // All pattern references should be valid
    match &graph.pattern {
        ComputationPattern::LogProbAccumulation { log_pdf_terms } => {
            for &term in log_pdf_terms {
                assert!(
                    graph.nodes.contains_key(&term),
                    "All log PDF terms should exist after optimization"
                );
            }
        }
        ComputationPattern::DirectOutput { .. } => panic!("Pattern should remain LogProbAccumulation"),
    }
}
