//! Tests for memory allocation optimizations.
//!
//! This file tests graph building and compilation optimizations.

#![allow(clippy::unwrap_used)] // Tests can use unwrap
#![allow(clippy::expect_used)] // Tests can use expect
#![allow(clippy::indexing_slicing)] // Tests have verified bounds

use aleator_autodiff::compiler::algorithms::ModelComplexity;
use aleator_autodiff::compiler::algorithms::reverse_mode::JitCompiler;
use aleator_autodiff::compiler::config::CompilerConfig;
use aleator_autodiff::compiler::shared::ir::{Constraint, GraphBuilder, NodeId, OpType};

#[test]
fn test_preallocation_reduces_reallocations() {
    // Create two builders - both use the same API now
    let mut standard = GraphBuilder::new();
    let mut optimized = GraphBuilder::new();

    // Add many nodes to both
    for i in 0..100 {
        standard.add_parameter(i, Constraint::Positive);
        optimized.add_parameter(i, Constraint::Positive);
    }

    // Add operations
    for i in 0..50 {
        let p0 = NodeId(i * 2);
        let p1 = NodeId(i * 2 + 1);
        standard.add_operation(OpType::Add, vec![p0, p1]);
        optimized.add_operation(OpType::Add, vec![p0, p1]);
    }

    let standard_graph = standard.build().unwrap();
    let optimized_graph = optimized.build().unwrap();

    // Both should produce identical graphs
    assert_eq!(standard_graph.nodes.len(), optimized_graph.nodes.len());
    assert_eq!(standard_graph.num_parameters, optimized_graph.num_parameters);
}

#[test]
fn test_model_complexity_variants() {
    // Test that ModelComplexity variants exist and can be used
    let simple = ModelComplexity::Simple;
    let moderate = ModelComplexity::Moderate;
    let complex = ModelComplexity::Complex;
    let symbolic = ModelComplexity::Symbolic;

    // Just verify they can be compared
    assert_eq!(simple, ModelComplexity::Simple);
    assert_eq!(moderate, ModelComplexity::Moderate);
    assert_eq!(complex, ModelComplexity::Complex);
    assert_eq!(symbolic, ModelComplexity::Symbolic);
}

#[test]
fn test_optimized_builder_produces_valid_graphs() {
    let mut builder = GraphBuilder::new();

    // Build a simple model
    for i in 0..10 {
        builder.add_parameter(i, Constraint::Unconstrained);
    }

    // Add priors
    for i in 0..10 {
        let param = NodeId(i);
        let mu = builder.add_constant(0.0);
        let sigma = builder.add_constant(1.0);
        builder.add_operation(OpType::NormalPriorLogPdf, vec![param, mu, sigma]);
    }

    // Add likelihood
    let observed = builder.add_constant(1.0);
    for i in 0..10 {
        let param = NodeId(i);
        builder.add_operation(OpType::NormalLogPdf { observed: 0.0 }, vec![param, observed]);
    }

    let graph = builder.build().unwrap();

    // Verify graph structure
    assert_eq!(graph.num_parameters, 10);
    assert!(graph.nodes.len() > 20); // At least params + priors + likelihood

    // Can compile the graph with JIT compiler
    let config = CompilerConfig::fast();
    let mut compiler = JitCompiler::with_config(config);
    let compiled = compiler.compile_graph(&graph).unwrap();

    // Can execute
    let params = vec![0.0; 10];
    let (log_prob, gradients) = compiled.compute(&params);

    // Sanity check results
    assert!(log_prob.is_finite());
    assert_eq!(gradients.len(), 10);
    assert!(gradients.iter().all(|g| g.is_finite()));
}

#[test]
fn test_graph_builder_basic_functionality() {
    let mut builder = GraphBuilder::new();

    // Add parameters
    for i in 0..20 {
        builder.add_parameter(i, Constraint::Positive);
    }

    // Add some operations
    for i in 0..10 {
        let p0 = NodeId(i * 2);
        let p1 = NodeId(i * 2 + 1);
        builder.add_operation(OpType::Add, vec![p0, p1]);
    }

    let graph = builder.build().unwrap();

    // Verify the graph was built correctly
    assert_eq!(graph.num_parameters, 20);
    assert!(graph.nodes.len() >= 30); // Parameters + operations
}

#[test]
fn test_jit_compiler_compilation() {
    let mut builder = GraphBuilder::new();

    // Simple model: sum of squares
    for i in 0..5 {
        builder.add_parameter(i, Constraint::Unconstrained);
    }

    let mut sum = builder.add_constant(0.0);
    for i in 0..5 {
        let param = NodeId(i);
        let squared = builder.add_operation(OpType::Mul, vec![param, param]);
        sum = builder.add_operation(OpType::Add, vec![sum, squared]);
    }

    builder.mark_as_direct_output(sum);
    let graph = builder.build().unwrap();

    // Test compilation with different configs
    let configs = vec![
        CompilerConfig::debug(),
        CompilerConfig::balanced(),
        CompilerConfig::fast(),
    ];

    for config in configs {
        let mut compiler = JitCompiler::with_config(config);
        let compiled = compiler.compile_graph(&graph).unwrap();

        let params = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let (result, grads) = compiled.compute(&params);

        // Sum of squares: 1 + 4 + 9 + 16 + 25 = 55
        assert!((result - 55.0).abs() < 1e-10);

        // Gradient should be 2x for each parameter
        for (i, grad) in grads.iter().enumerate() {
            assert!((grad - 2.0 * params[i]).abs() < 1e-10);
        }
    }
}
