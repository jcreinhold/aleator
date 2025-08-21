//! Basic integration tests for vertical slice architecture.
//!
//! These tests verify basic functionality of the slices without
//! getting into complex model building.

#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator_autodiff::compiler::algorithms::{AlgorithmSelector, ModelComplexity};
use aleator_autodiff::compiler::shared::ir::{Constraint, GraphBuilder, OpType};

/// Test that we can create different slice configurations
#[test]
fn test_slice_creation() {
    use aleator_autodiff::compiler::algorithms::reverse_mode::{ReverseModeAlgorithm, ReverseModeConfig};
    use aleator_autodiff::compiler::algorithms::tape_based::{TapeBasedAlgorithm, TapeConfig};

    // Create tape-based slice
    let tape_config = TapeConfig::default();
    let _tape_slice = TapeBasedAlgorithm::new(tape_config);

    // Create reverse-mode slice
    let reverse_config = ReverseModeConfig::default();
    let _reverse_slice = ReverseModeAlgorithm::new(reverse_config);
}

/// Test slice selector creation
#[test]
fn test_slice_selector_creation() {
    let selector = AlgorithmSelector::default();

    // Test querying for different complexities
    let _ = selector.select(ModelComplexity::Simple);
    let _ = selector.select(ModelComplexity::Moderate);
    let _ = selector.select(ModelComplexity::Complex);
}

/// Test basic tape operations
#[test]
fn test_tape_basic_operations() {
    use aleator_autodiff::compiler::algorithms::tape_based::TapeBuilder;

    let mut builder = TapeBuilder::new();

    // Add a parameter with value
    let x = builder.parameter(0, Constraint::Unconstrained, 2.0);

    // Add a constant
    let two = builder.constant(2.0);

    // Add an operation
    let _result = builder.operation(OpType::Mul, vec![x, two]).unwrap();

    let tape = builder.build();
    assert!(!tape.operations.is_empty());
}

/// Test graph builder functionality
#[test]
fn test_graph_builder() {
    let mut builder = GraphBuilder::new();

    // Add nodes
    let x = builder.add_parameter(0, Constraint::Unconstrained);
    let c = builder.add_constant(5.0);
    let _y = builder.add_operation(OpType::Add, vec![x, c]);

    // Build graph
    let graph = builder.build().unwrap();
    assert_eq!(graph.num_parameters, 1);
    // Graph builder tracks nodes even without explicit output marking
    assert!(!graph.nodes.is_empty());
}

// Test constraint transformations - commented out until Transform API is finalized
// #[test]
// fn test_constraint_transforms() {
//     // TODO: Test constraint transforms once API is stable
// }

/// Test memory pool functionality
#[test]
fn test_memory_pool() {
    use aleator_autodiff::compiler::runtime::memory::{MemoryPool, PoolConfig};

    use std::sync::Arc;
    let config = PoolConfig::default();
    let pool = Arc::new(MemoryPool::with_config(config));

    // Acquire and release workspaces
    {
        let mut ws1 = pool.acquire();
        ws1.resize_gradients(10);
        assert_eq!(ws1.gradients.len(), 10);
    } // workspace returned to pool

    // Should reuse the workspace
    {
        let ws2 = pool.acquire();
        assert!(ws2.gradients.capacity() >= 10);
    }
}

/// Test function cache creation
#[test]
fn test_function_cache() {
    use aleator_autodiff::compiler::runtime::cache::{FunctionCache, ModelSignature};

    let cache = FunctionCache::new(1024 * 1024); // 1MB cache

    // Test signature creation
    let sig1 = ModelSignature::new(5, 12345);
    let sig2 = ModelSignature::new(5, 12345);
    assert_eq!(sig1, sig2);

    // Test cache operations (without actual compiled functions)
    let result = cache.get(&sig1);
    assert!(result.is_none());
    assert_eq!(cache.stats().misses.load(std::sync::atomic::Ordering::Relaxed), 1);
}
