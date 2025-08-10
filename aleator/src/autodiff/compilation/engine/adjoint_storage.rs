//! Storage for adjoint values (gradients) during backward pass.
//!
//! This module provides optimized storage for gradients, choosing between
//! inline storage for small graphs and heap allocation for large graphs.

use crate::autodiff::compilation::graph::{ComputationGraph, NodeId};
use crate::autodiff::compilation::memory_layout::{AdjointMemoryPool, InlineAdjointStorage};
use crate::autodiff::error::AutodiffError;

/// Memory strategy for adjoint storage.
#[derive(Debug)]
#[allow(clippy::large_enum_variant)] // Deliberate: inline storage is hot path, box would hurt performance
pub enum AdjointStorage {
    /// Inline storage for small graphs (≤32 parameters).
    Inline(InlineAdjointStorage),
    /// Heap-allocated storage for large graphs.
    Pool(AdjointMemoryPool),
}

impl AdjointStorage {
    /// Create appropriate storage based on graph size.
    pub fn new(graph: &ComputationGraph) -> Result<Self, AutodiffError> {
        let num_nodes = graph.len();
        if num_nodes <= 32 {
            Ok(Self::Inline(InlineAdjointStorage::new()))
        } else {
            Ok(Self::Pool(AdjointMemoryPool::new(num_nodes)?))
        }
    }

    /// Accumulate gradient for a node.
    pub fn accumulate(&mut self, node_id: NodeId, gradient: f64) -> Result<(), AutodiffError> {
        match self {
            Self::Inline(storage) => storage.accumulate(node_id, gradient),
            Self::Pool(pool) => {
                // First ensure the node has been allocated
                if pool.get_adjoint(node_id).is_none() {
                    pool.allocate_adjoint(node_id)?;
                }
                pool.accumulate_adjoint(node_id, gradient)
            }
        }
    }

    /// Get accumulated gradient for a node.
    pub fn get(&self, node_id: NodeId) -> Option<f64> {
        match self {
            Self::Inline(storage) => storage.get(node_id),
            Self::Pool(pool) => pool.get_adjoint(node_id),
        }
    }

    /// Clear all gradients.
    pub fn clear(&mut self) {
        match self {
            Self::Inline(storage) => storage.clear(),
            Self::Pool(pool) => pool.clear(),
        }
    }
}
