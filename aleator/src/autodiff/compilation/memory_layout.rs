//! Memory layout optimization for automatic differentiation.
//!
//! ## Design Philosophy
//!
//! This module implements efficient memory management for gradient computation.
//! We chose arena allocation over individual allocations because:
//! - **Cache locality**: Adjoints stored contiguously for better CPU cache utilization
//! - **Allocation speed**: Single allocation instead of many small ones
//! - **Memory reuse**: Reset and reuse the same memory across iterations
//!
//! ## Architecture Decisions
//!
//! 1. **`AdjointMemoryPool`**: Pre-allocated arena for gradient storage
//! 2. **`InlineAdjointStorage`**: Stack-allocated storage for small models (<32 params)
//! 3. **`MemoryLayoutOptimizer`**: Analyzes graph structure for optimal layout
//!
//! ## Trade-offs
//!
//! - **Fixed capacity**: Must estimate size upfront (we add 10% buffer)
//! - **No shrinking**: Memory not released until pool is dropped
//! - **Inline threshold**: 32 parameters chosen based on L1 cache line considerations

use super::graph::{ComputationGraph, GraphNode, NodeId};
use crate::autodiff::error::AutodiffError;
use fxhash::FxHashMap;
use std::alloc::{Layout, alloc, dealloc};
use std::ptr::NonNull;

/// Memory pool for efficient adjoint storage.
///
/// Uses arena allocation to minimize heap allocations and improve cache locality.
#[derive(Debug)]
pub struct AdjointMemoryPool {
    /// Raw memory buffer for adjoints.
    buffer: NonNull<f64>,
    /// Layout used for allocation.
    layout: Layout,
    /// Capacity in number of f64 values.
    capacity: usize,
    /// Number of currently allocated values.
    allocated: usize,
    /// Mapping from `NodeId` to buffer index.
    node_to_index: FxHashMap<NodeId, usize>,
}

unsafe impl Send for AdjointMemoryPool {}
unsafe impl Sync for AdjointMemoryPool {}

impl AdjointMemoryPool {
    /// Create a new memory pool with specified capacity.
    ///
    /// # Errors
    /// Returns error if capacity is zero or if memory allocation fails.
    pub fn new(capacity: usize) -> Result<Self, AutodiffError> {
        if capacity == 0 {
            return Err(AutodiffError::Graph(
                "Memory pool capacity must be non-zero".to_string(),
            ));
        }

        // Allocate aligned memory for f64 values
        let layout =
            Layout::array::<f64>(capacity).map_err(|e| AutodiffError::Graph(format!("Invalid memory layout: {e}")))?;

        let buffer = unsafe {
            let ptr = alloc(layout);
            if ptr.is_null() {
                return Err(AutodiffError::Graph("Memory allocation failed".to_string()));
            }
            #[allow(clippy::cast_ptr_alignment)] // Alignment guaranteed by Layout::array::<f64>
            NonNull::new_unchecked(ptr.cast::<f64>())
        };

        // Zero-initialize the buffer
        unsafe {
            std::ptr::write_bytes(buffer.as_ptr(), 0, capacity);
        }

        Ok(Self {
            buffer,
            layout,
            capacity,
            allocated: 0,
            node_to_index: FxHashMap::default(),
        })
    }

    /// Allocate space for a node's adjoint value.
    ///
    /// # Errors
    /// Returns error if the memory pool capacity is exhausted.
    pub fn allocate_adjoint(&mut self, node_id: NodeId) -> Result<usize, AutodiffError> {
        if self.allocated >= self.capacity {
            return Err(AutodiffError::Graph(format!(
                "Memory pool exhausted: {} values allocated, capacity {}",
                self.allocated, self.capacity
            )));
        }

        let index = self.allocated;
        self.node_to_index.insert(node_id, index);
        self.allocated = self.allocated.saturating_add(1);
        Ok(index)
    }

    /// Get mutable reference to adjoint value for a node.
    pub fn get_adjoint_mut(&mut self, node_id: NodeId) -> Option<&mut f64> {
        self.node_to_index.get(&node_id).and_then(|&index| {
            if index < self.capacity {
                unsafe { Some(&mut *self.buffer.as_ptr().add(index)) }
            } else {
                None
            }
        })
    }

    /// Get reference to adjoint value for a node.
    pub fn get_adjoint(&self, node_id: NodeId) -> Option<f64> {
        self.node_to_index.get(&node_id).and_then(|&index| {
            if index < self.capacity {
                unsafe { Some(*self.buffer.as_ptr().add(index)) }
            } else {
                None
            }
        })
    }

    /// Set adjoint value for a node.
    ///
    /// # Errors
    /// Returns error if the node index is invalid.
    pub fn set_adjoint(&mut self, node_id: NodeId, value: f64) -> Result<(), AutodiffError> {
        if let Some(&index) = self.node_to_index.get(&node_id) {
            if index < self.capacity {
                unsafe {
                    *self.buffer.as_ptr().add(index) = value;
                }
                Ok(())
            } else {
                Err(AutodiffError::Graph(format!("Invalid index for node {node_id}")))
            }
        } else {
            // Auto-allocate if not present
            let index = self.allocate_adjoint(node_id)?;
            unsafe {
                *self.buffer.as_ptr().add(index) = value;
            }
            Ok(())
        }
    }

    /// Accumulate gradient into adjoint value.
    ///
    /// # Errors
    /// Returns error if the node index is invalid.
    pub fn accumulate_adjoint(&mut self, node_id: NodeId, gradient: f64) -> Result<(), AutodiffError> {
        if let Some(&index) = self.node_to_index.get(&node_id) {
            if index < self.capacity {
                unsafe {
                    *self.buffer.as_ptr().add(index) += gradient;
                }
                Ok(())
            } else {
                Err(AutodiffError::Graph(format!("Invalid index for node {node_id}")))
            }
        } else {
            // Auto-allocate if not present
            self.set_adjoint(node_id, gradient)
        }
    }

    /// Clear all adjoint values to zero.
    pub fn clear(&mut self) {
        unsafe {
            std::ptr::write_bytes(self.buffer.as_ptr(), 0, self.allocated);
        }
    }

    /// Reset the pool, clearing all allocations.
    pub fn reset(&mut self) {
        self.clear();
        self.node_to_index.clear();
        self.allocated = 0;
    }

    /// Get memory usage statistics.
    pub fn memory_stats(&self) -> MemoryStats {
        MemoryStats {
            #[allow(clippy::arithmetic_side_effects)] // Guaranteed no overflow for reasonable sizes
            capacity_bytes: self.capacity * std::mem::size_of::<f64>(),
            #[allow(clippy::arithmetic_side_effects)] // Guaranteed no overflow for reasonable sizes
            allocated_bytes: self.allocated * std::mem::size_of::<f64>(),
            utilization: self.allocated as f64 / self.capacity as f64,
        }
    }
}

impl Drop for AdjointMemoryPool {
    fn drop(&mut self) {
        unsafe {
            dealloc(self.buffer.as_ptr().cast::<u8>(), self.layout);
        }
    }
}

/// Memory usage statistics.
#[derive(Debug, Clone)]
pub struct MemoryStats {
    /// Total capacity in bytes.
    pub capacity_bytes: usize,
    /// Currently allocated bytes.
    pub allocated_bytes: usize,
    /// Memory utilization ratio (0.0 to 1.0).
    pub utilization: f64,
}

/// Optimized memory layout for computation graphs.
///
/// Analyzes graph structure to determine optimal memory allocation strategy.
pub struct MemoryLayoutOptimizer {
    graph: ComputationGraph,
}

impl MemoryLayoutOptimizer {
    /// Create a new memory layout optimizer.
    pub fn new(graph: ComputationGraph) -> Self {
        Self { graph }
    }

    /// Analyze graph and create optimized memory pool.
    ///
    /// # Errors
    /// Returns error if memory pool creation fails.
    pub fn create_optimized_pool(&self) -> Result<AdjointMemoryPool, AutodiffError> {
        let capacity = self.estimate_memory_requirements();
        AdjointMemoryPool::new(capacity)
    }

    /// Estimate memory requirements based on graph structure.
    fn estimate_memory_requirements(&self) -> usize {
        // Count nodes that need adjoint storage
        let mut nodes_needing_adjoints: usize = 0;

        for node_id in 0..self.graph.len() {
            let node_id = NodeId::new(node_id as u32);
            if let Some(node) = self.graph.get_node(node_id) {
                // All nodes except constants need adjoint storage
                if !matches!(node, GraphNode::Constant { .. }) {
                    nodes_needing_adjoints = nodes_needing_adjoints.saturating_add(1);
                }
            }
        }

        // Add some buffer for safety (10% extra)
        #[allow(clippy::arithmetic_side_effects)] // Reasonable sizes, no overflow risk
        let capacity = (nodes_needing_adjoints as f64 * 1.1) as usize;
        capacity.saturating_add(1)
    }

    /// Create a memory layout plan for efficient access patterns.
    pub fn create_layout_plan(&self) -> LayoutPlan {
        let topological_order = self.graph.topological_order();

        // Group nodes by type for better cache locality
        let mut parameter_nodes = Vec::new();
        let mut operation_nodes = Vec::new();
        let mut distribution_nodes = Vec::new();

        for &node_id in topological_order {
            if let Some(node) = self.graph.get_node(node_id) {
                match node {
                    GraphNode::Parameter { .. } => parameter_nodes.push(node_id),
                    GraphNode::Binary { .. } | GraphNode::Unary { .. } | GraphNode::Ternary { .. } => {
                        operation_nodes.push(node_id);
                    }
                    GraphNode::Distribution { .. } | GraphNode::SufficientStats { .. } => {
                        distribution_nodes.push(node_id);
                    }
                    GraphNode::Constant { .. } => {} // Constants don't need adjoints
                }
            }
        }

        LayoutPlan {
            parameter_nodes,
            operation_nodes,
            distribution_nodes,
            total_nodes: self.graph.len(),
        }
    }
}

/// Memory layout plan for optimized access patterns.
#[derive(Debug)]
pub struct LayoutPlan {
    /// Parameter nodes (accessed frequently).
    pub parameter_nodes: Vec<NodeId>,
    /// Operation nodes (intermediate computations).
    pub operation_nodes: Vec<NodeId>,
    /// Distribution nodes (output nodes).
    pub distribution_nodes: Vec<NodeId>,
    /// Total number of nodes in graph.
    pub total_nodes: usize,
}

/// Inline storage optimization for small graphs.
///
/// For graphs with ≤32 parameters, use stack allocation for zero-cost adjoints.
#[derive(Debug)]
pub struct InlineAdjointStorage {
    /// Inline storage for small graphs.
    inline_buffer: [f64; 32],
    /// Number of values stored.
    size: usize,
    /// Mapping from `NodeId` to inline buffer index.
    node_to_index: FxHashMap<NodeId, usize>,
}

impl InlineAdjointStorage {
    /// Create new inline storage.
    pub fn new() -> Self {
        Self {
            inline_buffer: [0.0; 32],
            size: 0,
            node_to_index: FxHashMap::default(),
        }
    }

    /// Check if a node can be stored inline.
    pub fn can_store(&self) -> bool {
        self.size < 32
    }

    /// Store adjoint value inline.
    ///
    /// # Errors
    /// Returns error if inline storage is full.
    pub fn store(&mut self, node_id: NodeId, value: f64) -> Result<(), AutodiffError> {
        if !self.can_store() {
            return Err(AutodiffError::Graph("Inline storage full".to_string()));
        }

        let index = self.size;
        // SAFETY: Index guaranteed to be < 32 by can_store check
        unsafe {
            *self.inline_buffer.get_unchecked_mut(index) = value;
        }
        self.node_to_index.insert(node_id, index);
        self.size = self.size.saturating_add(1);
        Ok(())
    }

    /// Get adjoint value.
    pub fn get(&self, node_id: NodeId) -> Option<f64> {
        self.node_to_index
            .get(&node_id)
            .and_then(|&index| self.inline_buffer.get(index).copied())
    }

    /// Accumulate gradient.
    ///
    /// # Errors
    /// Returns error if storage is full and cannot store new value.
    pub fn accumulate(&mut self, node_id: NodeId, gradient: f64) -> Result<(), AutodiffError> {
        if let Some(&index) = self.node_to_index.get(&node_id) {
            // SAFETY: Index validated by node_to_index lookup
            if let Some(val) = self.inline_buffer.get_mut(index) {
                *val += gradient;
            }
            Ok(())
        } else if self.can_store() {
            self.store(node_id, gradient)
        } else {
            Err(AutodiffError::Graph("Cannot accumulate: storage full".to_string()))
        }
    }

    /// Clear all values.
    pub fn clear(&mut self) {
        self.inline_buffer.fill(0.0);
    }

    /// Reset storage.
    pub fn reset(&mut self) {
        self.clear();
        self.node_to_index.clear();
        self.size = 0;
    }
}

impl Default for InlineAdjointStorage {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing, clippy::panic)]
    use super::*;
    use crate::autodiff::compilation::graph_builder::GraphBuilder;

    #[test]
    fn test_memory_pool_allocation() {
        let mut pool = AdjointMemoryPool::new(10).unwrap();

        // Allocate some adjoints
        let node1 = NodeId::new(0);
        let node2 = NodeId::new(1);

        pool.set_adjoint(node1, 1.5).unwrap();
        pool.set_adjoint(node2, 2.5).unwrap();

        assert_eq!(pool.get_adjoint(node1), Some(1.5));
        assert_eq!(pool.get_adjoint(node2), Some(2.5));

        // Test accumulation
        pool.accumulate_adjoint(node1, 0.5).unwrap();
        assert_eq!(pool.get_adjoint(node1), Some(2.0));
    }

    #[test]
    fn test_memory_pool_clear() {
        let mut pool = AdjointMemoryPool::new(5).unwrap();

        let node = NodeId::new(0);
        pool.set_adjoint(node, 3.0).unwrap();
        assert_eq!(pool.get_adjoint(node), Some(3.0));

        pool.clear();
        assert_eq!(pool.get_adjoint(node), Some(0.0));
    }

    #[test]
    fn test_inline_storage() {
        let mut storage = InlineAdjointStorage::new();

        let node1 = NodeId::new(0);
        let node2 = NodeId::new(1);

        storage.store(node1, 1.0).unwrap();
        storage.store(node2, 2.0).unwrap();

        assert_eq!(storage.get(node1), Some(1.0));
        assert_eq!(storage.get(node2), Some(2.0));

        storage.accumulate(node1, 0.5).unwrap();
        assert_eq!(storage.get(node1), Some(1.5));
    }

    #[test]
    fn test_memory_layout_optimizer() {
        let mut builder = GraphBuilder::new();

        // Build a simple graph
        let x = builder.add_parameter(0, super::super::graph::Transform::Identity, false);
        let y = builder.add_parameter(1, super::super::graph::Transform::Identity, false);
        let z = builder.add(x, y);
        let const_val = builder.add_constant(2.0);
        let _result = builder.mul(z, const_val);

        let graph = builder.build().unwrap();
        let optimizer = MemoryLayoutOptimizer::new(graph);

        let pool = optimizer.create_optimized_pool().unwrap();
        let stats = pool.memory_stats();

        assert!(stats.capacity_bytes > 0);
        assert_eq!(stats.allocated_bytes, 0); // Nothing allocated yet

        let plan = optimizer.create_layout_plan();
        assert_eq!(plan.parameter_nodes.len(), 2); // Two parameters
        assert!(!plan.operation_nodes.is_empty()); // Some operations
    }

    #[test]
    fn test_memory_pool_capacity() {
        let mut pool = AdjointMemoryPool::new(2).unwrap();

        pool.set_adjoint(NodeId::new(0), 1.0).unwrap();
        pool.set_adjoint(NodeId::new(1), 2.0).unwrap();

        // Should fail when exceeding capacity
        let result = pool.set_adjoint(NodeId::new(2), 3.0);
        assert!(result.is_err());
    }
}
