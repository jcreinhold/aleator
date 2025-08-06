//! Structural signature for detecting dynamic model behavior.
//!
//! A structural signature captures the computational graph structure of a model
//! in a way that allows efficient comparison across runs.

#![allow(clippy::arithmetic_side_effects)]

use fxhash::{FxHashMap, FxHasher};
use std::hash::{Hash, Hasher};

use aleator_core::Address;

/// Represents a single operation in the model's structure.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct StructuralOp {
    /// Type of operation (sample, observe, etc.)
    pub op_type: OpType,

    /// Distribution type if applicable
    pub distribution: Option<String>,

    /// Address used for this operation
    pub address: Address,

    /// Number of parameters/inputs
    pub num_params: usize,
}

/// Types of operations in the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(missing_docs)]
pub enum OpType {
    Sample,
    Observe,
    Add,
    Multiply,
    Divide,
    Sqrt,
    Other,
}

/// A structural signature that captures the model's computational graph.
#[derive(Debug, Clone)]
pub struct StructuralSignature {
    /// Ordered sequence of operations
    operations: Vec<StructuralOp>,

    /// Addresses seen in this execution
    addresses: FxHashMap<Address, usize>,

    /// Hash of the entire structure
    hash: u64,

    /// Statistics about the structure
    stats: StructureStats,
}

/// Statistics about the model structure.
#[derive(Debug, Clone, Default)]
pub struct StructureStats {
    /// Total number of operations
    pub num_operations: usize,

    /// Number of sample operations
    pub num_samples: usize,

    /// Number of observe operations
    pub num_observes: usize,

    /// Number of unique addresses
    pub num_unique_addresses: usize,

    /// Maximum loop iteration count seen
    pub max_loop_depth: usize,
}

impl StructuralSignature {
    /// Create a new empty signature.
    pub fn new() -> Self {
        Self {
            operations: Vec::new(),
            addresses: FxHashMap::default(),
            hash: 0,
            stats: StructureStats::default(),
        }
    }

    /// Add an operation to the signature.
    pub fn add_operation(&mut self, op: StructuralOp) {
        // Update statistics
        self.stats.num_operations += 1;
        match op.op_type {
            OpType::Sample => self.stats.num_samples += 1,
            OpType::Observe => self.stats.num_observes += 1,
            _ => {}
        }

        // Track addresses
        let addr_count = self.addresses.entry(op.address).or_insert(0);
        *addr_count += 1;
        let current_count = *addr_count;
        self.stats.num_unique_addresses = self.addresses.len();

        // Detect loops by checking repeated addresses
        if current_count > self.stats.max_loop_depth {
            self.stats.max_loop_depth = current_count;
        }

        // Update hash incrementally
        let mut hasher = FxHasher::default();
        op.hash(&mut hasher);
        self.hash = self.hash.wrapping_mul(31).wrapping_add(hasher.finish());

        // Store operation
        self.operations.push(op);
    }

    /// Get the structural hash.
    pub const fn hash(&self) -> u64 {
        self.hash
    }

    /// Get the statistics.
    pub const fn stats(&self) -> &StructureStats {
        &self.stats
    }

    /// Compare two signatures for structural equality.
    pub fn is_structurally_equal(&self, other: &Self) -> bool {
        // Quick checks first
        if self.hash != other.hash {
            return false;
        }

        if self.stats.num_operations != other.stats.num_operations {
            return false;
        }

        // Detailed comparison
        self.operations == other.operations
    }

    /// Detect if this signature indicates dynamic behavior compared to another.
    pub fn detect_dynamic_behavior(&self, other: &Self) -> Option<DynamicBehavior> {
        // Different number of operations is a clear sign
        if self.stats.num_operations != other.stats.num_operations {
            return Some(DynamicBehavior::VaryingOperationCount {
                first: self.stats.num_operations,
                second: other.stats.num_operations,
            });
        }

        // Different addresses used
        if self.stats.num_unique_addresses != other.stats.num_unique_addresses {
            return Some(DynamicBehavior::VaryingAddresses);
        }

        // Different loop depths
        if self.stats.max_loop_depth != other.stats.max_loop_depth {
            return Some(DynamicBehavior::VaryingLoopIterations {
                first: self.stats.max_loop_depth,
                second: other.stats.max_loop_depth,
            });
        }

        // Different operation order/types
        if !self.is_structurally_equal(other) {
            return Some(DynamicBehavior::VaryingStructure);
        }

        None
    }
}

/// Types of dynamic behavior detected.
#[derive(Debug, Clone)]
pub enum DynamicBehavior {
    /// Different number of operations between runs
    VaryingOperationCount {
        /// Number of operations in first run
        first: usize,
        /// Number of operations in second run
        second: usize,
    },

    /// Different addresses used between runs
    VaryingAddresses,

    /// Different loop iteration counts
    VaryingLoopIterations {
        /// Maximum loop depth in first run
        first: usize,
        /// Maximum loop depth in second run
        second: usize,
    },

    /// Different overall structure
    VaryingStructure,
}

impl Default for StructuralSignature {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use aleator_core::IntoAddress;

    use super::*;

    #[test]
    fn test_signature_equality() {
        let mut sig1 = StructuralSignature::new();
        let mut sig2 = StructuralSignature::new();

        let op = StructuralOp {
            op_type: OpType::Sample,
            distribution: Some("Normal".to_string()),
            address: "x".into_address(),
            num_params: 2,
        };

        sig1.add_operation(op.clone());
        sig2.add_operation(op);

        assert!(sig1.is_structurally_equal(&sig2));
        assert_eq!(sig1.hash(), sig2.hash());
    }

    #[test]
    fn test_dynamic_detection() {
        let mut sig1 = StructuralSignature::new();
        let mut sig2 = StructuralSignature::new();

        // First signature: 2 observations
        for i in 0..2 {
            sig1.add_operation(StructuralOp {
                op_type: OpType::Observe,
                distribution: Some("Normal".to_string()),
                address: ("x", i).into_address(),
                num_params: 2,
            });
        }

        // Second signature: 3 observations
        for i in 0..3 {
            sig2.add_operation(StructuralOp {
                op_type: OpType::Observe,
                distribution: Some("Normal".to_string()),
                address: ("x", i).into_address(),
                num_params: 2,
            });
        }

        match sig1.detect_dynamic_behavior(&sig2) {
            Some(DynamicBehavior::VaryingOperationCount { first: 2, second: 3 }) => {}
            #[allow(clippy::panic)] // Acceptable in test code for assertion
            other => panic!("Expected VaryingOperationCount, got {other:?}"),
        }
    }
}
