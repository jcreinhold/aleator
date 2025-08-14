//! Simplified trace for direct compilation.
//!
//! This is a minimal trace that records only what we need for compilation.
//! No registers, no complex mappings, just operations with trace indices.

use aleator_core::Address;

use super::sufficient_stats::SufficientStats;

/// A single operation in the trace.
#[derive(Clone, Debug)]
pub enum TraceOp {
    /// Sample from a distribution (creates a parameter).
    Sample {
        /// Address for this sample operation
        address: Address,
        /// Distribution type name (e.g., "Normal", "Beta")
        distribution: String,
        /// Distribution parameters
        params: Vec<f64>,
        /// Optional transform (e.g., "exp", "sigmoid")
        transform: Option<String>,
        /// Index in trace where result is stored
        result_idx: usize,
    },

    /// Observe a value from a distribution.
    Observe {
        /// Address for this observe operation
        address: Address,
        /// Distribution type name
        distribution: String,
        /// Indices of parameters this observation depends on
        param_indices: Vec<usize>,
        /// Observed value
        observed: f64,
    },

    /// Observe a categorical outcome (discrete integer category).
    ObserveCategorical {
        /// Address for this observe operation
        address: Address,
        /// Indices of logit parameters (one per category)
        param_indices: Vec<usize>,
        /// Observed category index (0-based)
        observed_category: usize,
    },

    /// Observe multiple values from a distribution using sufficient statistics.
    /// This is more efficient than multiple individual observations.
    ObserveBatch {
        /// Address for this batch observe operation
        address: Address,
        /// Distribution type name
        distribution: String,
        /// Indices of parameters this observation depends on
        param_indices: Vec<usize>,
        /// Sufficient statistics for the batch
        sufficient_stats: SufficientStats,
    },

    /// Mathematical operations (for future complex models).
    Add {
        /// Index of left operand
        left_idx: usize,
        /// Index of right operand
        right_idx: usize,
        /// Index where result is stored
        result_idx: usize,
    },
    /// Multiplication operation
    Mul {
        /// Index of left operand
        left_idx: usize,
        /// Index of right operand
        right_idx: usize,
        /// Index where result is stored
        result_idx: usize,
    },
    /// Division operation
    Div {
        /// Index of left operand
        left_idx: usize,
        /// Index of right operand
        right_idx: usize,
        /// Index where result is stored
        result_idx: usize,
    },
    /// Subtraction operation
    Sub {
        /// Index of left operand
        left_idx: usize,
        /// Index of right operand
        right_idx: usize,
        /// Index where result is stored
        result_idx: usize,
    },
    /// Load a constant value
    Constant {
        /// The constant value
        value: f64,
        /// Index in trace where result is stored
        result_idx: usize,
    },
}

/// Direct trace - just a sequence of operations.
#[derive(Clone)]
pub struct DirectTrace {
    operations: Vec<TraceOp>,
    num_params: usize,
}

impl Default for DirectTrace {
    fn default() -> Self {
        Self::new()
    }
}

impl DirectTrace {
    /// Create a new empty trace.
    pub fn new() -> Self {
        Self {
            operations: Vec::new(),
            num_params: 0,
        }
    }

    /// Record a sample operation.
    pub fn sample(
        &mut self,
        address: Address,
        distribution: &str,
        params: Vec<f64>,
        transform: Option<String>,
    ) -> usize {
        let result_idx = self.num_params;
        self.operations.push(TraceOp::Sample {
            address,
            distribution: distribution.to_string(),
            params,
            transform,
            result_idx,
        });
        #[allow(clippy::arithmetic_side_effects)] // Parameter count bounded by model complexity
        {
            self.num_params += 1;
        }
        result_idx
    }

    /// Record an observe operation.
    pub fn observe(&mut self, address: Address, distribution: &str, param_indices: Vec<usize>, observed: f64) {
        self.operations.push(TraceOp::Observe {
            address,
            distribution: distribution.to_string(),
            param_indices,
            observed,
        });
    }

    /// Record a batch observe operation using sufficient statistics.
    pub fn observe_batch(
        &mut self,
        address: Address,
        distribution: &str,
        param_indices: Vec<usize>,
        sufficient_stats: SufficientStats,
    ) {
        self.operations.push(TraceOp::ObserveBatch {
            address,
            distribution: distribution.to_string(),
            param_indices,
            sufficient_stats,
        });
    }

    /// Record a categorical observation.
    pub fn observe_categorical(&mut self, address: Address, param_indices: Vec<usize>, observed_category: usize) {
        self.operations.push(TraceOp::ObserveCategorical {
            address,
            param_indices,
            observed_category,
        });
    }

    /// Add a constant value to the trace.
    pub fn add_constant(&mut self, value: f64) -> usize {
        // Use a simple incrementing index strategy
        let result_idx = self.operations.len() + self.num_params;
        self.operations.push(TraceOp::Constant { value, result_idx });
        result_idx
    }

    /// Get the operations.
    pub fn operations(&self) -> &[TraceOp] {
        &self.operations
    }

    /// Get the number of parameters.
    pub fn num_params(&self) -> usize {
        self.num_params
    }
}
