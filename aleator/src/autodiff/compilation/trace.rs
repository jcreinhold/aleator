//! Trace recording infrastructure for capturing computational graphs.

#![allow(clippy::arithmetic_side_effects)]

use aleator_core::Address;
use fxhash::FxHashMap;

use crate::autodiff::signature::{OpType, StructuralOp, StructuralSignature};

/// A recorded operation in the computational graph.
#[derive(Clone, Debug)]
#[allow(missing_docs)]
pub enum TraceOp {
    /// Sample from a distribution.
    Sample {
        /// The address of the sample.
        address: Address,
        /// The distribution name (e.g., "Normal", "Gamma").
        distribution: String,
        /// Distribution parameters.
        params: Vec<f64>,
        /// Index where the sampled value is stored.
        result_idx: usize,
    },

    /// Observe a value from a distribution.
    Observe {
        /// The address of the observation.
        address: Address,
        /// The distribution name.
        distribution: String,
        /// Distribution parameters (may reference previous values).
        params: Vec<TraceValue>,
        /// The observed value.
        observed: f64,
        /// Index where the log probability is stored.
        log_prob_idx: usize,
    },

    /// Mathematical operations for parameter transformations.
    Add {
        left: TraceValue,
        right: TraceValue,
        result_idx: usize,
    },

    Multiply {
        left: TraceValue,
        right: TraceValue,
        result_idx: usize,
    },

    Divide {
        left: TraceValue,
        right: TraceValue,
        result_idx: usize,
    },

    Subtract {
        left: TraceValue,
        right: TraceValue,
        result_idx: usize,
    },

    Negate {
        operand: TraceValue,
        result_idx: usize,
    },

    Sqrt {
        operand: TraceValue,
        result_idx: usize,
    },

    Log {
        operand: TraceValue,
        result_idx: usize,
    },

    Exp {
        operand: TraceValue,
        result_idx: usize,
    },

    /// Transform operations
    Sigmoid {
        input: TraceValue,
        output: TraceValue,
    },

    Logit {
        input: TraceValue,
        output: TraceValue,
    },

    Softplus {
        input: TraceValue,
        output: TraceValue,
    },

    LogJacobianAdjustment {
        value: TraceValue,
        transform_type: u8,
        output: TraceValue,
    },
}

/// A value in the trace - either a parameter, constant, or intermediate result.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TraceValue {
    /// Reference to a parameter by index.
    Param(usize),

    /// Constant value.
    Constant(f64),

    /// Reference to an intermediate computation result.
    Intermediate(usize),
}

// Manual implementation of Eq and Hash to handle f64
impl Eq for TraceValue {}

impl std::hash::Hash for TraceValue {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        match self {
            Self::Param(idx) => {
                0u8.hash(state);
                idx.hash(state);
            }
            Self::Constant(val) => {
                1u8.hash(state);
                // Use bit representation for consistent hashing
                val.to_bits().hash(state);
            }
            Self::Intermediate(idx) => {
                2u8.hash(state);
                idx.hash(state);
            }
        }
    }
}

impl TraceValue {
    /// Create a constant trace value.
    pub const fn constant(value: f64) -> Self {
        Self::Constant(value)
    }

    /// Create a parameter reference.
    pub const fn param(idx: usize) -> Self {
        Self::Param(idx)
    }

    /// Create an intermediate reference.
    pub const fn intermediate(idx: usize) -> Self {
        Self::Intermediate(idx)
    }
}

/// Records operations during the trace phase.
pub struct TraceTape {
    /// The sequence of operations.
    operations: Vec<TraceOp>,

    /// Values computed during execution (for verification).
    values: Vec<f64>,

    /// Maps addresses to parameter indices.
    address_map: FxHashMap<Address, usize>,

    /// Next available intermediate value index.
    next_intermediate: usize,

    /// Total log probability accumulated.
    total_log_prob: f64,

    /// Number of parameters in the model.
    num_params: usize,

    /// Structural signature for dynamic detection.
    signature: StructuralSignature,
}

impl TraceTape {
    /// Create a new trace tape.
    pub fn new() -> Self {
        Self {
            operations: Vec::new(),
            values: Vec::new(),
            address_map: FxHashMap::default(),
            next_intermediate: 0,
            total_log_prob: 0.0,
            num_params: 0,
            signature: StructuralSignature::new(),
        }
    }

    /// Record a sample operation.
    pub fn record_sample(&mut self, address: Address, distribution: &str, params: Vec<f64>, value: f64) -> usize {
        let param_idx = self.num_params;
        self.num_params += 1;
        self.address_map.insert(address, param_idx);

        let result_idx = self.next_intermediate;
        self.next_intermediate += 1;
        self.values.push(value);

        // Update structural signature
        self.signature.add_operation(StructuralOp {
            op_type: OpType::Sample,
            distribution: Some(distribution.to_string()),
            address,
            num_params: params.len(),
        });

        self.operations.push(TraceOp::Sample {
            address,
            distribution: distribution.to_string(),
            params,
            result_idx,
        });

        param_idx
    }

    /// Record an observe operation.
    pub fn record_observe(
        &mut self,
        address: Address,
        distribution: &str,
        params: Vec<TraceValue>,
        observed: f64,
        log_prob: f64,
    ) -> usize {
        let log_prob_idx = self.next_intermediate;
        self.next_intermediate += 1;
        self.values.push(log_prob);
        self.total_log_prob += log_prob;

        // Update structural signature
        self.signature.add_operation(StructuralOp {
            op_type: OpType::Observe,
            distribution: Some(distribution.to_string()),
            address,
            num_params: params.len(),
        });

        self.operations.push(TraceOp::Observe {
            address,
            distribution: distribution.to_string(),
            params,
            observed,
            log_prob_idx,
        });

        log_prob_idx
    }

    /// Record a binary operation.
    pub fn record_binary_op(
        &mut self,
        op: impl FnOnce(TraceValue, TraceValue, usize) -> TraceOp,
        left: TraceValue,
        right: TraceValue,
        result: f64,
    ) -> usize {
        let result_idx = self.next_intermediate;
        self.next_intermediate += 1;
        self.values.push(result);

        self.operations.push(op(left, right, result_idx));
        result_idx
    }

    /// Record a unary operation.
    pub fn record_unary_op(
        &mut self,
        op: impl FnOnce(TraceValue, usize) -> TraceOp,
        operand: TraceValue,
        result: f64,
    ) -> usize {
        let result_idx = self.next_intermediate;
        self.next_intermediate += 1;
        self.values.push(result);

        self.operations.push(op(operand, result_idx));
        result_idx
    }

    /// Record a parameter transform for gradient computation.
    ///
    /// This records transform operations applied to NUTS parameters
    /// to enable proper gradient computation through the transform.
    pub fn record_transform(
        &mut self,
        param_idx: usize,
        unconstrained: f64,
        constrained: f64,
        transform: crate::autodiff::transforms::TransformType,
    ) {
        use crate::autodiff::transforms::TransformType;

        let input = TraceValue::Param(param_idx);
        let output_idx = self.next_intermediate;
        self.next_intermediate += 1;
        self.values.push(constrained);
        let output = TraceValue::Intermediate(output_idx);

        let op = match transform {
            TransformType::Exp => TraceOp::Exp {
                operand: input,
                result_idx: output_idx,
            },
            TransformType::Sigmoid => TraceOp::Sigmoid { input, output },
            TransformType::Log => TraceOp::Log {
                operand: input,
                result_idx: output_idx,
            },
            TransformType::Logit => TraceOp::Logit { input, output },
            TransformType::Softplus => TraceOp::Softplus { input, output },
            _ => {
                // For identity or unsupported transforms, don't record
                return;
            }
        };

        self.operations.push(op);

        tracing::trace!(
            "Recorded transform: param[{}] = {} -> {} via {:?}",
            param_idx,
            unconstrained,
            constrained,
            transform
        );
    }

    /// Get the total log probability.
    pub const fn total_log_prob(&self) -> f64 {
        self.total_log_prob
    }

    /// Get the number of parameters.
    pub const fn num_params(&self) -> usize {
        self.num_params
    }

    /// Get the number of intermediate values.
    pub const fn intermediate_count(&self) -> usize {
        self.next_intermediate
    }

    /// Get the operations.
    pub fn operations(&self) -> &[TraceOp] {
        &self.operations
    }

    /// Get the structural signature of the trace.
    pub const fn structural_signature(&self) -> &StructuralSignature {
        &self.signature
    }

    /// Get the structural hash of the traced model.
    #[allow(clippy::missing_const_for_fn)]
    pub fn structural_hash(&self) -> u64 {
        self.signature.hash()
    }

    /// Check if the model structure is dynamic based on stored flags.
    pub const fn is_dynamic(&self) -> bool {
        // This will be set by the context when dynamic behavior is detected
        false
    }
}

impl Default for TraceTape {
    fn default() -> Self {
        Self::new()
    }
}
