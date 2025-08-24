//! Log probability value computation for JIT compilation.
//!
//! This module computes the FORWARD VALUES of log probabilities, not derivatives.
//! These values are used in the forward pass before backpropagation.
//!
//! For partial derivatives, see `jit/ir_compiler/partials/`
//! For gradient application, see `jit/ir_compiler/reverse_mode/`
//!
//! ## Module Structure
//! - `continuous`: Log probability values for continuous distributions
//! - `discrete`: Log probability values for discrete distributions
//!
//! ## Function Naming Convention
//! - `emit_<dist>_observation_log_prob()`: Compute log p(observed | params)
//! - `emit_<dist>_sample_log_prob()`: Compute log p(sample | params) for priors

#![allow(clippy::indexing_slicing)]
#![allow(clippy::implicit_hasher)]

pub mod continuous;
pub mod discrete;

use cranelift::prelude::*;
use fxhash::FxHashMap;
use tracing::trace;

use crate::infrastructure::ir::{Constraint, NodeId};

// Re-export commonly used functions
pub use continuous::*;
pub use discrete::*;

/// Information about which nodes are parameters and their constraints.
///
/// This is used throughout the distribution functions to determine whether
/// to use constrained or unconstrained values for parameters.
pub struct ParameterInfo {
    /// Maps NodeId to parameter index for parameters
    pub param_indices: FxHashMap<NodeId, usize>,
    /// Maps NodeId to constraint for parameters  
    pub constraints: FxHashMap<NodeId, Constraint>,
}

/// Helper function to get the appropriate value for a node.
///
/// If the node is a parameter with a constraint, use the constrained value.
/// Otherwise, use the regular value.
pub fn get_value_for_node(
    node_id: NodeId,
    input_values: &FxHashMap<NodeId, Value>,
    constrained_values: &FxHashMap<NodeId, Value>,
    param_info: &ParameterInfo,
) -> Value {
    // Check if this node is a parameter with a constraint
    if param_info.constraints.contains_key(&node_id) {
        trace!("Using constrained value for parameter node {:?}", node_id);
        // Use the constrained value
        *constrained_values
            .get(&node_id)
            .or_else(|| input_values.get(&node_id))
            .expect("Value must exist")
    } else {
        // Use the regular value
        *input_values.get(&node_id).expect("Value must exist")
    }
}
