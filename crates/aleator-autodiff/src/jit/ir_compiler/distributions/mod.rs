//! Distribution IR generation for JIT compilation.
//!
//! This module provides Cranelift IR generation functions for all probability
//! distributions supported by the autodiff system, organized by type:
//! - `continuous`: Normal, Gamma, Beta, Uniform, and other continuous distributions
//! - `discrete`: Bernoulli, Categorical, Binomial, and other discrete distributions
//!
//! Each distribution provides:
//! - `emit_*_observation()`: For observed data (likelihood computation)
//! - `emit_*_prior()`: For parameter sampling
//! - `emit_*_logpdf()`: For scalar-based likelihood computation
//! - `emit_*_logpdf_grad()`: For gradient computation in reverse-mode AD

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
