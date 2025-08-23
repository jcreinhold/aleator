//! Distribution gradient computation for reverse-mode automatic differentiation.
//!
//! This module provides gradient computation functions for all probability distributions
//! supported by the autodiff system. It separates the mathematical complexity of 
//! derivative calculations from the backpropagation algorithm orchestration.
//!
//! # Organization
//!
//! - `observations/`: Gradients for observation operations (when observing data)
//!   - `continuous`: Observation gradients for continuous distributions  
//!   - `discrete`: Observation gradients for discrete distributions
//! - `samples/`: Gradients for sampling operations (when sampling from priors)
//!   - `continuous`: Sample gradients for continuous distributions
//!   - `discrete`: Sample gradients for discrete distributions
//!
//! # Mathematical Foundation
//!
//! Each distribution gradient function computes partial derivatives of the log-probability
//! with respect to both the random variable and its parameters, applying the chain rule
//! to propagate gradients backward through the computation graph.
//!
//! # Function Pattern
//!
//! All gradient functions follow this signature pattern:
//! ```rust,ignore
//! pub fn emit_{distribution}_{operation}_grad(
//!     builder: &mut FunctionBuilder,
//!     // Distribution-specific parameters as Values
//!     grad: Value,                    // Incoming gradient from chain rule
//!     inputs: &[NodeId],              // Input node IDs for gradient accumulation  
//!     node_grads: &mut FxHashMap<NodeId, Value>, // Gradient accumulation map
//! ) {
//!     // Compute mathematical derivatives
//!     // Apply chain rule with incoming gradient
//!     // Accumulate gradients for input parameters
//! }
//! ```

#![allow(clippy::indexing_slicing)]
#![allow(clippy::implicit_hasher)]

pub mod observations;
pub mod samples;

use cranelift::prelude::*;
use fxhash::FxHashMap;

use crate::infrastructure::ir::NodeId;

// Re-export gradient functions for easy access
pub use observations::*;
pub use samples::*;

/// Accumulate gradient contributions for a node.
///
/// This is the core gradient accumulation mechanism for reverse-mode AD.
/// It handles the case where multiple operations contribute gradients to 
/// the same node by summing their contributions.
///
/// # Chain Rule Application
///
/// For a node that appears in multiple expressions, its total gradient is:
/// ∂L/∂x = Σᵢ (∂L/∂yᵢ × ∂yᵢ/∂x)
///
/// This function accumulates the (∂L/∂yᵢ × ∂yᵢ/∂x) terms.
pub fn accumulate_gradient(
    node_grads: &mut FxHashMap<NodeId, Value>,
    node_id: NodeId,
    grad_contrib: Value,
    builder: &mut FunctionBuilder,
) {
    node_grads
        .entry(node_id)
        .and_modify(|existing| {
            *existing = builder.ins().fadd(*existing, grad_contrib);
        })
        .or_insert(grad_contrib);
}

/// Apply the chain rule to compute gradient contribution.
///
/// Given an incoming gradient and a local derivative, computes their product
/// according to the chain rule: ∂L/∂x = ∂L/∂y × ∂y/∂x
///
/// This is a fundamental building block for all gradient computations.
#[inline]
pub fn emit_chain_rule_product(
    builder: &mut FunctionBuilder,
    incoming_grad: Value,
    local_derivative: Value,
) -> Value {
    builder.ins().fmul(incoming_grad, local_derivative)
}