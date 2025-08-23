//! Helper functions for reverse-mode gradient accumulation.
//!
//! # Why These Helpers Exist
//!
//! Reverse-mode AD requires accumulating gradients from multiple paths through
//! the computation graph. We centralize this logic to ensure consistent handling
//! of gradient accumulation and chain rule application.

use cranelift::prelude::*;
use fxhash::FxHashMap;

use crate::infrastructure::ir::NodeId;

/// Accumulate gradient contributions for a node.
///
/// # Why Accumulation is Necessary
///
/// In reverse-mode AD, a node may contribute to the final output through
/// multiple paths. The chain rule requires summing all these contributions.
/// We use a HashMap rather than pre-allocated arrays because computation
/// graphs often have sparse connectivity.
///
/// # Mathematical Foundation
///
/// For a node that appears in multiple expressions:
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
/// # Why This Exists
///
/// The chain rule is fundamental to automatic differentiation. Rather than
/// inline this multiplication everywhere, we centralize it for clarity and
/// to ensure consistent handling of special cases (though currently none exist).
///
/// Computes: ∂L/∂x = ∂L/∂y × ∂y/∂x
#[inline]
pub fn emit_chain_rule_product(
    builder: &mut FunctionBuilder,
    incoming_grad: Value,
    local_derivative: Value,
) -> Value {
    builder.ins().fmul(incoming_grad, local_derivative)
}