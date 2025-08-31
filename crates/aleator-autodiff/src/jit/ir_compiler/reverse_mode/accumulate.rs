//! Helper functions for reverse-mode gradient accumulation.
//!
//! # Why These Helpers Exist
//!
//! Reverse-mode AD requires accumulating gradients from multiple paths through
//! the computation graph. We centralize this logic to ensure consistent handling
//! of gradient accumulation and chain rule application.

use cranelift::prelude::*;
use fxhash::FxHashMap;

use crate::infrastructure::ir::ExprId;

/// Internal implementation with debug support.
fn accumulate_gradient_impl(
    node_grads: &mut FxHashMap<ExprId, Value>,
    node_id: ExprId,
    grad_contrib: Value,
    builder: &mut FunctionBuilder<'_>,
    #[cfg(debug_assertions)] graph: &crate::infrastructure::ir::Graph,
) {
    if node_grads.contains_key(&node_id) {
        #[cfg(debug_assertions)]
        {
            let debug_name = graph.format_node_debug(node_id);
            tracing::debug!("Adding gradient for {}", debug_name);
        }
        let existing = node_grads[&node_id];
        let new_grad = builder.ins().fadd(existing, grad_contrib);
        node_grads.insert(node_id, new_grad);
        #[cfg(debug_assertions)]
        {
            let debug_name = graph.format_node_debug(node_id);
            tracing::debug!("Accumulated gradient for {}", debug_name);
        }
    } else {
        #[cfg(debug_assertions)]
        {
            let debug_name = graph.format_node_debug(node_id);
            tracing::debug!("Setting initial gradient for {}", debug_name);
        }
        node_grads.insert(node_id, grad_contrib);
    }
}

/// Accumulate gradient contributions for a node.
///
/// # Why Accumulation is Necessary
///
/// In reverse-mode AD, a node may contribute to the final output through
/// multiple paths. The chain rule requires summing all these contributions.
/// We use a `HashMap` rather than pre-allocated arrays because computation
/// graphs often have sparse connectivity.
///
/// # Mathematical Foundation
///
/// For a node that appears in multiple expressions:
/// ∂L/∂x = Σᵢ (∂L/∂yᵢ × ∂yᵢ/∂x)
///
/// This function accumulates the (∂L/∂yᵢ × ∂yᵢ/∂x) terms.
pub fn accumulate_gradient(
    node_grads: &mut FxHashMap<ExprId, Value>,
    node_id: ExprId,
    grad_contrib: Value,
    builder: &mut FunctionBuilder<'_>,
) {
    // For backward compatibility, we don't have debug naming here
    if node_grads.contains_key(&node_id) {
        let existing = node_grads[&node_id];
        let new_grad = builder.ins().fadd(existing, grad_contrib);
        node_grads.insert(node_id, new_grad);
    } else {
        node_grads.insert(node_id, grad_contrib);
    }
}

/// Accumulate gradient with debug naming support (used in `backward_pass.rs`).
pub(super) fn accumulate_gradient_with_debug(
    node_grads: &mut FxHashMap<ExprId, Value>,
    node_id: ExprId,
    grad_contrib: Value,
    builder: &mut FunctionBuilder<'_>,
    graph: &crate::infrastructure::ir::Graph,
) {
    #[cfg(debug_assertions)]
    {
        accumulate_gradient_impl(node_grads, node_id, grad_contrib, builder, graph);
    }
    #[cfg(not(debug_assertions))]
    {
        accumulate_gradient(node_grads, node_id, grad_contrib, builder);
    }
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
    builder: &mut FunctionBuilder<'_>,
    incoming_grad: Value,
    local_derivative: Value,
) -> Value {
    builder.ins().fmul(incoming_grad, local_derivative)
}
