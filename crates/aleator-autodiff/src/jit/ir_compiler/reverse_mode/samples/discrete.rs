//! Gradient computation for discrete distribution sampling operations.
//!
//! This module implements gradient functions for all discrete distribution
//! sampling operations, computing the partial derivatives with respect to
//! the sampled value for reverse-mode automatic differentiation.
//!
//! Note: Discrete distributions typically have zero gradients with respect to
//! the discrete sampled value, but we provide these functions for completeness
//! and to match the API structure.

#![allow(dead_code)]

use cranelift::prelude::*;
use fxhash::FxHashMap;

use crate::infrastructure::ir::NodeId;
use crate::jit::ir_compiler::reverse_mode::accumulate::{accumulate_gradient, emit_chain_rule_product};

/// Emit gradients for Categorical distribution sampling.
///
/// For discrete sampling, the gradient w.r.t. the sampled categorical value is zero
/// since we can't differentiate through discrete choices.
pub fn emit_categorical_sample_grad(
    builder: &mut FunctionBuilder,
    grad: Value,
    inputs: &[NodeId],
    node_grads: &mut FxHashMap<NodeId, Value>,
) {
    // Discrete values have zero gradient
    let zero = builder.ins().f64const(0.0);
    let grad_param = emit_chain_rule_product(builder, grad, zero);
    accumulate_gradient(node_grads, inputs[0], grad_param, builder);
}

/// Emit gradients for Binomial distribution sampling.
///
/// For discrete sampling, the gradient w.r.t. the sampled binomial value is zero.
pub fn emit_binomial_sample_grad(
    builder: &mut FunctionBuilder,
    grad: Value,
    inputs: &[NodeId],
    node_grads: &mut FxHashMap<NodeId, Value>,
) {
    // Discrete values have zero gradient
    let zero = builder.ins().f64const(0.0);
    let grad_param = emit_chain_rule_product(builder, grad, zero);
    accumulate_gradient(node_grads, inputs[0], grad_param, builder);
}

/// Emit gradients for Geometric distribution sampling.
///
/// For discrete sampling, the gradient w.r.t. the sampled geometric value is zero.
pub fn emit_geometric_sample_grad(
    builder: &mut FunctionBuilder,
    grad: Value,
    inputs: &[NodeId],
    node_grads: &mut FxHashMap<NodeId, Value>,
) {
    // Discrete values have zero gradient
    let zero = builder.ins().f64const(0.0);
    let grad_param = emit_chain_rule_product(builder, grad, zero);
    accumulate_gradient(node_grads, inputs[0], grad_param, builder);
}

/// Emit gradients for Discrete Uniform distribution sampling.
///
/// For discrete sampling, the gradient w.r.t. the sampled discrete uniform value is zero.
pub fn emit_discrete_uniform_sample_grad(
    builder: &mut FunctionBuilder,
    grad: Value,
    inputs: &[NodeId],
    node_grads: &mut FxHashMap<NodeId, Value>,
) {
    // Discrete values have zero gradient
    let zero = builder.ins().f64const(0.0);
    let grad_param = emit_chain_rule_product(builder, grad, zero);
    accumulate_gradient(node_grads, inputs[0], grad_param, builder);
}

/// Emit gradients for Negative Binomial distribution sampling.
///
/// For discrete sampling, the gradient w.r.t. the sampled negative binomial value is zero.
pub fn emit_negative_binomial_sample_grad(
    builder: &mut FunctionBuilder,
    grad: Value,
    inputs: &[NodeId],
    node_grads: &mut FxHashMap<NodeId, Value>,
) {
    // Discrete values have zero gradient
    let zero = builder.ins().f64const(0.0);
    let grad_param = emit_chain_rule_product(builder, grad, zero);
    accumulate_gradient(node_grads, inputs[0], grad_param, builder);
}

// Note: All discrete sample gradients are zero because we cannot differentiate
// through discrete sampling operations. The sampled value is discrete and has
// no gradient w.r.t. the continuous parameter space.
