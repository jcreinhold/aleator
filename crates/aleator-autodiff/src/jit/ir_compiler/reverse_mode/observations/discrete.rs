//! Gradient computation for discrete probability distributions.
//!
//! This module implements gradient functions for all discrete distributions,
//! computing the partial derivatives needed for reverse-mode automatic differentiation.
//!
//! Note: Discrete distributions have gradients only with respect to their continuous
//! parameters (like probabilities), not with respect to the discrete observed values.

use cranelift::prelude::*;
use fxhash::FxHashMap;

use crate::jit::ir_compiler::reverse_mode::accumulate::{accumulate_gradient, emit_chain_rule_product};
use crate::infrastructure::ir::NodeId;
use crate::jit::ir_compiler::math::{emit_digamma_approx, emit_log_approx};

/// Emit gradients for Categorical distribution log PMF.
///
/// For categorical distribution, the gradient is typically handled at a higher level
/// since it involves vector operations. This function serves as a placeholder that
/// assumes the gradient has been pre-computed for the selected category probability.
pub fn emit_categorical_observation_grad(
    _builder: &mut FunctionBuilder,
    _log_prob: Value,
    grad: Value,
    inputs: &[NodeId],
    node_grads: &mut FxHashMap<NodeId, Value>,
) {
    // The gradient of log(p[k]) with respect to p[k] is 1/p[k]
    // But since we work with log probabilities, the gradient is just 1
    // This assumes that log_prob is already the selected log probability
    let builder = _builder; // Need a non-prefixed name for the function call
    accumulate_gradient(node_grads, inputs[0], grad, builder);
}

/// Emit gradients for Binomial distribution log PMF.
///
/// Log PMF: log_gamma(n+1) - log_gamma(x+1) - log_gamma(n-x+1) + x*log(p) + (n-x)*log(1-p)
/// Gradients: ∂/∂n = ψ(n+1) - ψ(n-x+1), ∂/∂p = x/p - (n-x)/(1-p)
pub fn emit_binomial_observation_grad(
    builder: &mut FunctionBuilder,
    n: Value,
    p: Value,
    observed: usize,
    grad: Value,
    inputs: &[NodeId],
    node_grads: &mut FxHashMap<NodeId, Value>,
) {
    let observed_val = builder.ins().f64const(observed as f64);
    let one = builder.ins().f64const(1.0);
    
    // ∂/∂n = ψ(n+1) - ψ(n-x+1)
    let n_plus_1 = builder.ins().fadd(n, one);
    let n_minus_x = builder.ins().fsub(n, observed_val);
    let n_minus_x_plus_1 = builder.ins().fadd(n_minus_x, one);
    
    let digamma_n_plus_1 = emit_digamma_approx(builder, n_plus_1);
    let digamma_n_minus_x_plus_1 = emit_digamma_approx(builder, n_minus_x_plus_1);
    
    let grad_n = builder.ins().fsub(digamma_n_plus_1, digamma_n_minus_x_plus_1);
    let grad_n = emit_chain_rule_product(builder, grad, grad_n);
    accumulate_gradient(node_grads, inputs[0], grad_n, builder);
    
    // ∂/∂p = x/p - (n-x)/(1-p)
    let one_minus_p = builder.ins().fsub(one, p);
    let x_over_p = builder.ins().fdiv(observed_val, p);
    let n_minus_x_over_one_minus_p = builder.ins().fdiv(n_minus_x, one_minus_p);
    
    let grad_p = builder.ins().fsub(x_over_p, n_minus_x_over_one_minus_p);
    let grad_p = emit_chain_rule_product(builder, grad, grad_p);
    accumulate_gradient(node_grads, inputs[1], grad_p, builder);
}

/// Emit gradients for Geometric distribution log PMF.
///
/// Log PMF: x*log(1-p) + log(p)
/// Gradient: ∂/∂p = 1/p - x/(1-p)
pub fn emit_geometric_observation_grad(
    builder: &mut FunctionBuilder,
    p: Value,
    observed: usize,
    grad: Value,
    inputs: &[NodeId],
    node_grads: &mut FxHashMap<NodeId, Value>,
) {
    let observed_val = builder.ins().f64const(observed as f64);
    let one = builder.ins().f64const(1.0);
    let one_minus_p = builder.ins().fsub(one, p);
    
    // ∂/∂p = 1/p - x/(1-p)
    let one_over_p = builder.ins().fdiv(one, p);
    let x_over_one_minus_p = builder.ins().fdiv(observed_val, one_minus_p);
    
    let grad_p = builder.ins().fsub(one_over_p, x_over_one_minus_p);
    let grad_p = emit_chain_rule_product(builder, grad, grad_p);
    accumulate_gradient(node_grads, inputs[0], grad_p, builder);
}

/// Emit gradients for Discrete Uniform distribution log PMF.
///
/// Log PMF: -log(high - low + 1)
/// Gradients: ∂/∂low = 1/(high - low + 1), ∂/∂high = -1/(high - low + 1)
pub fn emit_discrete_uniform_observation_grad(
    builder: &mut FunctionBuilder,
    low: Value,
    high: Value,
    grad: Value,
    inputs: &[NodeId],
    node_grads: &mut FxHashMap<NodeId, Value>,
) {
    let one = builder.ins().f64const(1.0);
    let range = builder.ins().fsub(high, low);
    let range_plus_1 = builder.ins().fadd(range, one);
    
    // ∂/∂low = 1/(high - low + 1)
    let grad_low = builder.ins().fdiv(one, range_plus_1);
    let grad_low = emit_chain_rule_product(builder, grad, grad_low);
    accumulate_gradient(node_grads, inputs[0], grad_low, builder);
    
    // ∂/∂high = -1/(high - low + 1)
    let grad_high = builder.ins().fdiv(one, range_plus_1);
    let grad_high = builder.ins().fneg(grad_high);
    let grad_high = emit_chain_rule_product(builder, grad, grad_high);
    accumulate_gradient(node_grads, inputs[1], grad_high, builder);
}

/// Emit gradients for Negative Binomial distribution log PMF.
///
/// Log PMF: log_gamma(x+r) - log_gamma(x+1) - log_gamma(r) + r*log(p) + x*log(1-p)
/// Gradients: ∂/∂r = ψ(x+r) - ψ(r) + log(p), ∂/∂p = r/p - x/(1-p)
pub fn emit_negative_binomial_observation_grad(
    builder: &mut FunctionBuilder,
    r: Value,
    p: Value,
    observed: usize,
    grad: Value,
    inputs: &[NodeId],
    node_grads: &mut FxHashMap<NodeId, Value>,
) {
    let observed_val = builder.ins().f64const(observed as f64);
    let one = builder.ins().f64const(1.0);
    
    // ∂/∂r = ψ(x+r) - ψ(r) + log(p)
    let x_plus_r = builder.ins().fadd(observed_val, r);
    let digamma_x_plus_r = emit_digamma_approx(builder, x_plus_r);
    let digamma_r = emit_digamma_approx(builder, r);
    let log_p = emit_log_approx(builder, p);
    
    let grad_r = builder.ins().fsub(digamma_x_plus_r, digamma_r);
    let grad_r = builder.ins().fadd(grad_r, log_p);
    let grad_r = emit_chain_rule_product(builder, grad, grad_r);
    accumulate_gradient(node_grads, inputs[0], grad_r, builder);
    
    // ∂/∂p = r/p - x/(1-p)
    let one_minus_p = builder.ins().fsub(one, p);
    let r_over_p = builder.ins().fdiv(r, p);
    let x_over_one_minus_p = builder.ins().fdiv(observed_val, one_minus_p);
    
    let grad_p = builder.ins().fsub(r_over_p, x_over_one_minus_p);
    let grad_p = emit_chain_rule_product(builder, grad, grad_p);
    accumulate_gradient(node_grads, inputs[1], grad_p, builder);
}