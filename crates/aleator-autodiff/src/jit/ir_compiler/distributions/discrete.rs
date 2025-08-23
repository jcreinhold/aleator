//! Discrete distribution IR generation for JIT compilation.
//!
//! This module contains Cranelift IR generation functions for discrete
//! probability distributions including Bernoulli, Categorical, Binomial,
//! Geometric, DiscreteUniform, and NegativeBinomial.

use cranelift::prelude::*;
use cranelift_frontend::FunctionBuilder;
use fxhash::FxHashMap;
use tracing::trace;

use super::ParameterInfo;
use crate::infrastructure::ir::NodeId;
use crate::jit::ir_compiler::math::emit_log_approx;

/// Emit Bernoulli observation (log-PMF of observed boolean value).
///
/// This generates IR for computing log P(observed | p) where:
/// - observed: boolean value converted to f64 (0.0 or 1.0)
/// - p: probability parameter
///
/// Formula: log p(x | p) = x * log(p) + (1 - x) * log(1 - p)
pub fn emit_bernoulli_observation(
    builder: &mut FunctionBuilder,
    inputs: &[NodeId],
    node_values: &FxHashMap<NodeId, Value>,
    _constrained_values: &FxHashMap<NodeId, Value>,
    _param_info: &ParameterInfo,
    observed: bool,
) -> Value {
    trace!("emit_bernoulli_observation: observed={}, p=inputs[0]", observed);

    // Get the probability parameter
    let p = node_values
        .get(&inputs[0])
        .copied()
        .expect("Bernoulli parameter not found");

    let observed_val = builder.ins().f64const(if observed { 1.0 } else { 0.0 });
    let one = builder.ins().f64const(1.0);
    let one_minus_p = builder.ins().fsub(one, p);

    // log p(x | p) = x * log(p) + (1 - x) * log(1 - p)
    let log_p = emit_log_approx(builder, p);
    let log_one_minus_p = emit_log_approx(builder, one_minus_p);

    let x_log_p = builder.ins().fmul(observed_val, log_p);
    let one_minus_x = builder.ins().fsub(one, observed_val);
    let one_minus_x_log_one_minus_p = builder.ins().fmul(one_minus_x, log_one_minus_p);

    builder.ins().fadd(x_log_p, one_minus_x_log_one_minus_p)
}

/// Emit Bernoulli log-PMF with scalar parameters.
///
/// This is used when both value and probability are known at compile time.
pub fn emit_bernoulli_logpmf(builder: &mut FunctionBuilder, value: Value, p: f64) -> Value {
    let p_val = builder.ins().f64const(p);
    let one = builder.ins().f64const(1.0);
    let one_minus_p = builder.ins().f64const(1.0 - p);

    let log_p = emit_log_approx(builder, p_val);
    let log_one_minus_p = emit_log_approx(builder, one_minus_p);

    let x_log_p = builder.ins().fmul(value, log_p);
    let one_minus_x = builder.ins().fsub(one, value);
    let one_minus_x_log_one_minus_p = builder.ins().fmul(one_minus_x, log_one_minus_p);

    builder.ins().fadd(x_log_p, one_minus_x_log_one_minus_p)
}

/// Emit gradient computation for Bernoulli log-PMF.
///
/// Computes ∂/∂p log P(x | p) = x/p - (1-x)/(1-p)
pub fn emit_bernoulli_logpmf_grad(
    builder: &mut FunctionBuilder,
    value: Value,
    p: Value,
    grad_accumulator: Value,
) -> Value {
    let one = builder.ins().f64const(1.0);
    let one_minus_x = builder.ins().fsub(one, value);
    let one_minus_p = builder.ins().fsub(one, p);

    let x_over_p = builder.ins().fdiv(value, p);
    let one_minus_x_over_one_minus_p = builder.ins().fdiv(one_minus_x, one_minus_p);

    let gradient = builder.ins().fsub(x_over_p, one_minus_x_over_one_minus_p);
    builder.ins().fmul(grad_accumulator, gradient)
}

// TODO: Add remaining discrete distributions:
// - emit_categorical_observation
// - emit_binomial_observation
// - emit_geometric_observation
// - emit_discrete_uniform_observation
// - emit_negative_binomial_observation
// And corresponding prior and gradient functions
