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

// ============================================================================
// Additional Discrete Distributions
// ============================================================================

use super::get_value_for_node;
use crate::jit::ir_compiler::math::emit_log_gamma_approx;

/// Emit Categorical observation (log-PMF of observed category).
///
/// Formula: log p(x = k | probs) = log(probs[k])
pub fn emit_categorical_observation(
    _builder: &mut FunctionBuilder,
    inputs: &[NodeId],
    input_values: &FxHashMap<NodeId, Value>,
    constrained_values: &FxHashMap<NodeId, Value>,
    param_info: &ParameterInfo,
    _observed: usize,
) -> Value {
    // For categorical, we assume the first input is the log probability for the observed category
    // This requires pre-processing the probability vector to select the appropriate element
    let log_prob = get_value_for_node(inputs[0], input_values, constrained_values, param_info);
    log_prob
}

/// Emit Binomial observation (log-PMF of observed count).
///
/// Formula: log p(x | n, p) = log_gamma(n+1) - log_gamma(x+1) - log_gamma(n-x+1) + x*log(p) + (n-x)*log(1-p)
pub fn emit_binomial_observation(
    builder: &mut FunctionBuilder,
    inputs: &[NodeId],
    input_values: &FxHashMap<NodeId, Value>,
    constrained_values: &FxHashMap<NodeId, Value>,
    param_info: &ParameterInfo,
    observed: usize,
) -> Value {
    let n = get_value_for_node(inputs[0], input_values, constrained_values, param_info);
    let p = get_value_for_node(inputs[1], input_values, constrained_values, param_info);
    
    let observed_val = builder.ins().f64const(observed as f64);
    let one = builder.ins().f64const(1.0);
    
    // Compute log binomial coefficient: log(n choose x) = log_gamma(n+1) - log_gamma(x+1) - log_gamma(n-x+1)
    let n_plus_1 = builder.ins().fadd(n, one);
    let x_plus_1 = builder.ins().fadd(observed_val, one);
    let n_minus_x = builder.ins().fsub(n, observed_val);
    let n_minus_x_plus_1 = builder.ins().fadd(n_minus_x, one);
    
    let log_gamma_n_plus_1 = emit_log_gamma_approx(builder, n_plus_1);
    let log_gamma_x_plus_1 = emit_log_gamma_approx(builder, x_plus_1);
    let log_gamma_n_minus_x_plus_1 = emit_log_gamma_approx(builder, n_minus_x_plus_1);
    
    let log_binom_coeff = builder.ins().fsub(log_gamma_n_plus_1, log_gamma_x_plus_1);
    let log_binom_coeff = builder.ins().fsub(log_binom_coeff, log_gamma_n_minus_x_plus_1);
    
    // Compute x*log(p) + (n-x)*log(1-p)
    let log_p = emit_log_approx(builder, p);
    let one_minus_p = builder.ins().fsub(one, p);
    let log_one_minus_p = emit_log_approx(builder, one_minus_p);
    
    let x_log_p = builder.ins().fmul(observed_val, log_p);
    let n_minus_x_log_one_minus_p = builder.ins().fmul(n_minus_x, log_one_minus_p);
    
    let result = builder.ins().fadd(log_binom_coeff, x_log_p);
    builder.ins().fadd(result, n_minus_x_log_one_minus_p)
}

/// Emit Geometric observation (log-PMF of observed number of failures before success).
///
/// Formula: log p(x | p) = x * log(1-p) + log(p)
pub fn emit_geometric_observation(
    builder: &mut FunctionBuilder,
    inputs: &[NodeId],
    input_values: &FxHashMap<NodeId, Value>,
    constrained_values: &FxHashMap<NodeId, Value>,
    param_info: &ParameterInfo,
    observed: usize,
) -> Value {
    let p = get_value_for_node(inputs[0], input_values, constrained_values, param_info);
    let observed_val = builder.ins().f64const(observed as f64);
    let one = builder.ins().f64const(1.0);
    
    let one_minus_p = builder.ins().fsub(one, p);
    let log_p = emit_log_approx(builder, p);
    let log_one_minus_p = emit_log_approx(builder, one_minus_p);
    
    let x_log_one_minus_p = builder.ins().fmul(observed_val, log_one_minus_p);
    builder.ins().fadd(x_log_one_minus_p, log_p)
}

/// Emit Discrete Uniform observation (log-PMF of observed value).
///
/// Formula: log p(x | low, high) = -log(high - low + 1)
pub fn emit_discrete_uniform_observation(
    builder: &mut FunctionBuilder,
    inputs: &[NodeId],
    input_values: &FxHashMap<NodeId, Value>,
    constrained_values: &FxHashMap<NodeId, Value>,
    param_info: &ParameterInfo,
    _observed: isize,
) -> Value {
    let low = get_value_for_node(inputs[0], input_values, constrained_values, param_info);
    let high = get_value_for_node(inputs[1], input_values, constrained_values, param_info);
    let one = builder.ins().f64const(1.0);
    
    let range = builder.ins().fsub(high, low);
    let range_plus_1 = builder.ins().fadd(range, one);
    let log_range_plus_1 = emit_log_approx(builder, range_plus_1);
    
    builder.ins().fneg(log_range_plus_1)
}

/// Emit Negative Binomial observation (log-PMF of observed number of failures).
///
/// Formula: log p(x | r, p) = log_gamma(x+r) - log_gamma(x+1) - log_gamma(r) + r*log(p) + x*log(1-p)
pub fn emit_negative_binomial_observation(
    builder: &mut FunctionBuilder,
    inputs: &[NodeId],
    input_values: &FxHashMap<NodeId, Value>,
    constrained_values: &FxHashMap<NodeId, Value>,
    param_info: &ParameterInfo,
    observed: usize,
) -> Value {
    let r = get_value_for_node(inputs[0], input_values, constrained_values, param_info);
    let p = get_value_for_node(inputs[1], input_values, constrained_values, param_info);
    
    let observed_val = builder.ins().f64const(observed as f64);
    let one = builder.ins().f64const(1.0);
    
    // Compute log gamma coefficient: log_gamma(x+r) - log_gamma(x+1) - log_gamma(r)
    let x_plus_r = builder.ins().fadd(observed_val, r);
    let x_plus_1 = builder.ins().fadd(observed_val, one);
    
    let log_gamma_x_plus_r = emit_log_gamma_approx(builder, x_plus_r);
    let log_gamma_x_plus_1 = emit_log_gamma_approx(builder, x_plus_1);
    let log_gamma_r = emit_log_gamma_approx(builder, r);
    
    let log_coeff = builder.ins().fsub(log_gamma_x_plus_r, log_gamma_x_plus_1);
    let log_coeff = builder.ins().fsub(log_coeff, log_gamma_r);
    
    // Compute r*log(p) + x*log(1-p)
    let log_p = emit_log_approx(builder, p);
    let one_minus_p = builder.ins().fsub(one, p);
    let log_one_minus_p = emit_log_approx(builder, one_minus_p);
    
    let r_log_p = builder.ins().fmul(r, log_p);
    let x_log_one_minus_p = builder.ins().fmul(observed_val, log_one_minus_p);
    
    let result = builder.ins().fadd(log_coeff, r_log_p);
    builder.ins().fadd(result, x_log_one_minus_p)
}
