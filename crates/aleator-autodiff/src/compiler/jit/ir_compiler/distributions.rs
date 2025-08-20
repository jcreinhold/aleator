//! IR-based distribution operations for JIT compilation.
//!
//! This module provides distribution log PDF computations and gradient calculations
//! that work with the new IR graph representation, using the new `NodeId` type
//! from the shared IR module.

#![allow(clippy::indexing_slicing)]
#![allow(clippy::implicit_hasher)]

use cranelift::prelude::*;
use cranelift_frontend::FunctionBuilder;
use fxhash::FxHashMap;

use crate::compiler::jit::math::{emit_digamma_approx, emit_log_approx, emit_log_gamma_approx};
use crate::compiler::shared::ir::{Constraint, NodeId};

/// Information about which nodes are parameters and their constraints.
pub struct ParameterInfo {
    /// Maps `NodeId` to parameter index for parameters
    pub param_indices: FxHashMap<NodeId, usize>,
    /// Maps `NodeId` to constraint for parameters
    pub constraints: FxHashMap<NodeId, Constraint>,
}

/// Get the appropriate value for a node (constrained if it's a parameter, unconstrained otherwise).
#[allow(dead_code)]
fn get_value_for_node(
    node_id: NodeId,
    input_values: &FxHashMap<NodeId, Value>,
    constrained_values: &FxHashMap<NodeId, Value>,
    param_info: &ParameterInfo,
) -> Value {
    // Use constrained value if this is a parameter, otherwise use regular value
    if param_info.param_indices.contains_key(&node_id) {
        *constrained_values
            .get(&node_id)
            .unwrap_or_else(|| input_values.get(&node_id).expect("Value must exist"))
    } else {
        *input_values.get(&node_id).expect("Value must exist")
    }
}

/// Emit Normal distribution log PDF for an observation.
///
/// Inputs: [mean, `std_dev`]
/// Returns: log p(observed | mean, `std_dev`)
#[allow(dead_code)]
pub fn emit_normal_observation(
    builder: &mut FunctionBuilder,
    inputs: &[NodeId],
    input_values: &FxHashMap<NodeId, Value>,
    constrained_values: &FxHashMap<NodeId, Value>,
    param_info: &ParameterInfo,
    observed: f64,
) -> Value {
    // Get distribution parameters (use constrained values if they're parameters)
    let mean = get_value_for_node(inputs[0], input_values, constrained_values, param_info);
    let std = get_value_for_node(inputs[1], input_values, constrained_values, param_info);

    let observed_val = builder.ins().f64const(observed);

    // Compute log PDF: -0.5 * log(2π) - log(σ) - 0.5 * ((x - μ) / σ)²
    let log_2pi = builder.ins().f64const(1.837_877_066_409_345_3);
    let neg_half = builder.ins().f64const(-0.5);
    let neg_half_log_2pi = builder.ins().fmul(neg_half, log_2pi);

    let log_std = emit_log_approx(builder, std);
    let neg_log_std = builder.ins().fneg(log_std);

    let diff = builder.ins().fsub(observed_val, mean);
    let scaled = builder.ins().fdiv(diff, std);
    let scaled_sq = builder.ins().fmul(scaled, scaled);
    let neg_half_scaled_sq = builder.ins().fmul(neg_half, scaled_sq);

    let sum1 = builder.ins().fadd(neg_half_log_2pi, neg_log_std);
    builder.ins().fadd(sum1, neg_half_scaled_sq)
}

/// Emit Gamma distribution log PDF for an observation.
#[allow(dead_code)]
pub fn emit_gamma_observation(
    builder: &mut FunctionBuilder,
    inputs: &[NodeId],
    input_values: &FxHashMap<NodeId, Value>,
    constrained_values: &FxHashMap<NodeId, Value>,
    param_info: &ParameterInfo,
    observed: f64,
) -> Value {
    let shape = get_value_for_node(inputs[0], input_values, constrained_values, param_info);
    let rate = get_value_for_node(inputs[1], input_values, constrained_values, param_info);

    let observed_val = builder.ins().f64const(observed);

    // log p(x | α, β) = α * log(β) - log(Γ(α)) + (α - 1) * log(x) - β * x
    let log_rate = emit_log_approx(builder, rate);
    let shape_log_rate = builder.ins().fmul(shape, log_rate);

    let log_gamma_shape = emit_log_gamma_approx(builder, shape);
    let neg_log_gamma_shape = builder.ins().fneg(log_gamma_shape);

    let one = builder.ins().f64const(1.0);
    let shape_minus_1 = builder.ins().fsub(shape, one);
    let log_observed = emit_log_approx(builder, observed_val);
    let shape_minus_1_log_observed = builder.ins().fmul(shape_minus_1, log_observed);

    let rate_observed = builder.ins().fmul(rate, observed_val);
    let neg_rate_observed = builder.ins().fneg(rate_observed);

    let sum1 = builder.ins().fadd(shape_log_rate, neg_log_gamma_shape);
    let sum2 = builder.ins().fadd(sum1, shape_minus_1_log_observed);
    builder.ins().fadd(sum2, neg_rate_observed)
}

/// Emit Beta distribution log PDF for an observation.
#[allow(dead_code)]
pub fn emit_beta_observation(
    builder: &mut FunctionBuilder,
    inputs: &[NodeId],
    input_values: &FxHashMap<NodeId, Value>,
    constrained_values: &FxHashMap<NodeId, Value>,
    param_info: &ParameterInfo,
    observed: f64,
) -> Value {
    let alpha = get_value_for_node(inputs[0], input_values, constrained_values, param_info);
    let beta = get_value_for_node(inputs[1], input_values, constrained_values, param_info);

    let observed_val = builder.ins().f64const(observed);

    // log p(x | α, β) = (α - 1) * log(x) + (β - 1) * log(1 - x) - log(B(α, β))
    // where log(B(α, β)) = log(Γ(α)) + log(Γ(β)) - log(Γ(α + β))
    let one = builder.ins().f64const(1.0);
    let alpha_minus_1 = builder.ins().fsub(alpha, one);
    let beta_minus_1 = builder.ins().fsub(beta, one);

    let log_observed = emit_log_approx(builder, observed_val);
    let alpha_term = builder.ins().fmul(alpha_minus_1, log_observed);

    let one_minus_observed = builder.ins().fsub(one, observed_val);
    let log_one_minus_observed = emit_log_approx(builder, one_minus_observed);
    let beta_term = builder.ins().fmul(beta_minus_1, log_one_minus_observed);

    // Compute log Beta function
    let log_gamma_alpha = emit_log_gamma_approx(builder, alpha);
    let log_gamma_beta = emit_log_gamma_approx(builder, beta);
    let alpha_plus_beta = builder.ins().fadd(alpha, beta);
    let log_gamma_sum = emit_log_gamma_approx(builder, alpha_plus_beta);

    let log_beta_fn = builder.ins().fadd(log_gamma_alpha, log_gamma_beta);
    let log_beta_fn = builder.ins().fsub(log_beta_fn, log_gamma_sum);
    let neg_log_beta_fn = builder.ins().fneg(log_beta_fn);

    let sum1 = builder.ins().fadd(alpha_term, beta_term);
    builder.ins().fadd(sum1, neg_log_beta_fn)
}

/// Emit Normal prior log PDF with Value inputs.
pub fn emit_normal_prior_logpdf(builder: &mut FunctionBuilder, value: Value, mean: Value, std: Value) -> Value {
    // Compute Normal log PDF: -0.5 * log(2π) - log(σ) - 0.5 * ((x - μ) / σ)²
    let log_2pi = builder.ins().f64const(1.837_877_066_409_345_3);
    let neg_half = builder.ins().f64const(-0.5);
    let neg_half_log_2pi = builder.ins().fmul(neg_half, log_2pi);

    let log_std = emit_log_approx(builder, std);
    let neg_log_std = builder.ins().fneg(log_std);

    let diff = builder.ins().fsub(value, mean);
    let normalized = builder.ins().fdiv(diff, std);
    let normalized_sq = builder.ins().fmul(normalized, normalized);
    let neg_half_normalized_sq = builder.ins().fmul(neg_half, normalized_sq);

    let log_pdf = builder.ins().fadd(neg_half_log_2pi, neg_log_std);
    builder.ins().fadd(log_pdf, neg_half_normalized_sq)
}

/// Emit Gamma prior log PDF with Value inputs.
pub fn emit_gamma_prior_logpdf(builder: &mut FunctionBuilder, value: Value, shape: Value, rate: Value) -> Value {
    // Check if value > 0 (Gamma only defined for positive values)
    let zero = builder.ins().f64const(0.0);
    let is_positive = builder.ins().fcmp(FloatCC::GreaterThan, value, zero);

    // Compute log PDF for positive values
    let log_value = emit_log_approx(builder, value);
    let log_rate = emit_log_approx(builder, rate);
    let log_gamma_shape = emit_log_gamma_approx(builder, shape);

    // shape * log(rate)
    let term1 = builder.ins().fmul(shape, log_rate);

    // (shape - 1) * log(x)
    let one = builder.ins().f64const(1.0);
    let shape_minus_one = builder.ins().fsub(shape, one);
    let term2 = builder.ins().fmul(shape_minus_one, log_value);

    // -rate * x
    let neg_rate = builder.ins().fneg(rate);
    let term3 = builder.ins().fmul(neg_rate, value);

    // Combine terms
    let sum1 = builder.ins().fadd(term1, term2);
    let sum2 = builder.ins().fadd(sum1, term3);
    let log_pdf_positive = builder.ins().fsub(sum2, log_gamma_shape);

    // Return -infinity for non-positive values
    let neg_inf = builder.ins().f64const(f64::NEG_INFINITY);
    builder.ins().select(is_positive, log_pdf_positive, neg_inf)
}

/// Emit Beta prior log PDF with Value inputs.
pub fn emit_beta_prior_logpdf(builder: &mut FunctionBuilder, value: Value, alpha: Value, beta: Value) -> Value {
    // Check if value is in (0, 1)
    let zero = builder.ins().f64const(0.0);
    let one = builder.ins().f64const(1.0);
    let is_positive = builder.ins().fcmp(FloatCC::GreaterThan, value, zero);
    let is_less_than_one = builder.ins().fcmp(FloatCC::LessThan, value, one);

    // Compute log PDF for valid values
    let log_value = emit_log_approx(builder, value);
    let one_minus_value = builder.ins().fsub(one, value);
    let log_one_minus_value = emit_log_approx(builder, one_minus_value);

    // (α - 1) * log(x)
    let alpha_minus_one = builder.ins().fsub(alpha, one);
    let term1 = builder.ins().fmul(alpha_minus_one, log_value);

    // (β - 1) * log(1 - x)
    let beta_minus_one = builder.ins().fsub(beta, one);
    let term2 = builder.ins().fmul(beta_minus_one, log_one_minus_value);

    // log B(α, β) = log Γ(α) + log Γ(β) - log Γ(α + β)
    let log_gamma_alpha = emit_log_gamma_approx(builder, alpha);
    let log_gamma_beta = emit_log_gamma_approx(builder, beta);
    let alpha_plus_beta = builder.ins().fadd(alpha, beta);
    let log_gamma_alpha_plus_beta = emit_log_gamma_approx(builder, alpha_plus_beta);

    let log_beta_fn = builder.ins().fadd(log_gamma_alpha, log_gamma_beta);
    let log_beta_fn = builder.ins().fsub(log_beta_fn, log_gamma_alpha_plus_beta);

    // Combine terms
    let sum = builder.ins().fadd(term1, term2);
    let log_pdf_valid = builder.ins().fsub(sum, log_beta_fn);

    // Return -infinity for values outside (0, 1)
    let neg_inf = builder.ins().f64const(f64::NEG_INFINITY);
    let is_valid = builder.ins().band(is_positive, is_less_than_one);
    builder.ins().select(is_valid, log_pdf_valid, neg_inf)
}

/// Emit Uniform prior log PDF with Value inputs.
pub fn emit_uniform_prior_logpdf(builder: &mut FunctionBuilder, value: Value, low: Value, high: Value) -> Value {
    // Check if value is in [low, high]
    let is_ge_low = builder.ins().fcmp(FloatCC::GreaterThanOrEqual, value, low);
    let is_le_high = builder.ins().fcmp(FloatCC::LessThanOrEqual, value, high);
    let is_in_range = builder.ins().band(is_ge_low, is_le_high);

    // log PDF = -log(high - low) for values in range
    let range = builder.ins().fsub(high, low);
    let log_range = emit_log_approx(builder, range);
    let log_pdf_valid = builder.ins().fneg(log_range);

    // Return -infinity for values outside range
    let neg_inf = builder.ins().f64const(f64::NEG_INFINITY);
    builder.ins().select(is_in_range, log_pdf_valid, neg_inf)
}

/// Helper to accumulate gradient contributions.
fn accumulate_gradient(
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

/// Emit gradient computation for Normal prior log PDF.
pub fn emit_normal_prior_logpdf_grad(
    builder: &mut FunctionBuilder,
    value: Value,
    mean: Value,
    std: Value,
    grad: Value,
    inputs: &[NodeId],
    node_grads: &mut FxHashMap<NodeId, Value>,
) {
    // d/dx log N(x | μ, σ) = -(x - μ) / σ²
    let std_sq = builder.ins().fmul(std, std);
    let diff = builder.ins().fsub(value, mean);
    let neg_diff = builder.ins().fneg(diff);
    let derivative = builder.ins().fdiv(neg_diff, std_sq);
    let grad_contrib = builder.ins().fmul(grad, derivative);

    accumulate_gradient(node_grads, inputs[0], grad_contrib, builder);

    // Gradients w.r.t. mean and std if they're not constants
    // d/dμ log N(x | μ, σ) = (x - μ) / σ²
    let grad_mean = builder.ins().fdiv(diff, std_sq);
    let grad_mean = builder.ins().fmul(grad, grad_mean);
    accumulate_gradient(node_grads, inputs[1], grad_mean, builder);

    // d/dσ log N(x | μ, σ) = -1/σ + (x - μ)² / σ³
    let one = builder.ins().f64const(1.0);
    let neg_one_over_std = builder.ins().fdiv(one, std);
    let neg_one_over_std = builder.ins().fneg(neg_one_over_std);
    let diff_sq = builder.ins().fmul(diff, diff);
    let std_cubed = builder.ins().fmul(std_sq, std);
    let term2 = builder.ins().fdiv(diff_sq, std_cubed);
    let grad_std = builder.ins().fadd(neg_one_over_std, term2);
    let grad_std = builder.ins().fmul(grad, grad_std);
    accumulate_gradient(node_grads, inputs[2], grad_std, builder);
}

/// Emit gradient computation for Gamma prior log PDF.
pub fn emit_gamma_prior_logpdf_grad(
    builder: &mut FunctionBuilder,
    value: Value,
    shape: Value,
    rate: Value,
    grad: Value,
    inputs: &[NodeId],
    node_grads: &mut FxHashMap<NodeId, Value>,
) {
    // d/dx log Gamma(x | α, β) = (α - 1) / x - β
    let one = builder.ins().f64const(1.0);
    let shape_minus_1 = builder.ins().fsub(shape, one);
    let term1 = builder.ins().fdiv(shape_minus_1, value);
    let derivative = builder.ins().fsub(term1, rate);
    let grad_contrib = builder.ins().fmul(grad, derivative);

    accumulate_gradient(node_grads, inputs[0], grad_contrib, builder);

    // d/dα log Gamma(x | α, β) = log(β) + log(x) - digamma(α)
    let log_rate = emit_log_approx(builder, rate);
    let log_value = emit_log_approx(builder, value);
    let sum = builder.ins().fadd(log_rate, log_value);
    let digamma_shape = emit_digamma_approx(builder, shape);
    let grad_shape = builder.ins().fsub(sum, digamma_shape);
    let grad_shape = builder.ins().fmul(grad, grad_shape);
    accumulate_gradient(node_grads, inputs[1], grad_shape, builder);

    // d/dβ log Gamma(x | α, β) = α / β - x
    let term1 = builder.ins().fdiv(shape, rate);
    let grad_rate = builder.ins().fsub(term1, value);
    let grad_rate = builder.ins().fmul(grad, grad_rate);
    accumulate_gradient(node_grads, inputs[2], grad_rate, builder);
}

/// Emit gradient computation for Beta prior log PDF.
pub fn emit_beta_prior_logpdf_grad(
    builder: &mut FunctionBuilder,
    value: Value,
    alpha: Value,
    beta: Value,
    grad: Value,
    inputs: &[NodeId],
    node_grads: &mut FxHashMap<NodeId, Value>,
) {
    // d/dx log Beta(x | α, β) = (α - 1) / x - (β - 1) / (1 - x)
    let one = builder.ins().f64const(1.0);
    let alpha_minus_1 = builder.ins().fsub(alpha, one);
    let beta_minus_1 = builder.ins().fsub(beta, one);
    let one_minus_value = builder.ins().fsub(one, value);

    let term1 = builder.ins().fdiv(alpha_minus_1, value);
    let term2 = builder.ins().fdiv(beta_minus_1, one_minus_value);
    let derivative = builder.ins().fsub(term1, term2);
    let grad_contrib = builder.ins().fmul(grad, derivative);

    accumulate_gradient(node_grads, inputs[0], grad_contrib, builder);

    // d/dα log Beta(x | α, β) = log(x) - digamma(α) + digamma(α + β)
    let log_value = emit_log_approx(builder, value);
    let digamma_alpha = emit_digamma_approx(builder, alpha);
    let alpha_plus_beta = builder.ins().fadd(alpha, beta);
    let digamma_sum = emit_digamma_approx(builder, alpha_plus_beta);
    let grad_alpha = builder.ins().fsub(log_value, digamma_alpha);
    let grad_alpha = builder.ins().fadd(grad_alpha, digamma_sum);
    let grad_alpha = builder.ins().fmul(grad, grad_alpha);
    accumulate_gradient(node_grads, inputs[1], grad_alpha, builder);

    // d/dβ log Beta(x | α, β) = log(1 - x) - digamma(β) + digamma(α + β)
    let log_one_minus_value = emit_log_approx(builder, one_minus_value);
    let digamma_beta = emit_digamma_approx(builder, beta);
    let grad_beta = builder.ins().fsub(log_one_minus_value, digamma_beta);
    let grad_beta = builder.ins().fadd(grad_beta, digamma_sum);
    let grad_beta = builder.ins().fmul(grad, grad_beta);
    accumulate_gradient(node_grads, inputs[2], grad_beta, builder);
}
