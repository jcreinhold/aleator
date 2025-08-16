//! Graph-based distribution operations for JIT compilation.
//!
//! This module provides distribution log PDF computations and gradient calculations
//! that work with the graph-based compilation approach, using `NodeIds` and `HashMaps`
//! rather than flat arrays and indices.

#![allow(clippy::indexing_slicing)]
#![allow(clippy::implicit_hasher)]

use cranelift::prelude::*;
use cranelift_frontend::FunctionBuilder;
use fxhash::FxHashMap;
use tracing::trace;

use super::super::graphs::nodes::{Constraint, NodeId};
use super::math::{emit_log_approx, emit_log_gamma_approx};

/// Information about which nodes are parameters and their constraints.
pub struct ParameterInfo {
    /// Maps `NodeId` to parameter index for parameters
    pub param_indices: FxHashMap<NodeId, usize>,
    /// Maps `NodeId` to constraint for parameters
    pub constraints: FxHashMap<NodeId, Constraint>,
}

/// Emit Normal distribution log PDF for an observation.
///
/// Inputs: [mean, `std_dev`]
/// Returns: log p(observed | mean, `std_dev`)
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
    let normalized = builder.ins().fdiv(diff, std);
    let normalized_sq = builder.ins().fmul(normalized, normalized);
    let neg_half_normalized_sq = builder.ins().fmul(neg_half, normalized_sq);

    let log_pdf = builder.ins().fadd(neg_half_log_2pi, neg_log_std);
    builder.ins().fadd(log_pdf, neg_half_normalized_sq)
}

/// Emit Beta distribution log PDF for an observation.
///
/// Inputs: [alpha, beta]
/// Returns: log p(observed | alpha, beta)
pub fn emit_beta_observation(
    builder: &mut FunctionBuilder,
    inputs: &[NodeId],
    input_values: &FxHashMap<NodeId, Value>,
    constrained_values: &FxHashMap<NodeId, Value>,
    param_info: &ParameterInfo,
    observed: f64,
) -> Value {
    // Get distribution parameters (use constrained values if they're parameters)
    let alpha = get_value_for_node(inputs[0], input_values, constrained_values, param_info);
    let beta = get_value_for_node(inputs[1], input_values, constrained_values, param_info);

    let observed_val = builder.ins().f64const(observed);

    // Check if observed is in (0, 1)
    let zero = builder.ins().f64const(0.0);
    let one = builder.ins().f64const(1.0);
    let is_positive = builder.ins().fcmp(FloatCC::GreaterThan, observed_val, zero);
    let is_less_than_one = builder.ins().fcmp(FloatCC::LessThan, observed_val, one);

    // Compute log PDF for valid observed values
    let log_observed = emit_log_approx(builder, observed_val);
    let one_minus_observed = builder.ins().fsub(one, observed_val);
    let log_one_minus_observed = emit_log_approx(builder, one_minus_observed);

    // (α - 1) * log(x)
    let alpha_minus_one = builder.ins().fsub(alpha, one);
    let term1 = builder.ins().fmul(alpha_minus_one, log_observed);

    // (β - 1) * log(1 - x)
    let beta_minus_one = builder.ins().fsub(beta, one);
    let term2 = builder.ins().fmul(beta_minus_one, log_one_minus_observed);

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

    // Return -infinity for observed values outside (0, 1)
    let neg_inf = builder.ins().f64const(f64::NEG_INFINITY);
    let is_valid = builder.ins().band(is_positive, is_less_than_one);
    builder.ins().select(is_valid, log_pdf_valid, neg_inf)
}

/// Emit Gamma distribution log PDF for an observation.
///
/// Inputs: [shape, rate]
/// Returns: log p(observed | shape, rate)
pub fn emit_gamma_observation(
    builder: &mut FunctionBuilder,
    inputs: &[NodeId],
    input_values: &FxHashMap<NodeId, Value>,
    constrained_values: &FxHashMap<NodeId, Value>,
    param_info: &ParameterInfo,
    observed: f64,
) -> Value {
    // Get distribution parameters (use constrained values if they're parameters)
    let shape = get_value_for_node(inputs[0], input_values, constrained_values, param_info);
    let rate = get_value_for_node(inputs[1], input_values, constrained_values, param_info);

    let observed_val = builder.ins().f64const(observed);

    // Check if observed > 0 (Gamma only defined for positive values)
    let zero = builder.ins().f64const(0.0);
    let is_positive = builder.ins().fcmp(FloatCC::GreaterThan, observed_val, zero);

    // Compute log PDF for positive observed values
    let log_observed = emit_log_approx(builder, observed_val);
    let log_rate = emit_log_approx(builder, rate);
    let log_gamma_shape = emit_log_gamma_approx(builder, shape);

    // shape * log(rate)
    let term1 = builder.ins().fmul(shape, log_rate);

    // (shape - 1) * log(x)
    let one = builder.ins().f64const(1.0);
    let shape_minus_one = builder.ins().fsub(shape, one);
    let term2 = builder.ins().fmul(shape_minus_one, log_observed);

    // -rate * x
    let neg_rate = builder.ins().fneg(rate);
    let term3 = builder.ins().fmul(neg_rate, observed_val);

    // Combine terms
    let sum1 = builder.ins().fadd(term1, term2);
    let sum2 = builder.ins().fadd(sum1, term3);
    let log_pdf_positive = builder.ins().fsub(sum2, log_gamma_shape);

    // Return -infinity for non-positive observed values
    let neg_inf = builder.ins().f64const(f64::NEG_INFINITY);
    builder.ins().select(is_positive, log_pdf_positive, neg_inf)
}

/// Emit Normal prior log PDF.
///
/// Inputs: [`param_value`, mean, std]
/// Returns: log `p(param_value` | mean, std)
pub fn emit_normal_prior(
    builder: &mut FunctionBuilder,
    inputs: &[NodeId],
    input_values: &FxHashMap<NodeId, Value>,
    constrained_values: &FxHashMap<NodeId, Value>,
    param_info: &ParameterInfo,
) -> Value {
    // For prior, the first input is the parameter value itself
    // It should use the CONSTRAINED value
    let param_value = get_value_for_node(inputs[0], input_values, constrained_values, param_info);
    let mean = get_value_for_node(inputs[1], input_values, constrained_values, param_info);
    let std = get_value_for_node(inputs[2], input_values, constrained_values, param_info);

    // Compute Normal log PDF: -0.5 * log(2π) - log(σ) - 0.5 * ((x - μ) / σ)²
    let log_2pi = builder.ins().f64const(1.837_877_066_409_345_3);
    let neg_half = builder.ins().f64const(-0.5);
    let neg_half_log_2pi = builder.ins().fmul(neg_half, log_2pi);

    let log_std = emit_log_approx(builder, std);
    let neg_log_std = builder.ins().fneg(log_std);

    let diff = builder.ins().fsub(param_value, mean);
    let normalized = builder.ins().fdiv(diff, std);
    let normalized_sq = builder.ins().fmul(normalized, normalized);
    let neg_half_normalized_sq = builder.ins().fmul(neg_half, normalized_sq);

    let prior_log_prob = builder.ins().fadd(neg_half_log_2pi, neg_log_std);
    builder.ins().fadd(prior_log_prob, neg_half_normalized_sq)
}

/// Emit Beta prior log PDF.
///
/// Inputs: [`param_value`, alpha, beta]
/// Returns: log `p(param_value` | alpha, beta)
///
/// IMPORTANT: `param_value` should be in constrained space (0, 1)
pub fn emit_beta_prior(
    builder: &mut FunctionBuilder,
    inputs: &[NodeId],
    input_values: &FxHashMap<NodeId, Value>,
    constrained_values: &FxHashMap<NodeId, Value>,
    param_info: &ParameterInfo,
) -> Value {
    trace!("Computing Beta prior for parameter {:?}", inputs[0]);

    // For prior, the first input is the parameter value itself
    // It MUST use the CONSTRAINED value (in (0,1) interval)
    let param_value = get_value_for_node(inputs[0], input_values, constrained_values, param_info);
    let alpha = get_value_for_node(inputs[1], input_values, constrained_values, param_info);
    let beta = get_value_for_node(inputs[2], input_values, constrained_values, param_info);

    // Beta log PDF: (α - 1) * log(x) + (β - 1) * log(1 - x) - log B(α, β)
    let one = builder.ins().f64const(1.0);
    let alpha_minus_1 = builder.ins().fsub(alpha, one);
    let beta_minus_1 = builder.ins().fsub(beta, one);

    let log_param = emit_log_approx(builder, param_value);
    let one_minus_param = builder.ins().fsub(one, param_value);
    let log_one_minus_param = emit_log_approx(builder, one_minus_param);

    let term1 = builder.ins().fmul(alpha_minus_1, log_param);
    let term2 = builder.ins().fmul(beta_minus_1, log_one_minus_param);

    // log B(α, β) = log Γ(α) + log Γ(β) - log Γ(α + β)
    let log_gamma_alpha = emit_log_gamma_approx(builder, alpha);
    let log_gamma_beta = emit_log_gamma_approx(builder, beta);
    let alpha_plus_beta = builder.ins().fadd(alpha, beta);
    let log_gamma_alpha_plus_beta = emit_log_gamma_approx(builder, alpha_plus_beta);

    let log_beta_fn = builder.ins().fadd(log_gamma_alpha, log_gamma_beta);
    let log_beta_fn = builder.ins().fsub(log_beta_fn, log_gamma_alpha_plus_beta);

    // Final log PDF
    let sum = builder.ins().fadd(term1, term2);
    builder.ins().fsub(sum, log_beta_fn)
}

/// Emit Gamma prior log PDF.
///
/// Inputs: [`param_value`, shape, rate]
/// Returns: log `p(param_value` | shape, rate)
///
/// IMPORTANT: `param_value` should be in constrained space (0, ∞)
pub fn emit_gamma_prior(
    builder: &mut FunctionBuilder,
    inputs: &[NodeId],
    input_values: &FxHashMap<NodeId, Value>,
    constrained_values: &FxHashMap<NodeId, Value>,
    param_info: &ParameterInfo,
) -> Value {
    trace!("Computing Gamma prior for parameter {:?}", inputs[0]);

    // For prior, the first input is the parameter value itself
    // It MUST use the CONSTRAINED value (positive)
    let param_value = get_value_for_node(inputs[0], input_values, constrained_values, param_info);
    let shape = get_value_for_node(inputs[1], input_values, constrained_values, param_info);
    let rate = get_value_for_node(inputs[2], input_values, constrained_values, param_info);

    // Gamma log PDF: α * log(β) - log(Γ(α)) + (α - 1) * log(x) - β * x
    let log_rate = emit_log_approx(builder, rate);
    let shape_log_rate = builder.ins().fmul(shape, log_rate);

    let log_gamma_shape = emit_log_gamma_approx(builder, shape);

    let one = builder.ins().f64const(1.0);
    let shape_minus_1 = builder.ins().fsub(shape, one);
    let log_param = emit_log_approx(builder, param_value);
    let shape_minus_1_log_param = builder.ins().fmul(shape_minus_1, log_param);

    let rate_param = builder.ins().fmul(rate, param_value);
    let neg_rate_param = builder.ins().fneg(rate_param);

    let result = builder.ins().fadd(shape_log_rate, shape_minus_1_log_param);
    let result = builder.ins().fadd(result, neg_rate_param);
    builder.ins().fsub(result, log_gamma_shape)
}

/// Emit Uniform prior log PDF.
///
/// Inputs: [`param_value`, low, high]
/// Returns: log `p(param_value` | low, high)
pub fn emit_uniform_prior(
    builder: &mut FunctionBuilder,
    inputs: &[NodeId],
    input_values: &FxHashMap<NodeId, Value>,
    constrained_values: &FxHashMap<NodeId, Value>,
    param_info: &ParameterInfo,
) -> Value {
    // Note: param_value is not actually used in the uniform log PDF calculation
    // (it's constant within the bounds), but we keep it for consistency
    let _param_value = get_value_for_node(inputs[0], input_values, constrained_values, param_info);
    let low = get_value_for_node(inputs[1], input_values, constrained_values, param_info);
    let high = get_value_for_node(inputs[2], input_values, constrained_values, param_info);

    // Uniform log PDF: -log(high - low)
    let width = builder.ins().fsub(high, low);
    let log_width = emit_log_approx(builder, width);
    builder.ins().fneg(log_width)
}

/// Helper function to get the appropriate value for a node.
///
/// If the node is a parameter with a constraint, use the constrained value.
/// Otherwise, use the regular value.
fn get_value_for_node(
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
