//! Continuous probability distribution functions for JIT compilation.
//!
//! This module contains functions for emitting JIT code for continuous
//! probability distributions, focusing on observation operations and
//! the still-used sample (prior) log-pdf functions.

use cranelift::prelude::*;
use fxhash::FxHashMap;
use tracing::trace;

use super::ParameterInfo;
use crate::infrastructure::ir::NodeId;
use crate::jit::ir_compiler::math::{emit_digamma_approx, emit_exp_approx, emit_log_approx, emit_log_gamma_approx};

/// Helper to get the correct value for a node based on parameter info.
fn get_value_for_node(
    node_id: NodeId,
    input_values: &FxHashMap<NodeId, Value>,
    constrained_values: &FxHashMap<NodeId, Value>,
    param_info: &ParameterInfo,
) -> Value {
    // Check if this node is a parameter and needs constrained value
    if param_info.param_indices.contains_key(&node_id) && constrained_values.contains_key(&node_id) {
        *constrained_values
            .get(&node_id)
            .expect("Constrained value should exist")
    } else {
        *input_values.get(&node_id).expect("Value should exist in input_values")
    }
}

/// Emit Normal observation log PDF.
///
/// Inputs: [mean, std]
/// Returns: log p(observed | mean, std)
pub fn emit_normal_observation(
    builder: &mut FunctionBuilder,
    inputs: &[NodeId],
    input_values: &FxHashMap<NodeId, Value>,
    constrained_values: &FxHashMap<NodeId, Value>,
    param_info: &ParameterInfo,
    observed: f64,
) -> Value {
    let mean = get_value_for_node(inputs[0], input_values, constrained_values, param_info);
    let std = get_value_for_node(inputs[1], input_values, constrained_values, param_info);

    // Compute Normal log PDF for the observed value
    let observed_val = builder.ins().f64const(observed);
    let log_2pi = builder.ins().f64const(1.837_877_066_409_345_3);
    let neg_half = builder.ins().f64const(-0.5);
    let neg_half_log_2pi = builder.ins().fmul(neg_half, log_2pi);

    let log_std = emit_log_approx(builder, std);
    let neg_log_std = builder.ins().fneg(log_std);

    let diff = builder.ins().fsub(observed_val, mean);
    let normalized = builder.ins().fdiv(diff, std);
    let normalized_sq = builder.ins().fmul(normalized, normalized);
    let neg_half_normalized_sq = builder.ins().fmul(neg_half, normalized_sq);

    let log_prob = builder.ins().fadd(neg_half_log_2pi, neg_log_std);
    builder.ins().fadd(log_prob, neg_half_normalized_sq)
}

/// Emit Beta observation log PDF.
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
    trace!("Computing Beta observation for value {}", observed);

    let alpha = get_value_for_node(inputs[0], input_values, constrained_values, param_info);
    let beta = get_value_for_node(inputs[1], input_values, constrained_values, param_info);

    // Safety: clamp observed value to avoid numerical issues at boundaries
    const EPSILON: f64 = 1e-10;
    let observed_clamped = observed.max(EPSILON).min(1.0 - EPSILON);
    let observed_val = builder.ins().f64const(observed_clamped);

    let one = builder.ins().f64const(1.0);
    let one_minus_observed = builder.ins().f64const(1.0 - observed_clamped);

    // Compute beta function normalization
    let log_gamma_alpha = emit_log_gamma_approx(builder, alpha);
    let log_gamma_beta = emit_log_gamma_approx(builder, beta);
    let alpha_plus_beta = builder.ins().fadd(alpha, beta);
    let log_gamma_sum = emit_log_gamma_approx(builder, alpha_plus_beta);
    let log_beta_fn = builder.ins().fadd(log_gamma_alpha, log_gamma_beta);
    let log_beta_fn = builder.ins().fsub(log_beta_fn, log_gamma_sum);

    // Compute (α - 1) * log(x) + (β - 1) * log(1 - x)
    let alpha_minus_one = builder.ins().fsub(alpha, one);
    let beta_minus_one = builder.ins().fsub(beta, one);
    let log_observed = builder.ins().f64const(observed_clamped.ln());
    let log_one_minus_observed = builder.ins().f64const((1.0 - observed_clamped).ln());
    let term1 = builder.ins().fmul(alpha_minus_one, log_observed);
    let term2 = builder.ins().fmul(beta_minus_one, log_one_minus_observed);

    let log_prob = builder.ins().fadd(term1, term2);
    builder.ins().fsub(log_prob, log_beta_fn)
}

/// Emit Gamma observation log PDF.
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
    let shape = get_value_for_node(inputs[0], input_values, constrained_values, param_info);
    let rate = get_value_for_node(inputs[1], input_values, constrained_values, param_info);

    // Safety: ensure positive observed value
    const EPSILON: f64 = 1e-10;
    let observed_clamped = observed.max(EPSILON);
    let observed_val = builder.ins().f64const(observed_clamped);

    // Compute Gamma log PDF: (α - 1) * log(x) - β * x - log(Γ(α)) + α * log(β)
    let one = builder.ins().f64const(1.0);
    let shape_minus_one = builder.ins().fsub(shape, one);
    let log_observed = builder.ins().f64const(observed_clamped.ln());
    let term1 = builder.ins().fmul(shape_minus_one, log_observed);

    let term2 = builder.ins().fmul(rate, observed_val);
    let neg_term2 = builder.ins().fneg(term2);

    let log_gamma_shape = emit_log_gamma_approx(builder, shape);
    let neg_log_gamma_shape = builder.ins().fneg(log_gamma_shape);

    let log_rate = emit_log_approx(builder, rate);
    let term4 = builder.ins().fmul(shape, log_rate);

    let log_prob = builder.ins().fadd(term1, neg_term2);
    let log_prob = builder.ins().fadd(log_prob, neg_log_gamma_shape);
    builder.ins().fadd(log_prob, term4)
}

// Bernoulli is a discrete distribution and is defined in discrete.rs

// Sample log probability functions (for prior sampling)
pub fn emit_normal_sample_log_prob(builder: &mut FunctionBuilder, value: Value, mean: Value, std: Value) -> Value {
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

    let log_prob = builder.ins().fadd(neg_half_log_2pi, neg_log_std);
    builder.ins().fadd(log_prob, neg_half_normalized_sq)
}

pub fn emit_gamma_sample_log_prob(builder: &mut FunctionBuilder, value: Value, shape: Value, rate: Value) -> Value {
    // Safety: ensure positive value
    const EPSILON: f64 = 1e-10;
    let epsilon_val = builder.ins().f64const(EPSILON);
    let value = builder.ins().fmax(value, epsilon_val);

    // Compute Gamma log PDF: (α - 1) * log(x) - β * x - log(Γ(α)) + α * log(β)
    let one = builder.ins().f64const(1.0);
    let shape_minus_one = builder.ins().fsub(shape, one);
    let log_x = emit_log_approx(builder, value);
    let term1 = builder.ins().fmul(shape_minus_one, log_x);

    let term2 = builder.ins().fmul(rate, value);
    let neg_term2 = builder.ins().fneg(term2);

    let log_gamma_shape = emit_log_gamma_approx(builder, shape);
    let neg_log_gamma_shape = builder.ins().fneg(log_gamma_shape);

    let log_rate = emit_log_approx(builder, rate);
    let term4 = builder.ins().fmul(shape, log_rate);

    let log_prob = builder.ins().fadd(term1, neg_term2);
    let log_prob = builder.ins().fadd(log_prob, neg_log_gamma_shape);
    builder.ins().fadd(log_prob, term4)
}

pub fn emit_beta_sample_log_prob(builder: &mut FunctionBuilder, value: Value, alpha: Value, beta: Value) -> Value {
    // Safety: clamp to avoid numerical issues at boundaries
    const EPSILON: f64 = 1e-10;
    let epsilon_val = builder.ins().f64const(EPSILON);
    let one_minus_epsilon = builder.ins().f64const(1.0 - EPSILON);
    let value = builder.ins().fmax(value, epsilon_val);
    let value = builder.ins().fmin(value, one_minus_epsilon);

    let one = builder.ins().f64const(1.0);
    let one_minus_x = builder.ins().fsub(one, value);

    // Compute beta function normalization
    let log_gamma_alpha = emit_log_gamma_approx(builder, alpha);
    let log_gamma_beta = emit_log_gamma_approx(builder, beta);
    let alpha_plus_beta = builder.ins().fadd(alpha, beta);
    let log_gamma_sum = emit_log_gamma_approx(builder, alpha_plus_beta);
    let log_beta_fn = builder.ins().fadd(log_gamma_alpha, log_gamma_beta);
    let log_beta_fn = builder.ins().fsub(log_beta_fn, log_gamma_sum);

    // Compute (α - 1) * log(x) + (β - 1) * log(1 - x)
    let alpha_minus_one = builder.ins().fsub(alpha, one);
    let beta_minus_one = builder.ins().fsub(beta, one);
    let log_x = emit_log_approx(builder, value);
    let log_one_minus_x = emit_log_approx(builder, one_minus_x);
    let term1 = builder.ins().fmul(alpha_minus_one, log_x);
    let term2 = builder.ins().fmul(beta_minus_one, log_one_minus_x);

    let log_prob = builder.ins().fadd(term1, term2);
    builder.ins().fsub(log_prob, log_beta_fn)
}

pub fn emit_uniform_sample_log_prob(builder: &mut FunctionBuilder, _value: Value, low: Value, high: Value) -> Value {
    // Uniform prior: -log(high - low)
    let range = builder.ins().fsub(high, low);
    let log_range = emit_log_approx(builder, range);
    builder.ins().fneg(log_range)
}

// The remaining functions are for observation operations that haven't been integrated yet
// but are kept for future use

pub fn emit_exponential_observation(
    builder: &mut FunctionBuilder,
    inputs: &[NodeId],
    input_values: &FxHashMap<NodeId, Value>,
    constrained_values: &FxHashMap<NodeId, Value>,
    param_info: &ParameterInfo,
    observed: f64,
) -> Value {
    let rate = get_value_for_node(inputs[0], input_values, constrained_values, param_info);

    // Exponential log PDF: log(λ) - λ*x
    let observed_val = builder.ins().f64const(observed);
    let log_rate = emit_log_approx(builder, rate);
    let rate_times_x = builder.ins().fmul(rate, observed_val);
    let neg_rate_times_x = builder.ins().fneg(rate_times_x);
    builder.ins().fadd(log_rate, neg_rate_times_x)
}

pub fn emit_exponential_sample_log_prob(
    builder: &mut FunctionBuilder,
    inputs: &[NodeId],
    input_values: &FxHashMap<NodeId, Value>,
    constrained_values: &FxHashMap<NodeId, Value>,
    param_info: &ParameterInfo,
) -> Value {
    let value = get_value_for_node(inputs[0], input_values, constrained_values, param_info);
    let rate = get_value_for_node(inputs[1], input_values, constrained_values, param_info);

    // Exponential log PDF: log(λ) - λ*x
    let log_rate = emit_log_approx(builder, rate);
    let rate_times_x = builder.ins().fmul(rate, value);
    let neg_rate_times_x = builder.ins().fneg(rate_times_x);
    builder.ins().fadd(log_rate, neg_rate_times_x)
}

pub fn emit_lognormal_sample_log_prob(builder: &mut FunctionBuilder, value: Value, mu: Value, sigma: Value) -> Value {
    // Lognormal log PDF: -log(x) - log(σ) - 0.5*log(2π) - 0.5*((log(x) - μ)/σ)²
    // Safety: ensure positive value
    const EPSILON: f64 = 1e-10;
    let epsilon_val = builder.ins().f64const(EPSILON);
    let value = builder.ins().fmax(value, epsilon_val);

    let log_x = emit_log_approx(builder, value);
    let neg_log_x = builder.ins().fneg(log_x);
    let log_sigma = emit_log_approx(builder, sigma);
    let neg_log_sigma = builder.ins().fneg(log_sigma);

    let log_2pi = builder.ins().f64const(1.837_877_066_409_345_3);
    let neg_half = builder.ins().f64const(-0.5);
    let neg_half_log_2pi = builder.ins().fmul(neg_half, log_2pi);

    let diff = builder.ins().fsub(log_x, mu);
    let normalized = builder.ins().fdiv(diff, sigma);
    let normalized_sq = builder.ins().fmul(normalized, normalized);
    let neg_half_normalized_sq = builder.ins().fmul(neg_half, normalized_sq);

    let log_prob = builder.ins().fadd(neg_log_x, neg_log_sigma);
    let log_prob = builder.ins().fadd(log_prob, neg_half_log_2pi);
    builder.ins().fadd(log_prob, neg_half_normalized_sq)
}

pub fn emit_laplace_sample_log_prob(
    builder: &mut FunctionBuilder,
    value: Value,
    location: Value,
    scale: Value,
) -> Value {
    // Laplace log PDF: -log(2b) - |x - μ|/b
    let two = builder.ins().f64const(2.0);
    let two_scale = builder.ins().fmul(two, scale);
    let log_two_scale = emit_log_approx(builder, two_scale);
    let neg_log_two_scale = builder.ins().fneg(log_two_scale);

    let diff = builder.ins().fsub(value, location);
    let abs_diff = builder.ins().fabs(diff);
    let abs_diff_over_scale = builder.ins().fdiv(abs_diff, scale);
    let neg_abs_diff_over_scale = builder.ins().fneg(abs_diff_over_scale);

    builder.ins().fadd(neg_log_two_scale, neg_abs_diff_over_scale)
}

pub fn emit_cauchy_sample_log_prob(
    builder: &mut FunctionBuilder,
    value: Value,
    location: Value,
    scale: Value,
) -> Value {
    // Cauchy log PDF: -log(π) - log(s) - log(1 + ((x - x₀)/s)²)
    let pi = builder.ins().f64const(std::f64::consts::PI);
    let log_pi = builder.ins().f64const(std::f64::consts::PI.ln());
    let neg_log_pi = builder.ins().fneg(log_pi);

    let log_scale = emit_log_approx(builder, scale);
    let neg_log_scale = builder.ins().fneg(log_scale);

    let diff = builder.ins().fsub(value, location);
    let normalized = builder.ins().fdiv(diff, scale);
    let normalized_sq = builder.ins().fmul(normalized, normalized);
    let one = builder.ins().f64const(1.0);
    let one_plus_normalized_sq = builder.ins().fadd(one, normalized_sq);
    let log_one_plus = emit_log_approx(builder, one_plus_normalized_sq);
    let neg_log_one_plus = builder.ins().fneg(log_one_plus);

    let log_prob = builder.ins().fadd(neg_log_pi, neg_log_scale);
    builder.ins().fadd(log_prob, neg_log_one_plus)
}

pub fn emit_student_t_sample_log_prob(builder: &mut FunctionBuilder, value: Value, df: Value) -> Value {
    // Student-t log PDF (standard, location=0, scale=1):
    // log(Γ((ν+1)/2)) - log(Γ(ν/2)) - 0.5*log(πν) - ((ν+1)/2)*log(1 + x²/ν)
    let one = builder.ins().f64const(1.0);
    let half = builder.ins().f64const(0.5);
    let pi = builder.ins().f64const(std::f64::consts::PI);

    let df_plus_1 = builder.ins().fadd(df, one);
    let df_plus_1_half = builder.ins().fmul(df_plus_1, half);
    let df_half = builder.ins().fmul(df, half);

    let log_gamma_df_plus_1_half = emit_log_gamma_approx(builder, df_plus_1_half);
    let log_gamma_df_half = emit_log_gamma_approx(builder, df_half);

    let pi_df = builder.ins().fmul(pi, df);
    let log_pi_df = emit_log_approx(builder, pi_df);
    let half_log_pi_df = builder.ins().fmul(half, log_pi_df);
    let neg_half_log_pi_df = builder.ins().fneg(half_log_pi_df);

    let value_sq = builder.ins().fmul(value, value);
    let value_sq_over_df = builder.ins().fdiv(value_sq, df);
    let one_plus_value_sq_over_df = builder.ins().fadd(one, value_sq_over_df);
    let log_one_plus = emit_log_approx(builder, one_plus_value_sq_over_df);
    let neg_df_plus_1_half = builder.ins().fneg(df_plus_1_half);
    let last_term = builder.ins().fmul(neg_df_plus_1_half, log_one_plus);

    let log_prob = builder.ins().fsub(log_gamma_df_plus_1_half, log_gamma_df_half);
    let log_prob = builder.ins().fadd(log_prob, neg_half_log_pi_df);
    builder.ins().fadd(log_prob, last_term)
}

pub fn emit_inverse_gamma_sample_log_prob(
    builder: &mut FunctionBuilder,
    value: Value,
    shape: Value,
    scale: Value,
) -> Value {
    // Inverse Gamma log PDF: α*log(β) - log(Γ(α)) - (α+1)*log(x) - β/x
    let log_scale = emit_log_approx(builder, scale);
    let shape_log_scale = builder.ins().fmul(shape, log_scale);
    let log_gamma_shape = emit_log_gamma_approx(builder, shape);
    let neg_log_gamma_shape = builder.ins().fneg(log_gamma_shape);

    let one = builder.ins().f64const(1.0);
    let shape_plus_1 = builder.ins().fadd(shape, one);
    let log_value = emit_log_approx(builder, value);
    let shape_plus_1_log_value = builder.ins().fmul(shape_plus_1, log_value);
    let neg_shape_plus_1_log_value = builder.ins().fneg(shape_plus_1_log_value);

    let scale_over_value = builder.ins().fdiv(scale, value);
    let neg_scale_over_value = builder.ins().fneg(scale_over_value);

    let log_prob = builder.ins().fadd(shape_log_scale, neg_log_gamma_shape);
    let log_prob = builder.ins().fadd(log_prob, neg_shape_plus_1_log_value);
    builder.ins().fadd(log_prob, neg_scale_over_value)
}

pub fn emit_half_cauchy_sample_log_prob(builder: &mut FunctionBuilder, value: Value, scale: Value) -> Value {
    // Half-Cauchy log PDF: log(2) - log(π) - log(s) - log(1 + (x/s)²)
    // This is for x ≥ 0 only
    let two = builder.ins().f64const(2.0);
    let log_two = builder.ins().f64const(2.0_f64.ln());
    let pi = builder.ins().f64const(std::f64::consts::PI);
    let log_pi = builder.ins().f64const(std::f64::consts::PI.ln());
    let neg_log_pi = builder.ins().fneg(log_pi);

    let log_scale = emit_log_approx(builder, scale);
    let neg_log_scale = builder.ins().fneg(log_scale);

    let normalized = builder.ins().fdiv(value, scale);
    let normalized_sq = builder.ins().fmul(normalized, normalized);
    let one = builder.ins().f64const(1.0);
    let one_plus_normalized_sq = builder.ins().fadd(one, normalized_sq);
    let log_one_plus = emit_log_approx(builder, one_plus_normalized_sq);
    let neg_log_one_plus = builder.ins().fneg(log_one_plus);

    let log_prob = builder.ins().fadd(log_two, neg_log_pi);
    let log_prob = builder.ins().fadd(log_prob, neg_log_scale);
    builder.ins().fadd(log_prob, neg_log_one_plus)
}

pub fn emit_chi_square_sample_log_prob(builder: &mut FunctionBuilder, value: Value, df: Value) -> Value {
    // Chi-square is a special case of Gamma(k/2, 1/2)
    let half = builder.ins().f64const(0.5);
    let shape = builder.ins().fmul(df, half);
    let rate = half;
    emit_gamma_sample_log_prob(builder, value, shape, rate)
}

pub fn emit_logistic_sample_log_prob(
    builder: &mut FunctionBuilder,
    value: Value,
    location: Value,
    scale: Value,
) -> Value {
    // Logistic log PDF: -(x - μ)/s - log(s) - 2*log(1 + exp(-(x - μ)/s))
    let diff = builder.ins().fsub(value, location);
    let normalized = builder.ins().fdiv(diff, scale);
    let neg_normalized = builder.ins().fneg(normalized);

    let log_scale = emit_log_approx(builder, scale);
    let neg_log_scale = builder.ins().fneg(log_scale);

    let exp_neg_normalized = emit_exp_approx(builder, neg_normalized);
    let one = builder.ins().f64const(1.0);
    let one_plus_exp = builder.ins().fadd(one, exp_neg_normalized);
    let log_one_plus_exp = emit_log_approx(builder, one_plus_exp);
    let two = builder.ins().f64const(2.0);
    let two_log_one_plus_exp = builder.ins().fmul(two, log_one_plus_exp);
    let neg_two_log = builder.ins().fneg(two_log_one_plus_exp);

    let log_prob = builder.ins().fadd(neg_normalized, neg_log_scale);
    builder.ins().fadd(log_prob, neg_two_log)
}

pub fn emit_weibull_sample_log_prob(builder: &mut FunctionBuilder, value: Value, shape: Value, scale: Value) -> Value {
    // Weibull log PDF: log(k/λ) + (k-1)*log(x/λ) - (x/λ)^k
    let k_over_lambda = builder.ins().fdiv(shape, scale);
    let log_k_over_lambda = emit_log_approx(builder, k_over_lambda);

    let x_over_lambda = builder.ins().fdiv(value, scale);
    let log_x_over_lambda = emit_log_approx(builder, x_over_lambda);
    let one = builder.ins().f64const(1.0);
    let k_minus_1 = builder.ins().fsub(shape, one);
    let term2 = builder.ins().fmul(k_minus_1, log_x_over_lambda);

    // (x/λ)^k using x^y = exp(y * log(x))
    let k_times_log = builder.ins().fmul(shape, log_x_over_lambda);
    let x_over_lambda_pow_k = emit_exp_approx(builder, k_times_log);
    let neg_term3 = builder.ins().fneg(x_over_lambda_pow_k);

    let log_prob = builder.ins().fadd(log_k_over_lambda, term2);
    builder.ins().fadd(log_prob, neg_term3)
}

pub fn emit_f_distribution_sample_log_prob(
    builder: &mut FunctionBuilder,
    value: Value,
    df1: Value,
    df2: Value,
) -> Value {
    // F-distribution log PDF:
    // 0.5*(d1*log(d1) + d2*log(d2)) + (d1/2 - 1)*log(x) - 0.5*(d1+d2)*log(d1*x + d2) - log(B(d1/2, d2/2))
    let half = builder.ins().f64const(0.5);
    let one = builder.ins().f64const(1.0);

    let log_df1 = emit_log_approx(builder, df1);
    let d1_log_d1 = builder.ins().fmul(df1, log_df1);
    let log_df2 = emit_log_approx(builder, df2);
    let d2_log_d2 = builder.ins().fmul(df2, log_df2);
    let sum_logs = builder.ins().fadd(d1_log_d1, d2_log_d2);
    let half_sum_logs = builder.ins().fmul(half, sum_logs);

    let d1_half = builder.ins().fmul(df1, half);
    let d1_half_minus_1 = builder.ins().fsub(d1_half, one);
    let log_x = emit_log_approx(builder, value);
    let term2 = builder.ins().fmul(d1_half_minus_1, log_x);

    let d1_x = builder.ins().fmul(df1, value);
    let d1_x_plus_d2 = builder.ins().fadd(d1_x, df2);
    let log_d1_x_plus_d2 = emit_log_approx(builder, d1_x_plus_d2);
    let d1_plus_d2 = builder.ins().fadd(df1, df2);
    let half_d1_plus_d2 = builder.ins().fmul(half, d1_plus_d2);
    let term3 = builder.ins().fmul(half_d1_plus_d2, log_d1_x_plus_d2);
    let neg_term3 = builder.ins().fneg(term3);

    // log(B(d1/2, d2/2))
    let d2_half = builder.ins().fmul(df2, half);
    let log_gamma_d1_half = emit_log_gamma_approx(builder, d1_half);
    let log_gamma_d2_half = emit_log_gamma_approx(builder, d2_half);
    let d1_half_plus_d2_half = builder.ins().fadd(d1_half, d2_half);
    let log_gamma_sum = emit_log_gamma_approx(builder, d1_half_plus_d2_half);
    let log_beta = builder.ins().fadd(log_gamma_d1_half, log_gamma_d2_half);
    let log_beta = builder.ins().fsub(log_beta, log_gamma_sum);
    let neg_log_beta = builder.ins().fneg(log_beta);

    let log_prob = builder.ins().fadd(half_sum_logs, term2);
    let log_prob = builder.ins().fadd(log_prob, neg_term3);
    builder.ins().fadd(log_prob, neg_log_beta)
}

pub fn emit_lognormal_observation(
    builder: &mut FunctionBuilder,
    inputs: &[NodeId],
    input_values: &FxHashMap<NodeId, Value>,
    constrained_values: &FxHashMap<NodeId, Value>,
    param_info: &ParameterInfo,
    observed: f64,
) -> Value {
    let mu = get_value_for_node(inputs[0], input_values, constrained_values, param_info);
    let sigma = get_value_for_node(inputs[1], input_values, constrained_values, param_info);

    // Lognormal log PDF: -log(x) - log(σ) - 0.5*log(2π) - 0.5*((log(x) - μ)/σ)²
    const EPSILON: f64 = 1e-10;
    let observed_clamped = observed.max(EPSILON);
    let observed_val = builder.ins().f64const(observed_clamped);
    let log_observed = builder.ins().f64const(observed_clamped.ln());

    let neg_log_observed = builder.ins().fneg(log_observed);
    let log_sigma = emit_log_approx(builder, sigma);
    let neg_log_sigma = builder.ins().fneg(log_sigma);

    let log_2pi = builder.ins().f64const(1.837_877_066_409_345_3);
    let neg_half = builder.ins().f64const(-0.5);
    let neg_half_log_2pi = builder.ins().fmul(neg_half, log_2pi);

    let diff = builder.ins().fsub(log_observed, mu);
    let normalized = builder.ins().fdiv(diff, sigma);
    let normalized_sq = builder.ins().fmul(normalized, normalized);
    let neg_half_normalized_sq = builder.ins().fmul(neg_half, normalized_sq);

    let log_prob = builder.ins().fadd(neg_log_observed, neg_log_sigma);
    let log_prob = builder.ins().fadd(log_prob, neg_half_log_2pi);
    builder.ins().fadd(log_prob, neg_half_normalized_sq)
}

pub fn emit_laplace_observation(
    builder: &mut FunctionBuilder,
    inputs: &[NodeId],
    input_values: &FxHashMap<NodeId, Value>,
    constrained_values: &FxHashMap<NodeId, Value>,
    param_info: &ParameterInfo,
    observed: f64,
) -> Value {
    let location = get_value_for_node(inputs[0], input_values, constrained_values, param_info);
    let scale = get_value_for_node(inputs[1], input_values, constrained_values, param_info);

    // Laplace log PDF: -log(2b) - |x-μ|/b
    let observed_val = builder.ins().f64const(observed);
    let two = builder.ins().f64const(2.0);
    let two_scale = builder.ins().fmul(two, scale);
    let log_two_scale = emit_log_approx(builder, two_scale);
    let neg_log_two_scale = builder.ins().fneg(log_two_scale);

    let diff = builder.ins().fsub(observed_val, location);
    let abs_diff = builder.ins().fabs(diff);
    let normalized = builder.ins().fdiv(abs_diff, scale);
    let neg_normalized = builder.ins().fneg(normalized);

    builder.ins().fadd(neg_log_two_scale, neg_normalized)
}

pub fn emit_cauchy_observation(
    builder: &mut FunctionBuilder,
    inputs: &[NodeId],
    input_values: &FxHashMap<NodeId, Value>,
    constrained_values: &FxHashMap<NodeId, Value>,
    param_info: &ParameterInfo,
    observed: f64,
) -> Value {
    let location = get_value_for_node(inputs[0], input_values, constrained_values, param_info);
    let scale = get_value_for_node(inputs[1], input_values, constrained_values, param_info);

    // Cauchy log PDF: -log(πb) - log(1 + ((x-μ)/b)²)
    let observed_val = builder.ins().f64const(observed);
    let pi = builder.ins().f64const(std::f64::consts::PI);
    let pi_scale = builder.ins().fmul(pi, scale);
    let log_pi_scale = emit_log_approx(builder, pi_scale);
    let neg_log_pi_scale = builder.ins().fneg(log_pi_scale);

    let diff = builder.ins().fsub(observed_val, location);
    let normalized = builder.ins().fdiv(diff, scale);
    let normalized_sq = builder.ins().fmul(normalized, normalized);
    let one = builder.ins().f64const(1.0);
    let one_plus_normalized_sq = builder.ins().fadd(one, normalized_sq);
    let log_denominator = emit_log_approx(builder, one_plus_normalized_sq);
    let neg_log_denominator = builder.ins().fneg(log_denominator);

    builder.ins().fadd(neg_log_pi_scale, neg_log_denominator)
}

pub fn emit_student_t_observation(
    builder: &mut FunctionBuilder,
    inputs: &[NodeId],
    input_values: &FxHashMap<NodeId, Value>,
    constrained_values: &FxHashMap<NodeId, Value>,
    param_info: &ParameterInfo,
    observed: f64,
) -> Value {
    let nu = get_value_for_node(inputs[0], input_values, constrained_values, param_info);
    let location = get_value_for_node(inputs[1], input_values, constrained_values, param_info);
    let scale = get_value_for_node(inputs[2], input_values, constrained_values, param_info);

    // Student's T log PDF is complex, involving gamma functions
    // Simplified implementation
    let observed_val = builder.ins().f64const(observed);
    let diff = builder.ins().fsub(observed_val, location);
    let normalized = builder.ins().fdiv(diff, scale);
    let normalized_sq = builder.ins().fmul(normalized, normalized);

    let one = builder.ins().f64const(1.0);
    let normalized_sq_over_nu = builder.ins().fdiv(normalized_sq, nu);
    let one_plus_term = builder.ins().fadd(one, normalized_sq_over_nu);

    let nu_plus_one = builder.ins().fadd(nu, one);
    let neg_half_nu_plus_one = builder.ins().f64const(-0.5);
    let exponent = builder.ins().fmul(neg_half_nu_plus_one, nu_plus_one);

    let log_term = emit_log_approx(builder, one_plus_term);
    let scaled_log = builder.ins().fmul(exponent, log_term);

    // Add normalization terms (simplified)
    let log_scale = emit_log_approx(builder, scale);
    let neg_log_scale = builder.ins().fneg(log_scale);

    builder.ins().fadd(scaled_log, neg_log_scale)
}

pub fn emit_inverse_gamma_observation(
    builder: &mut FunctionBuilder,
    inputs: &[NodeId],
    input_values: &FxHashMap<NodeId, Value>,
    constrained_values: &FxHashMap<NodeId, Value>,
    param_info: &ParameterInfo,
    observed: f64,
) -> Value {
    let shape = get_value_for_node(inputs[0], input_values, constrained_values, param_info);
    let scale = get_value_for_node(inputs[1], input_values, constrained_values, param_info);

    // Inverse Gamma log PDF: α*log(β) - log(Γ(α)) - (α+1)*log(x) - β/x
    const EPSILON: f64 = 1e-10;
    let observed_clamped = observed.max(EPSILON);
    let observed_val = builder.ins().f64const(observed_clamped);
    let log_observed = builder.ins().f64const(observed_clamped.ln());

    let log_scale = emit_log_approx(builder, scale);
    let shape_log_scale = builder.ins().fmul(shape, log_scale);

    let log_gamma_shape = emit_log_gamma_approx(builder, shape);
    let neg_log_gamma_shape = builder.ins().fneg(log_gamma_shape);

    let one = builder.ins().f64const(1.0);
    let shape_plus_one = builder.ins().fadd(shape, one);
    let neg_shape_plus_one = builder.ins().fneg(shape_plus_one);
    let term3 = builder.ins().fmul(neg_shape_plus_one, log_observed);

    let scale_over_x = builder.ins().fdiv(scale, observed_val);
    let neg_scale_over_x = builder.ins().fneg(scale_over_x);

    let log_prob = builder.ins().fadd(shape_log_scale, neg_log_gamma_shape);
    let log_prob = builder.ins().fadd(log_prob, term3);
    builder.ins().fadd(log_prob, neg_scale_over_x)
}

pub fn emit_half_cauchy_observation(
    builder: &mut FunctionBuilder,
    inputs: &[NodeId],
    input_values: &FxHashMap<NodeId, Value>,
    constrained_values: &FxHashMap<NodeId, Value>,
    param_info: &ParameterInfo,
    observed: f64,
) -> Value {
    let scale = get_value_for_node(inputs[0], input_values, constrained_values, param_info);

    // Half-Cauchy log PDF: log(2) - log(πb) - log(1 + (x/b)²)
    const EPSILON: f64 = 1e-10;
    let observed_clamped = observed.max(EPSILON);
    let observed_val = builder.ins().f64const(observed_clamped);

    let log_two = builder.ins().f64const(std::f64::consts::LN_2);
    let pi = builder.ins().f64const(std::f64::consts::PI);
    let pi_scale = builder.ins().fmul(pi, scale);
    let log_pi_scale = emit_log_approx(builder, pi_scale);
    let neg_log_pi_scale = builder.ins().fneg(log_pi_scale);

    let normalized = builder.ins().fdiv(observed_val, scale);
    let normalized_sq = builder.ins().fmul(normalized, normalized);
    let one = builder.ins().f64const(1.0);
    let one_plus_normalized_sq = builder.ins().fadd(one, normalized_sq);
    let log_denominator = emit_log_approx(builder, one_plus_normalized_sq);
    let neg_log_denominator = builder.ins().fneg(log_denominator);

    let log_prob = builder.ins().fadd(log_two, neg_log_pi_scale);
    builder.ins().fadd(log_prob, neg_log_denominator)
}

pub fn emit_chi_square_observation(
    builder: &mut FunctionBuilder,
    inputs: &[NodeId],
    input_values: &FxHashMap<NodeId, Value>,
    constrained_values: &FxHashMap<NodeId, Value>,
    param_info: &ParameterInfo,
    observed: f64,
) -> Value {
    let nu = get_value_for_node(inputs[0], input_values, constrained_values, param_info);

    // Chi-square log PDF: (ν/2 - 1)*log(x) - x/2 - ν/2*log(2) - log(Γ(ν/2))
    const EPSILON: f64 = 1e-10;
    let observed_clamped = observed.max(EPSILON);
    let observed_val = builder.ins().f64const(observed_clamped);
    let log_observed = builder.ins().f64const(observed_clamped.ln());

    let half = builder.ins().f64const(0.5);
    let nu_over_2 = builder.ins().fmul(nu, half);
    let one = builder.ins().f64const(1.0);
    let nu_over_2_minus_1 = builder.ins().fsub(nu_over_2, one);
    let term1 = builder.ins().fmul(nu_over_2_minus_1, log_observed);

    let neg_half = builder.ins().f64const(-0.5);
    let term2 = builder.ins().fmul(neg_half, observed_val);

    let log_2 = builder.ins().f64const(std::f64::consts::LN_2);
    let neg_nu_over_2 = builder.ins().fneg(nu_over_2);
    let term3 = builder.ins().fmul(neg_nu_over_2, log_2);

    let log_gamma_nu_over_2 = emit_log_gamma_approx(builder, nu_over_2);
    let neg_log_gamma = builder.ins().fneg(log_gamma_nu_over_2);

    let log_prob = builder.ins().fadd(term1, term2);
    let log_prob = builder.ins().fadd(log_prob, term3);
    builder.ins().fadd(log_prob, neg_log_gamma)
}

pub fn emit_logistic_observation(
    builder: &mut FunctionBuilder,
    inputs: &[NodeId],
    input_values: &FxHashMap<NodeId, Value>,
    constrained_values: &FxHashMap<NodeId, Value>,
    param_info: &ParameterInfo,
    observed: f64,
) -> Value {
    let location = get_value_for_node(inputs[0], input_values, constrained_values, param_info);
    let scale = get_value_for_node(inputs[1], input_values, constrained_values, param_info);

    // Logistic log PDF: -(x-μ)/s - log(s) - 2*log(1 + exp(-(x-μ)/s))
    let observed_val = builder.ins().f64const(observed);
    let diff = builder.ins().fsub(observed_val, location);
    let normalized = builder.ins().fdiv(diff, scale);
    let neg_normalized = builder.ins().fneg(normalized);

    let log_scale = emit_log_approx(builder, scale);
    let neg_log_scale = builder.ins().fneg(log_scale);

    // exp(-(x-μ)/s)
    let exp_neg_normalized = emit_exp_approx(builder, neg_normalized);
    let one = builder.ins().f64const(1.0);
    let one_plus_exp = builder.ins().fadd(one, exp_neg_normalized);
    let log_one_plus_exp = emit_log_approx(builder, one_plus_exp);
    let two = builder.ins().f64const(2.0);
    let two_log_one_plus_exp = builder.ins().fmul(two, log_one_plus_exp);
    let neg_two_log = builder.ins().fneg(two_log_one_plus_exp);

    let log_prob = builder.ins().fadd(neg_normalized, neg_log_scale);
    builder.ins().fadd(log_prob, neg_two_log)
}

pub fn emit_weibull_observation(
    builder: &mut FunctionBuilder,
    inputs: &[NodeId],
    input_values: &FxHashMap<NodeId, Value>,
    constrained_values: &FxHashMap<NodeId, Value>,
    param_info: &ParameterInfo,
    observed: f64,
) -> Value {
    let shape = get_value_for_node(inputs[0], input_values, constrained_values, param_info);
    let scale = get_value_for_node(inputs[1], input_values, constrained_values, param_info);

    // Weibull log PDF: log(k/λ) + (k-1)*log(x/λ) - (x/λ)^k
    const EPSILON: f64 = 1e-10;
    let observed_clamped = observed.max(EPSILON);
    let observed_val = builder.ins().f64const(observed_clamped);

    let k_over_lambda = builder.ins().fdiv(shape, scale);
    let log_k_over_lambda = emit_log_approx(builder, k_over_lambda);

    let x_over_lambda = builder.ins().fdiv(observed_val, scale);
    let log_x_over_lambda = emit_log_approx(builder, x_over_lambda);
    let one = builder.ins().f64const(1.0);
    let k_minus_1 = builder.ins().fsub(shape, one);
    let term2 = builder.ins().fmul(k_minus_1, log_x_over_lambda);

    // (x/λ)^k using x^y = exp(y * log(x))
    let log_x_over_lambda = emit_log_approx(builder, x_over_lambda);
    let k_times_log = builder.ins().fmul(shape, log_x_over_lambda);
    let x_over_lambda_pow_k = emit_exp_approx(builder, k_times_log);
    let neg_term3 = builder.ins().fneg(x_over_lambda_pow_k);

    let log_prob = builder.ins().fadd(log_k_over_lambda, term2);
    builder.ins().fadd(log_prob, neg_term3)
}

pub fn emit_f_distribution_observation(
    builder: &mut FunctionBuilder,
    inputs: &[NodeId],
    input_values: &FxHashMap<NodeId, Value>,
    constrained_values: &FxHashMap<NodeId, Value>,
    param_info: &ParameterInfo,
    observed: f64,
) -> Value {
    let df1 = get_value_for_node(inputs[0], input_values, constrained_values, param_info);
    let df2 = get_value_for_node(inputs[1], input_values, constrained_values, param_info);

    // F distribution log PDF (simplified)
    const EPSILON: f64 = 1e-10;
    let observed_clamped = observed.max(EPSILON);
    let observed_val = builder.ins().f64const(observed_clamped);
    let log_observed = builder.ins().f64const(observed_clamped.ln());

    let half = builder.ins().f64const(0.5);
    let df1_over_2 = builder.ins().fmul(df1, half);
    let df2_over_2 = builder.ins().fmul(df2, half);

    // Simplified implementation - exact formula requires beta function
    let one = builder.ins().f64const(1.0);
    let df1_over_2_minus_1 = builder.ins().fsub(df1_over_2, one);
    let term1 = builder.ins().fmul(df1_over_2_minus_1, log_observed);

    // More terms would be needed for exact implementation
    term1
}
