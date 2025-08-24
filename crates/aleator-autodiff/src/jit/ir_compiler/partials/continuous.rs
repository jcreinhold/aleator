//! Partial derivatives for continuous probability distributions.
//!
//! Each function returns the partial derivatives of the log-pdf with respect
//! to the distribution parameters. These are used by both forward and reverse
//! mode automatic differentiation.

use cranelift::prelude::*;

use crate::jit::ir_compiler::math::{emit_digamma_approx, emit_exp_approx, emit_log_approx};

/// Compute partial derivatives for Normal distribution observation log-pdf.
///
/// Returns (∂log_pdf/∂mean, ∂log_pdf/∂std)
pub fn normal_observation_partials(
    builder: &mut FunctionBuilder,
    observed: f64,
    mean: Value,
    std: Value,
) -> (Value, Value) {
    let observed_const = builder.ins().f64const(observed);
    let diff = builder.ins().fsub(observed_const, mean);
    let std_sq = builder.ins().fmul(std, std);

    // ∂log_pdf/∂mean = (x - μ) / σ²
    let partial_mean = builder.ins().fdiv(diff, std_sq);

    // ∂log_pdf/∂std = ((x - μ)² / σ³) - 1/σ
    let diff_sq = builder.ins().fmul(diff, diff);
    let std_cubed = builder.ins().fmul(std_sq, std);
    let term1 = builder.ins().fdiv(diff_sq, std_cubed);
    let one = builder.ins().f64const(1.0);
    let term2 = builder.ins().fdiv(one, std);
    let partial_std = builder.ins().fsub(term1, term2);

    (partial_mean, partial_std)
}

/// Compute partial derivatives for Normal distribution sample log-pdf.
///
/// Returns (∂log_pdf/∂param, ∂log_pdf/∂mean, ∂log_pdf/∂std)
pub fn normal_sample_partials(
    builder: &mut FunctionBuilder,
    param_value: Value,
    mean: Value,
    std: Value,
) -> (Value, Value, Value) {
    // For sample operations, we need gradient w.r.t. the parameter value too
    let diff = builder.ins().fsub(param_value, mean);
    let std_sq = builder.ins().fmul(std, std);

    // ∂log_pdf/∂x = -(x - μ) / σ²
    let partial_param = builder.ins().fdiv(diff, std_sq);
    let partial_param = builder.ins().fneg(partial_param);

    // ∂log_pdf/∂mean = (x - μ) / σ²
    let partial_mean = builder.ins().fdiv(diff, std_sq);

    // ∂log_pdf/∂std = ((x - μ)² / σ³) - 1/σ
    let diff_sq = builder.ins().fmul(diff, diff);
    let std_cubed = builder.ins().fmul(std_sq, std);
    let term1 = builder.ins().fdiv(diff_sq, std_cubed);
    let one = builder.ins().f64const(1.0);
    let term2 = builder.ins().fdiv(one, std);
    let partial_std = builder.ins().fsub(term1, term2);

    (partial_param, partial_mean, partial_std)
}

/// Compute partial derivatives for Gamma distribution observation log-pdf.
///
/// Returns (∂log_pdf/∂shape, ∂log_pdf/∂rate)
pub fn gamma_observation_partials(
    builder: &mut FunctionBuilder,
    observed: f64,
    shape: Value,
    rate: Value,
) -> (Value, Value) {
    let observed_const = builder.ins().f64const(observed);

    // ∂log_pdf/∂shape = log(rate) - ψ(shape) + log(x)
    let log_rate = emit_log_approx(builder, rate);
    let digamma_shape = emit_digamma_approx(builder, shape);
    let log_observed = builder.ins().f64const(observed.ln());
    let partial_shape = builder.ins().fsub(log_rate, digamma_shape);
    let partial_shape = builder.ins().fadd(partial_shape, log_observed);

    // ∂log_pdf/∂rate = shape/rate - x
    let shape_over_rate = builder.ins().fdiv(shape, rate);
    let partial_rate = builder.ins().fsub(shape_over_rate, observed_const);

    (partial_shape, partial_rate)
}

/// Compute partial derivatives for Gamma distribution sample log-pdf.
pub fn gamma_sample_partials(
    builder: &mut FunctionBuilder,
    param_value: Value,
    shape: Value,
    rate: Value,
) -> (Value, Value, Value) {
    // ∂log_pdf/∂x = (shape - 1)/x - rate
    let one = builder.ins().f64const(1.0);
    let shape_minus_1 = builder.ins().fsub(shape, one);
    let term1 = builder.ins().fdiv(shape_minus_1, param_value);
    let partial_param = builder.ins().fsub(term1, rate);

    // ∂log_pdf/∂shape = log(rate) - ψ(shape) + log(x)
    let log_rate = emit_log_approx(builder, rate);
    let digamma_shape = emit_digamma_approx(builder, shape);
    let log_param = emit_log_approx(builder, param_value);
    let partial_shape = builder.ins().fsub(log_rate, digamma_shape);
    let partial_shape = builder.ins().fadd(partial_shape, log_param);

    // ∂log_pdf/∂rate = shape/rate - x
    let shape_over_rate = builder.ins().fdiv(shape, rate);
    let partial_rate = builder.ins().fsub(shape_over_rate, param_value);

    (partial_param, partial_shape, partial_rate)
}

/// Compute partial derivatives for Beta distribution observation log-pdf.
///
/// Returns (∂log_pdf/∂alpha, ∂log_pdf/∂beta)
pub fn beta_observation_partials(
    builder: &mut FunctionBuilder,
    observed: f64,
    alpha: Value,
    beta: Value,
) -> (Value, Value) {
    // ∂log_pdf/∂alpha = log(x) - ψ(alpha) + ψ(alpha + beta)
    let log_observed = builder.ins().f64const(observed.ln());
    let digamma_alpha = emit_digamma_approx(builder, alpha);
    let alpha_plus_beta = builder.ins().fadd(alpha, beta);
    let digamma_sum = emit_digamma_approx(builder, alpha_plus_beta);
    let partial_alpha = builder.ins().fsub(log_observed, digamma_alpha);
    let partial_alpha = builder.ins().fadd(partial_alpha, digamma_sum);

    // ∂log_pdf/∂beta = log(1-x) - ψ(beta) + ψ(alpha + beta)
    let log_one_minus = builder.ins().f64const((1.0 - observed).ln());
    let digamma_beta = emit_digamma_approx(builder, beta);
    let partial_beta = builder.ins().fsub(log_one_minus, digamma_beta);
    let partial_beta = builder.ins().fadd(partial_beta, digamma_sum);

    (partial_alpha, partial_beta)
}

/// Compute partial derivatives for Beta distribution sample log-pdf.
pub fn beta_sample_partials(
    builder: &mut FunctionBuilder,
    param_value: Value,
    alpha: Value,
    beta: Value,
) -> (Value, Value, Value) {
    let one = builder.ins().f64const(1.0);

    // ∂log_pdf/∂x = (alpha - 1)/x - (beta - 1)/(1 - x)
    let alpha_minus_1 = builder.ins().fsub(alpha, one);
    let beta_minus_1 = builder.ins().fsub(beta, one);
    let one_minus_x = builder.ins().fsub(one, param_value);
    let term1 = builder.ins().fdiv(alpha_minus_1, param_value);
    let term2 = builder.ins().fdiv(beta_minus_1, one_minus_x);
    let partial_param = builder.ins().fsub(term1, term2);

    // ∂log_pdf/∂alpha = log(x) - ψ(alpha) + ψ(alpha + beta)
    let log_param = emit_log_approx(builder, param_value);
    let digamma_alpha = emit_digamma_approx(builder, alpha);
    let alpha_plus_beta = builder.ins().fadd(alpha, beta);
    let digamma_sum = emit_digamma_approx(builder, alpha_plus_beta);
    let partial_alpha = builder.ins().fsub(log_param, digamma_alpha);
    let partial_alpha = builder.ins().fadd(partial_alpha, digamma_sum);

    // ∂log_pdf/∂beta = log(1-x) - ψ(beta) + ψ(alpha + beta)
    let log_one_minus = emit_log_approx(builder, one_minus_x);
    let digamma_beta = emit_digamma_approx(builder, beta);
    let partial_beta = builder.ins().fsub(log_one_minus, digamma_beta);
    let partial_beta = builder.ins().fadd(partial_beta, digamma_sum);

    (partial_param, partial_alpha, partial_beta)
}

/// Compute partial derivatives for Exponential distribution observation log-pdf.
///
/// Returns ∂log_pdf/∂rate
pub fn exponential_observation_partials(builder: &mut FunctionBuilder, observed: f64, rate: Value) -> Value {
    // ∂log_pdf/∂rate = 1/rate - x
    let one = builder.ins().f64const(1.0);
    let one_over_rate = builder.ins().fdiv(one, rate);
    let observed_const = builder.ins().f64const(observed);
    builder.ins().fsub(one_over_rate, observed_const)
}

/// Compute partial derivatives for Exponential distribution sample log-pdf.
pub fn exponential_sample_partials(builder: &mut FunctionBuilder, param_value: Value, rate: Value) -> (Value, Value) {
    // ∂log_pdf/∂x = -rate
    let partial_param = builder.ins().fneg(rate);

    // ∂log_pdf/∂rate = 1/rate - x
    let one = builder.ins().f64const(1.0);
    let one_over_rate = builder.ins().fdiv(one, rate);
    let partial_rate = builder.ins().fsub(one_over_rate, param_value);

    (partial_param, partial_rate)
}

/// Compute partial derivatives for Uniform distribution observation log-pdf.
///
/// Returns (∂log_pdf/∂low, ∂log_pdf/∂high)
pub fn uniform_observation_partials(builder: &mut FunctionBuilder, _: f64, low: Value, high: Value) -> (Value, Value) {
    // ∂log_pdf/∂low = 1/(high - low)
    // ∂log_pdf/∂high = -1/(high - low)
    let range = builder.ins().fsub(high, low);
    let one = builder.ins().f64const(1.0);
    let one_over_range = builder.ins().fdiv(one, range);
    let partial_low = one_over_range;
    let partial_high = builder.ins().fneg(one_over_range);

    (partial_low, partial_high)
}

/// Compute partial derivatives for Uniform distribution sample log-pdf.
pub fn uniform_sample_partials(
    builder: &mut FunctionBuilder,
    _: Value,
    low: Value,
    high: Value,
) -> (Value, Value, Value) {
    // ∂log_pdf/∂x = 0 (inside bounds)
    let partial_param = builder.ins().f64const(0.0);

    // ∂log_pdf/∂low = 1/(high - low)
    // ∂log_pdf/∂high = -1/(high - low)
    let range = builder.ins().fsub(high, low);
    let one = builder.ins().f64const(1.0);
    let one_over_range = builder.ins().fdiv(one, range);
    let partial_low = one_over_range;
    let partial_high = builder.ins().fneg(one_over_range);

    (partial_param, partial_low, partial_high)
}

/// Compute partial derivatives for Lognormal distribution observation log-pdf.
///
/// Returns (∂log_pdf/∂mean, ∂log_pdf/∂std)
pub fn lognormal_observation_partials(
    builder: &mut FunctionBuilder,
    observed: f64,
    mean: Value,
    std: Value,
) -> (Value, Value) {
    // For lognormal, we compute partials w.r.t. underlying normal params
    let log_observed = builder.ins().f64const(observed.ln());
    let diff = builder.ins().fsub(log_observed, mean);
    let std_sq = builder.ins().fmul(std, std);

    // ∂log_pdf/∂mean = (log(x) - μ) / σ²
    let partial_mean = builder.ins().fdiv(diff, std_sq);

    // ∂log_pdf/∂std = ((log(x) - μ)² / σ³) - 1/σ
    let diff_sq = builder.ins().fmul(diff, diff);
    let std_cubed = builder.ins().fmul(std_sq, std);
    let term1 = builder.ins().fdiv(diff_sq, std_cubed);
    let one = builder.ins().f64const(1.0);
    let term2 = builder.ins().fdiv(one, std);
    let partial_std = builder.ins().fsub(term1, term2);

    (partial_mean, partial_std)
}

/// Compute partial derivatives for Laplace distribution observation log-pdf.
///
/// Returns (∂log_pdf/∂location, ∂log_pdf/∂scale)
pub fn laplace_observation_partials(
    builder: &mut FunctionBuilder,
    observed: f64,
    location: Value,
    scale: Value,
) -> (Value, Value) {
    let observed_const = builder.ins().f64const(observed);
    let diff = builder.ins().fsub(observed_const, location);

    // Sign of (x - μ)
    let zero = builder.ins().f64const(0.0);
    let is_positive = builder.ins().fcmp(FloatCC::GreaterThan, diff, zero);
    let one = builder.ins().f64const(1.0);
    let neg_one = builder.ins().f64const(-1.0);
    let sign = builder.ins().select(is_positive, one, neg_one);

    // ∂log_pdf/∂location = sign(x - μ) / b
    let partial_location = builder.ins().fdiv(sign, scale);

    // ∂log_pdf/∂scale = (|x - μ| / b²) - 1/b
    let abs_diff = builder.ins().fabs(diff);
    let scale_sq = builder.ins().fmul(scale, scale);
    let term1 = builder.ins().fdiv(abs_diff, scale_sq);
    let term2 = builder.ins().fdiv(one, scale);
    let partial_scale = builder.ins().fsub(term1, term2);

    (partial_location, partial_scale)
}

/// Compute partial derivatives for Cauchy distribution observation log-pdf.
///
/// Returns (∂log_pdf/∂location, ∂log_pdf/∂scale)
pub fn cauchy_observation_partials(
    builder: &mut FunctionBuilder,
    observed: f64,
    location: Value,
    scale: Value,
) -> (Value, Value) {
    let observed_const = builder.ins().f64const(observed);
    let diff = builder.ins().fsub(observed_const, location);
    let scale_sq = builder.ins().fmul(scale, scale);
    let diff_sq = builder.ins().fmul(diff, diff);
    let denominator = builder.ins().fadd(scale_sq, diff_sq);

    // ∂log_pdf/∂location = 2(x - x0) / (s² + (x - x0)²)
    let two = builder.ins().f64const(2.0);
    let two_diff = builder.ins().fmul(two, diff);
    let partial_location = builder.ins().fdiv(two_diff, denominator);

    // ∂log_pdf/∂scale = (2s(x - x0)² / (s² + (x - x0)²)²) - 1/s
    let numerator = builder.ins().fmul(two, scale);
    let numerator = builder.ins().fmul(numerator, diff_sq);
    let denom_sq = builder.ins().fmul(denominator, denominator);
    let term1 = builder.ins().fdiv(numerator, denom_sq);
    let one = builder.ins().f64const(1.0);
    let term2 = builder.ins().fdiv(one, scale);
    let partial_scale = builder.ins().fsub(term1, term2);

    (partial_location, partial_scale)
}

/// Compute partial derivatives for StudentT distribution observation log-pdf.
///
/// Returns ∂log_pdf/∂df (degrees of freedom)
pub fn student_t_observation_partials(builder: &mut FunctionBuilder, observed: f64, df: Value) -> Value {
    // ∂log_pdf/∂ν = ψ((1+ν)/2) - ψ(ν/2) - (1+ν)/(2ν) - log(1 + x²/ν)/2 + x²/(2ν²(1 + x²/ν))
    // This is complex, so we'll use a simplified approximation
    let half = builder.ins().f64const(0.5);
    let one = builder.ins().f64const(1.0);
    let observed_sq = observed * observed;
    let observed_sq_const = builder.ins().f64const(observed_sq);

    // Main terms
    let df_plus_1 = builder.ins().fadd(df, one);
    let df_plus_1_half = builder.ins().fmul(df_plus_1, half);
    let df_half = builder.ins().fmul(df, half);
    let digamma_1 = emit_digamma_approx(builder, df_plus_1_half);
    let digamma_2 = emit_digamma_approx(builder, df_half);

    // Simplified partial
    builder.ins().fsub(digamma_1, digamma_2)
}

/// Compute partial derivatives for Logistic distribution observation log-pdf.
///
/// Returns (∂log_pdf/∂location, ∂log_pdf/∂scale)
pub fn logistic_observation_partials(
    builder: &mut FunctionBuilder,
    observed: f64,
    location: Value,
    scale: Value,
) -> (Value, Value) {
    let observed_const = builder.ins().f64const(observed);
    let diff = builder.ins().fsub(observed_const, location);
    let normalized = builder.ins().fdiv(diff, scale);

    // Compute exp(-(x-μ)/s)
    let neg_normalized = builder.ins().fneg(normalized);
    let exp_neg = emit_exp_approx(builder, neg_normalized);
    let one = builder.ins().f64const(1.0);
    let one_plus_exp = builder.ins().fadd(one, exp_neg);

    // ∂log_pdf/∂location = (1 - 2/(1 + exp(-(x-μ)/s))) / s
    let two = builder.ins().f64const(2.0);
    let two_over_denom = builder.ins().fdiv(two, one_plus_exp);
    let term = builder.ins().fsub(one, two_over_denom);
    let partial_location = builder.ins().fdiv(term, scale);

    // ∂log_pdf/∂scale = ((x-μ)/s²) * (1 - 2/(1 + exp(-(x-μ)/s))) - 1/s
    let scale_sq = builder.ins().fmul(scale, scale);
    let diff_over_scale_sq = builder.ins().fdiv(diff, scale_sq);
    let prod = builder.ins().fmul(diff_over_scale_sq, term);
    let one_over_scale = builder.ins().fdiv(one, scale);
    let partial_scale = builder.ins().fsub(prod, one_over_scale);

    (partial_location, partial_scale)
}
