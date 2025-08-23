//! Gradient computation for continuous probability distributions.
//!
//! This module implements gradient functions for all continuous distributions,
//! computing the partial derivatives needed for reverse-mode automatic differentiation.

use cranelift::prelude::*;
use fxhash::FxHashMap;

use crate::infrastructure::ir::NodeId;
use crate::jit::ir_compiler::math::{emit_digamma_approx, emit_log_approx};
use crate::jit::ir_compiler::partials::continuous as partials;
use crate::jit::ir_compiler::reverse_mode::accumulate::{accumulate_gradient, emit_chain_rule_product};

/// Emit gradients for Exponential distribution log PDF.
///
/// Log PDF: log(λ) - λx
/// Gradients: ∂/∂x = -λ, ∂/∂λ = 1/λ - x
pub fn emit_exponential_observation_grad(
    builder: &mut FunctionBuilder,
    rate: Value,
    observed_val: Value,
    grad: Value,
    inputs: &[NodeId],
    node_grads: &mut FxHashMap<NodeId, Value>,
) {
    // Use shared partial derivative computation
    let Value::Float(observed_val) = observed_val else {
        panic!("Expected float value for observed_val");
    };
    let partial_rate = partials::exponential_observation_partials(builder, observed_val, rate);

    // Apply chain rule and accumulate gradient
    let grad_rate = emit_chain_rule_product(builder, grad, partial_rate);
    accumulate_gradient(node_grads, inputs[0], grad_rate, builder);
}

/// Emit gradients for Lognormal distribution log PDF.
///
/// Log PDF: -log(x) - log(σ) - 0.5*log(2π) - 0.5*((log(x) - μ)/σ)²
/// Gradients:
/// ∂/∂μ = (log(x) - μ)/σ²
/// ∂/∂σ = -1/σ + (log(x) - μ)²/σ³
pub fn emit_lognormal_observation_grad(
    builder: &mut FunctionBuilder,
    mu: Value,
    sigma: Value,
    observed_val: Value,
    grad: Value,
    inputs: &[NodeId],
    node_grads: &mut FxHashMap<NodeId, Value>,
) {
    let log_x = emit_log_approx(builder, observed_val);
    let diff = builder.ins().fsub(log_x, mu); // log(x) - μ
    let sigma_sq = builder.ins().fmul(sigma, sigma);

    // ∂/∂μ = (log(x) - μ)/σ²
    let grad_mu = builder.ins().fdiv(diff, sigma_sq);
    let grad_mu = emit_chain_rule_product(builder, grad, grad_mu);
    accumulate_gradient(node_grads, inputs[0], grad_mu, builder);

    // ∂/∂σ = -1/σ + (log(x) - μ)²/σ³
    let one = builder.ins().f64const(1.0);
    let neg_one_over_sigma = builder.ins().fdiv(one, sigma);
    let neg_one_over_sigma = builder.ins().fneg(neg_one_over_sigma);

    let diff_sq = builder.ins().fmul(diff, diff);
    let sigma_cubed = builder.ins().fmul(sigma_sq, sigma);
    let term2 = builder.ins().fdiv(diff_sq, sigma_cubed);

    let grad_sigma = builder.ins().fadd(neg_one_over_sigma, term2);
    let grad_sigma = emit_chain_rule_product(builder, grad, grad_sigma);
    accumulate_gradient(node_grads, inputs[1], grad_sigma, builder);
}

/// Emit gradients for Laplace distribution log PDF.
///
/// Log PDF: -log(2b) - |x-μ|/b
/// Gradients: ∂/∂μ = sign(x-μ)/b, ∂/∂b = -1/b + |x-μ|/b²
pub fn emit_laplace_observation_grad(
    builder: &mut FunctionBuilder,
    location: Value,
    scale: Value,
    observed_val: Value,
    grad: Value,
    inputs: &[NodeId],
    node_grads: &mut FxHashMap<NodeId, Value>,
) {
    let diff = builder.ins().fsub(observed_val, location);
    let abs_diff = builder.ins().fabs(diff);

    // ∂/∂μ = sign(x-μ)/b
    let one = builder.ins().f64const(1.0);
    let sign_diff = builder.ins().fcopysign(one, diff);
    let grad_location = builder.ins().fdiv(sign_diff, scale);
    let grad_location = emit_chain_rule_product(builder, grad, grad_location);
    accumulate_gradient(node_grads, inputs[0], grad_location, builder);

    // ∂/∂b = -1/b + |x-μ|/b²
    let one = builder.ins().f64const(1.0);
    let neg_one_over_scale = builder.ins().fdiv(one, scale);
    let neg_one_over_scale = builder.ins().fneg(neg_one_over_scale);

    let scale_sq = builder.ins().fmul(scale, scale);
    let term2 = builder.ins().fdiv(abs_diff, scale_sq);

    let grad_scale = builder.ins().fadd(neg_one_over_scale, term2);
    let grad_scale = emit_chain_rule_product(builder, grad, grad_scale);
    accumulate_gradient(node_grads, inputs[1], grad_scale, builder);
}

/// Emit gradients for Cauchy distribution log PDF.
///
/// Log PDF: -log(πb) - log(1 + ((x-μ)/b)²)
/// Gradients: ∂/∂μ = 2(x-μ)/(b²+(x-μ)²), ∂/∂b = -1/b + 2(x-μ)²/(b³+(x-μ)²b)
pub fn emit_cauchy_observation_grad(
    builder: &mut FunctionBuilder,
    location: Value,
    scale: Value,
    observed_val: Value,
    grad: Value,
    inputs: &[NodeId],
    node_grads: &mut FxHashMap<NodeId, Value>,
) {
    let diff = builder.ins().fsub(observed_val, location);
    let diff_sq = builder.ins().fmul(diff, diff);
    let scale_sq = builder.ins().fmul(scale, scale);
    let denominator = builder.ins().fadd(scale_sq, diff_sq); // b² + (x-μ)²

    // ∂/∂μ = 2(x-μ)/(b²+(x-μ)²)
    let two = builder.ins().f64const(2.0);
    let two_diff = builder.ins().fmul(two, diff);
    let grad_location = builder.ins().fdiv(two_diff, denominator);
    let grad_location = emit_chain_rule_product(builder, grad, grad_location);
    accumulate_gradient(node_grads, inputs[0], grad_location, builder);

    // ∂/∂b = -1/b + 2(x-μ)²/(b³+(x-μ)²b) = -1/b + 2(x-μ)²/(b(b²+(x-μ)²))
    let one = builder.ins().f64const(1.0);
    let neg_one_over_scale = builder.ins().fdiv(one, scale);
    let neg_one_over_scale = builder.ins().fneg(neg_one_over_scale);

    let two_diff_sq = builder.ins().fmul(two, diff_sq);
    let scale_times_denom = builder.ins().fmul(scale, denominator);
    let term2 = builder.ins().fdiv(two_diff_sq, scale_times_denom);

    let grad_scale = builder.ins().fadd(neg_one_over_scale, term2);
    let grad_scale = emit_chain_rule_product(builder, grad, grad_scale);
    accumulate_gradient(node_grads, inputs[1], grad_scale, builder);
}

/// Emit gradients for Student's T distribution log PDF.
///
/// This is complex due to the gamma function derivatives requiring digamma functions.
/// Log PDF: log_gamma((ν+1)/2) - log_gamma(ν/2) - 0.5*log(νπ) - log(σ) - 0.5*(ν+1)*log(1 + t²/ν)
/// where t = (x-μ)/σ
pub fn emit_student_t_observation_grad(
    builder: &mut FunctionBuilder,
    nu: Value,
    location: Value,
    scale: Value,
    observed_val: Value,
    grad: Value,
    inputs: &[NodeId],
    node_grads: &mut FxHashMap<NodeId, Value>,
) {
    let diff = builder.ins().fsub(observed_val, location);
    let t = builder.ins().fdiv(diff, scale);
    let t_sq = builder.ins().fmul(t, t);
    let t_sq_over_nu = builder.ins().fdiv(t_sq, nu);
    let one = builder.ins().f64const(1.0);
    let one_plus_t_sq_over_nu = builder.ins().fadd(one, t_sq_over_nu);
    let nu_plus_1 = builder.ins().fadd(nu, one);

    // ∂/∂μ = (ν+1)*t/(σ*(ν+t²))
    let nu_plus_t_sq = builder.ins().fmul(nu, one_plus_t_sq_over_nu);
    let grad_location = builder.ins().fmul(nu_plus_1, t);
    let scale_times_nu_plus_t_sq = builder.ins().fmul(scale, nu_plus_t_sq);
    let grad_location = builder.ins().fdiv(grad_location, scale_times_nu_plus_t_sq);
    let grad_location = emit_chain_rule_product(builder, grad, grad_location);
    accumulate_gradient(node_grads, inputs[1], grad_location, builder);

    // ∂/∂σ = -1/σ + (ν+1)*t²/(σ*(ν+t²))
    let neg_one_over_scale = builder.ins().fdiv(one, scale);
    let neg_one_over_scale = builder.ins().fneg(neg_one_over_scale);

    let nu_plus_1_t_sq = builder.ins().fmul(nu_plus_1, t_sq);
    let scale_times_nu_plus_t_sq_2 = builder.ins().fmul(scale, nu_plus_t_sq);
    let term2 = builder.ins().fdiv(nu_plus_1_t_sq, scale_times_nu_plus_t_sq_2);

    let grad_scale = builder.ins().fadd(neg_one_over_scale, term2);
    let grad_scale = emit_chain_rule_product(builder, grad, grad_scale);
    accumulate_gradient(node_grads, inputs[2], grad_scale, builder);

    // ∂/∂ν is complex and involves digamma functions - simplified approximation for now
    // TODO: Implement full digamma-based derivative
    let zero = builder.ins().f64const(0.0);
    let grad_nu = emit_chain_rule_product(builder, grad, zero);
    accumulate_gradient(node_grads, inputs[0], grad_nu, builder);
}

/// Emit gradients for Inverse Gamma distribution log PDF.
///
/// Log PDF: α*log(β) - log_gamma(α) - (α+1)*log(x) - β/x
/// Gradients: ∂/∂α = log(β) - ψ(α) - log(x), ∂/∂β = α/β - 1/x
pub fn emit_inverse_gamma_observation_grad(
    builder: &mut FunctionBuilder,
    shape: Value,
    scale: Value,
    observed_val: Value,
    grad: Value,
    inputs: &[NodeId],
    node_grads: &mut FxHashMap<NodeId, Value>,
) {
    let log_scale = emit_log_approx(builder, scale);
    let log_x = emit_log_approx(builder, observed_val);

    // ∂/∂α = log(β) - ψ(α) - log(x)
    let digamma_shape = emit_digamma_approx(builder, shape);
    let grad_shape = builder.ins().fsub(log_scale, digamma_shape);
    let grad_shape = builder.ins().fsub(grad_shape, log_x);
    let grad_shape = emit_chain_rule_product(builder, grad, grad_shape);
    accumulate_gradient(node_grads, inputs[0], grad_shape, builder);

    // ∂/∂β = α/β - 1/x
    let shape_over_scale = builder.ins().fdiv(shape, scale);
    let one = builder.ins().f64const(1.0);
    let one_over_x = builder.ins().fdiv(one, observed_val);
    let grad_scale = builder.ins().fsub(shape_over_scale, one_over_x);
    let grad_scale = emit_chain_rule_product(builder, grad, grad_scale);
    accumulate_gradient(node_grads, inputs[1], grad_scale, builder);
}

/// Emit gradients for Half Cauchy distribution log PDF.
///
/// Log PDF: log(2) - log(πb) - log(1 + (x/b)²)
/// Gradient: ∂/∂b = -1/b + 2x²/(b³+(x²b))
pub fn emit_half_cauchy_observation_grad(
    builder: &mut FunctionBuilder,
    scale: Value,
    observed_val: Value,
    grad: Value,
    inputs: &[NodeId],
    node_grads: &mut FxHashMap<NodeId, Value>,
) {
    let x_sq = builder.ins().fmul(observed_val, observed_val);
    let scale_sq = builder.ins().fmul(scale, scale);
    let denominator = builder.ins().fadd(scale_sq, x_sq);

    // ∂/∂b = -1/b + 2x²/(b³+x²b) = -1/b + 2x²/(b(b²+x²))
    let one = builder.ins().f64const(1.0);
    let two = builder.ins().f64const(2.0);
    let neg_one_over_scale = builder.ins().fdiv(one, scale);
    let neg_one_over_scale = builder.ins().fneg(neg_one_over_scale);

    let two_x_sq = builder.ins().fmul(two, x_sq);
    let scale_times_denom = builder.ins().fmul(scale, denominator);
    let term2 = builder.ins().fdiv(two_x_sq, scale_times_denom);

    let grad_scale = builder.ins().fadd(neg_one_over_scale, term2);
    let grad_scale = emit_chain_rule_product(builder, grad, grad_scale);
    accumulate_gradient(node_grads, inputs[0], grad_scale, builder);
}

/// Emit gradients for Chi-Squared distribution log PDF.
///
/// Log PDF: (ν/2 - 1)*log(x) - x/2 - ν/2*log(2) - log_gamma(ν/2)
/// Gradient: ∂/∂ν = 0.5*log(x) - 0.5*log(2) - 0.5*ψ(ν/2)
pub fn emit_chi_square_observation_grad(
    builder: &mut FunctionBuilder,
    nu: Value,
    observed_val: Value,
    grad: Value,
    inputs: &[NodeId],
    node_grads: &mut FxHashMap<NodeId, Value>,
) {
    let half = builder.ins().f64const(0.5);
    let log_x = emit_log_approx(builder, observed_val);
    let log_2 = builder.ins().f64const(std::f64::consts::LN_2);

    let nu_over_2 = builder.ins().fmul(nu, half);
    let digamma_nu_over_2 = emit_digamma_approx(builder, nu_over_2);

    // ∂/∂ν = 0.5*log(x) - 0.5*log(2) - 0.5*ψ(ν/2)
    let half_log_x = builder.ins().fmul(half, log_x);
    let half_log_2 = builder.ins().fmul(half, log_2);
    let half_digamma = builder.ins().fmul(half, digamma_nu_over_2);

    let grad_nu = builder.ins().fsub(half_log_x, half_log_2);
    let grad_nu = builder.ins().fsub(grad_nu, half_digamma);
    let grad_nu = emit_chain_rule_product(builder, grad, grad_nu);
    accumulate_gradient(node_grads, inputs[0], grad_nu, builder);
}

// TODO: Add remaining continuous distribution gradients:
// - emit_logistic_observation_grad
// - emit_weibull_observation_grad
// - emit_f_distribution_observation_grad
// These will follow similar patterns but with more complex mathematical derivatives
