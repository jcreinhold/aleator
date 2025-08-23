//! Gradient computation for continuous distribution sampling operations.
//!
//! This module implements gradient functions for all continuous distribution
//! sampling operations, computing the partial derivatives with respect to
//! the sampled value for reverse-mode automatic differentiation.
//!
//! Note: These gradients compute ∂/∂x of log(p(x|θ)) where x is the sampled value.

use cranelift::prelude::*;
use fxhash::FxHashMap;

use crate::jit::ir_compiler::reverse_mode::accumulate::{accumulate_gradient, emit_chain_rule_product};
use crate::infrastructure::ir::NodeId;
use crate::jit::ir_compiler::math::emit_log_approx;

/// Emit gradients for Normal distribution sampling.
///
/// Log PDF: -0.5*log(2π) - log(σ) - 0.5*((x-μ)/σ)²
/// Gradient: ∂/∂x = -(x-μ)/σ²
pub fn emit_normal_sample_grad(
    builder: &mut FunctionBuilder,
    param_value: Value,
    mean: Value,
    std: Value,
    grad: Value,
    inputs: &[NodeId],
    node_grads: &mut FxHashMap<NodeId, Value>,
) {
    // ∂/∂x = -(x-μ)/σ²
    let diff = builder.ins().fsub(param_value, mean);  // x - μ
    let std_sq = builder.ins().fmul(std, std);
    let grad_param = builder.ins().fdiv(diff, std_sq);
    let grad_param = builder.ins().fneg(grad_param);
    let grad_param = emit_chain_rule_product(builder, grad, grad_param);
    accumulate_gradient(node_grads, inputs[0], grad_param, builder);
    
    // No gradients for mean and std parameters as they are fixed for sampling
}

/// Emit gradients for Gamma distribution sampling.
///
/// Log PDF: (α-1)*log(x) - β*x - log(Γ(α)) - α*log(β)
/// Gradient: ∂/∂x = (α-1)/x - β
pub fn emit_gamma_sample_grad(
    builder: &mut FunctionBuilder,
    param_value: Value,
    shape: Value,
    rate: Value,
    grad: Value,
    inputs: &[NodeId],
    node_grads: &mut FxHashMap<NodeId, Value>,
) {
    let one = builder.ins().f64const(1.0);
    let shape_minus_1 = builder.ins().fsub(shape, one);
    
    // ∂/∂x = (α-1)/x - β
    let term1 = builder.ins().fdiv(shape_minus_1, param_value);
    let grad_param = builder.ins().fsub(term1, rate);
    let grad_param = emit_chain_rule_product(builder, grad, grad_param);
    accumulate_gradient(node_grads, inputs[0], grad_param, builder);
}

/// Emit gradients for Beta distribution sampling.
///
/// Log PDF: (α-1)*log(x) + (β-1)*log(1-x) - log(B(α,β))
/// Gradient: ∂/∂x = (α-1)/x - (β-1)/(1-x)
pub fn emit_beta_sample_grad(
    builder: &mut FunctionBuilder,
    param_value: Value,
    alpha: Value,
    beta: Value,
    grad: Value,
    inputs: &[NodeId],
    node_grads: &mut FxHashMap<NodeId, Value>,
) {
    let one = builder.ins().f64const(1.0);
    let alpha_minus_1 = builder.ins().fsub(alpha, one);
    let beta_minus_1 = builder.ins().fsub(beta, one);
    let one_minus_x = builder.ins().fsub(one, param_value);
    
    // ∂/∂x = (α-1)/x - (β-1)/(1-x)
    let term1 = builder.ins().fdiv(alpha_minus_1, param_value);
    let term2 = builder.ins().fdiv(beta_minus_1, one_minus_x);
    let grad_param = builder.ins().fsub(term1, term2);
    let grad_param = emit_chain_rule_product(builder, grad, grad_param);
    accumulate_gradient(node_grads, inputs[0], grad_param, builder);
}

/// Emit gradients for Uniform distribution sampling.
///
/// Log PDF: -log(high - low) (constant w.r.t. x)
/// Gradient: ∂/∂x = 0
pub fn emit_uniform_sample_grad(
    builder: &mut FunctionBuilder,
    grad: Value,
    inputs: &[NodeId],
    node_grads: &mut FxHashMap<NodeId, Value>,
) {
    // Uniform distribution has zero gradient w.r.t. the sampled value
    let zero = builder.ins().f64const(0.0);
    let grad_param = emit_chain_rule_product(builder, grad, zero);
    accumulate_gradient(node_grads, inputs[0], grad_param, builder);
}

/// Emit gradients for Exponential distribution sampling.
///
/// Log PDF: log(λ) - λ*x
/// Gradient: ∂/∂x = -λ
pub fn emit_exponential_sample_grad(
    builder: &mut FunctionBuilder,
    rate: Value,
    grad: Value,
    inputs: &[NodeId],
    node_grads: &mut FxHashMap<NodeId, Value>,
) {
    // ∂/∂x = -λ
    let grad_param = builder.ins().fneg(rate);
    let grad_param = emit_chain_rule_product(builder, grad, grad_param);
    accumulate_gradient(node_grads, inputs[0], grad_param, builder);
}

/// Emit gradients for Lognormal distribution sampling.
///
/// Log PDF: -log(x) - log(σ) - 0.5*log(2π) - 0.5*((log(x) - μ)/σ)²
/// Gradient: ∂/∂x = -1/x - (log(x) - μ)/(x*σ²)
pub fn emit_lognormal_sample_grad(
    builder: &mut FunctionBuilder,
    param_value: Value,
    mu: Value,
    sigma: Value,
    grad: Value,
    inputs: &[NodeId],
    node_grads: &mut FxHashMap<NodeId, Value>,
) {
    let log_x = emit_log_approx(builder, param_value);
    let diff = builder.ins().fsub(log_x, mu);  // log(x) - μ
    let sigma_sq = builder.ins().fmul(sigma, sigma);
    let one = builder.ins().f64const(1.0);
    
    // ∂/∂x = -1/x - (log(x) - μ)/(x*σ²)
    let one_over_x = builder.ins().fdiv(one, param_value);
    let term1 = builder.ins().fneg(one_over_x);
    let term2 = builder.ins().fmul(param_value, sigma_sq);
    let term2 = builder.ins().fdiv(diff, term2);
    
    let grad_param = builder.ins().fsub(term1, term2);
    let grad_param = emit_chain_rule_product(builder, grad, grad_param);
    accumulate_gradient(node_grads, inputs[0], grad_param, builder);
}

/// Emit gradients for Laplace distribution sampling.
///
/// Log PDF: -log(2b) - |x-μ|/b
/// Gradient: ∂/∂x = -sign(x-μ)/b
pub fn emit_laplace_sample_grad(
    builder: &mut FunctionBuilder,
    param_value: Value,
    location: Value,
    scale: Value,
    grad: Value,
    inputs: &[NodeId],
    node_grads: &mut FxHashMap<NodeId, Value>,
) {
    let diff = builder.ins().fsub(param_value, location);
    let one = builder.ins().f64const(1.0);
    
    // ∂/∂x = -sign(x-μ)/b
    let sign_diff = builder.ins().fcopysign(one, diff);
    let grad_param = builder.ins().fdiv(sign_diff, scale);
    let grad_param = builder.ins().fneg(grad_param);
    let grad_param = emit_chain_rule_product(builder, grad, grad_param);
    accumulate_gradient(node_grads, inputs[0], grad_param, builder);
}

/// Emit gradients for Cauchy distribution sampling.
///
/// Log PDF: -log(πb) - log(1 + ((x-μ)/b)²)
/// Gradient: ∂/∂x = -2(x-μ)/(b²+(x-μ)²)
pub fn emit_cauchy_sample_grad(
    builder: &mut FunctionBuilder,
    param_value: Value,
    location: Value,
    scale: Value,
    grad: Value,
    inputs: &[NodeId],
    node_grads: &mut FxHashMap<NodeId, Value>,
) {
    let diff = builder.ins().fsub(param_value, location);
    let diff_sq = builder.ins().fmul(diff, diff);
    let scale_sq = builder.ins().fmul(scale, scale);
    let denominator = builder.ins().fadd(scale_sq, diff_sq);  // b² + (x-μ)²
    
    // ∂/∂x = -2(x-μ)/(b²+(x-μ)²)
    let two = builder.ins().f64const(2.0);
    let two_diff = builder.ins().fmul(two, diff);
    let grad_param = builder.ins().fdiv(two_diff, denominator);
    let grad_param = builder.ins().fneg(grad_param);
    let grad_param = emit_chain_rule_product(builder, grad, grad_param);
    accumulate_gradient(node_grads, inputs[0], grad_param, builder);
}

/// Emit gradients for Student's T distribution sampling.
///
/// This is complex due to the gamma function derivatives.
/// For now, simplified implementation that focuses on location and scale derivatives.
pub fn emit_student_t_sample_grad(
    builder: &mut FunctionBuilder,
    param_value: Value,
    nu: Value,
    location: Value,
    scale: Value,
    grad: Value,
    inputs: &[NodeId],
    node_grads: &mut FxHashMap<NodeId, Value>,
) {
    let diff = builder.ins().fsub(param_value, location);
    let t = builder.ins().fdiv(diff, scale);
    let t_sq = builder.ins().fmul(t, t);
    let t_sq_over_nu = builder.ins().fdiv(t_sq, nu);
    let one = builder.ins().f64const(1.0);
    let one_plus_t_sq_over_nu = builder.ins().fadd(one, t_sq_over_nu);
    let nu_plus_1 = builder.ins().fadd(nu, one);
    
    // ∂/∂x = -(ν+1)*t/(σ*(ν+t²)) (simplified approximation)
    let nu_plus_t_sq = builder.ins().fmul(nu, one_plus_t_sq_over_nu);
    let grad_param = builder.ins().fmul(nu_plus_1, t);
    let scale_times_nu_plus_t_sq = builder.ins().fmul(scale, nu_plus_t_sq);
    let grad_param = builder.ins().fdiv(grad_param, scale_times_nu_plus_t_sq);
    let grad_param = builder.ins().fneg(grad_param);
    let grad_param = emit_chain_rule_product(builder, grad, grad_param);
    accumulate_gradient(node_grads, inputs[0], grad_param, builder);
}

/// Emit gradients for Inverse Gamma distribution sampling.
///
/// Log PDF: α*log(β) - log_gamma(α) - (α+1)*log(x) - β/x
/// Gradient: ∂/∂x = -(α+1)/x + β/x²
pub fn emit_inverse_gamma_sample_grad(
    builder: &mut FunctionBuilder,
    param_value: Value,
    shape: Value,
    scale: Value,
    grad: Value,
    inputs: &[NodeId],
    node_grads: &mut FxHashMap<NodeId, Value>,
) {
    let one = builder.ins().f64const(1.0);
    let shape_plus_1 = builder.ins().fadd(shape, one);
    let x_sq = builder.ins().fmul(param_value, param_value);
    
    // ∂/∂x = -(α+1)/x + β/x²
    let term1 = builder.ins().fdiv(shape_plus_1, param_value);
    let term1 = builder.ins().fneg(term1);
    let term2 = builder.ins().fdiv(scale, x_sq);
    
    let grad_param = builder.ins().fadd(term1, term2);
    let grad_param = emit_chain_rule_product(builder, grad, grad_param);
    accumulate_gradient(node_grads, inputs[0], grad_param, builder);
}

/// Emit gradients for Half Cauchy distribution sampling.
///
/// Log PDF: log(2) - log(πb) - log(1 + (x/b)²)  
/// Gradient: ∂/∂x = -2x/(b²+x²)
pub fn emit_half_cauchy_sample_grad(
    builder: &mut FunctionBuilder,
    param_value: Value,
    scale: Value,
    grad: Value,
    inputs: &[NodeId],
    node_grads: &mut FxHashMap<NodeId, Value>,
) {
    let x_sq = builder.ins().fmul(param_value, param_value);
    let scale_sq = builder.ins().fmul(scale, scale);
    let denominator = builder.ins().fadd(scale_sq, x_sq);
    
    // ∂/∂x = -2x/(b²+x²)
    let two = builder.ins().f64const(2.0);
    let two_x = builder.ins().fmul(two, param_value);
    let grad_param = builder.ins().fdiv(two_x, denominator);
    let grad_param = builder.ins().fneg(grad_param);
    let grad_param = emit_chain_rule_product(builder, grad, grad_param);
    accumulate_gradient(node_grads, inputs[0], grad_param, builder);
}

/// Emit gradients for Chi-Squared distribution sampling.
///
/// Log PDF: (ν/2 - 1)*log(x) - x/2 - ν/2*log(2) - log_gamma(ν/2)
/// Gradient: ∂/∂x = (ν/2 - 1)/x - 1/2
pub fn emit_chi_square_sample_grad(
    builder: &mut FunctionBuilder,
    param_value: Value,
    nu: Value,
    grad: Value,
    inputs: &[NodeId],
    node_grads: &mut FxHashMap<NodeId, Value>,
) {
    let half = builder.ins().f64const(0.5);
    let one = builder.ins().f64const(1.0);
    let nu_over_2 = builder.ins().fmul(nu, half);
    let nu_over_2_minus_1 = builder.ins().fsub(nu_over_2, one);
    
    // ∂/∂x = (ν/2 - 1)/x - 1/2
    let term1 = builder.ins().fdiv(nu_over_2_minus_1, param_value);
    let grad_param = builder.ins().fsub(term1, half);
    let grad_param = emit_chain_rule_product(builder, grad, grad_param);
    accumulate_gradient(node_grads, inputs[0], grad_param, builder);
}

// TODO: Add remaining complex distribution sample gradients:
// - emit_logistic_sample_grad
// - emit_weibull_sample_grad
// - emit_f_distribution_sample_grad
// These require more complex mathematical derivatives