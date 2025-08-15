//! Distribution-specific log PDF and gradient computations.
//!
//! This module contains functions that emit Cranelift IR for computing
//! log probabilities and gradients for each distribution type.

#![allow(clippy::indexing_slicing)] // All array accesses are bounds-checked by trace construction
#![allow(clippy::arithmetic_side_effects)] // Mathematical operations are bounded by problem domain

use cranelift::prelude::*;
use cranelift_frontend::FunctionBuilder;

use super::math::{emit_exp_approx, emit_log_approx, emit_log_gamma_approx};

/// Emit Normal distribution log PDF and gradient computation.
pub fn emit_normal_log_pdf_and_gradient(
    builder: &mut FunctionBuilder,
    grads_ptr: Value,
    param_indices: &[usize],
    observed: f64,
    trace_values: &[Value],
    trace_transforms: &[Option<String>],
) -> Value {
    // Normal(mu, sigma) log pdf and gradients
    #[allow(clippy::indexing_slicing)] // param_indices guaranteed non-empty by caller
    let mu = trace_values[param_indices[0]];
    let sigma = if param_indices.len() > 1 {
        #[allow(clippy::indexing_slicing)] // Length checked above
        trace_values[param_indices[1]]
    } else {
        builder.ins().f64const(1.0) // Default sigma = 1
    };

    let observed_val = builder.ins().f64const(observed);

    // Compute log pdf: -0.5 * log(2*pi) - log(sigma) - 0.5 * ((x - mu) / sigma)^2
    #[allow(clippy::unreadable_literal)] // Mathematical constant log(2*pi) precision needed
    let log_2pi = builder.ins().f64const(1.8378770664093453); // log(2*pi)
    let neg_half = builder.ins().f64const(-0.5);
    let neg_half_log_2pi = builder.ins().fmul(neg_half, log_2pi);

    // log(sigma) using high-accuracy approximation
    let log_sigma = emit_log_approx(builder, sigma);
    let neg_log_sigma = builder.ins().fneg(log_sigma);

    let diff = builder.ins().fsub(observed_val, mu);
    let normalized = builder.ins().fdiv(diff, sigma);
    let normalized_sq = builder.ins().fmul(normalized, normalized);
    let neg_half2 = builder.ins().f64const(-0.5);
    let neg_half_normalized_sq = builder.ins().fmul(neg_half2, normalized_sq);

    let log_pdf = builder.ins().fadd(neg_half_log_2pi, neg_log_sigma);
    let log_pdf = builder.ins().fadd(log_pdf, neg_half_normalized_sq);

    // Emit gradient computation inline
    // d/dmu log p = (x - mu) / sigma^2
    let sigma_sq = builder.ins().fmul(sigma, sigma);
    let mu_grad = builder.ins().fdiv(diff, sigma_sq);

    // Use the likelihood gradient directly (no forced prior)
    let total_mu_grad = mu_grad;

    // Apply transform chain rule if needed
    let final_grad = if param_indices[0] < trace_transforms.len() {
        if let Some(ref transform) = trace_transforms[param_indices[0]] {
            match transform.as_str() {
                "exp" => {
                    // For exp transform: d/dx[exp(x)] = exp(x)
                    // mu is already the transformed value
                    builder.ins().fmul(total_mu_grad, mu)
                }
                "sigmoid" => {
                    // For sigmoid: d/dx[sigmoid(x)] = sigmoid(x) * (1 - sigmoid(x))
                    let one = builder.ins().f64const(1.0);
                    let one_minus_mu = builder.ins().fsub(one, mu);
                    let sigmoid_grad = builder.ins().fmul(mu, one_minus_mu);
                    builder.ins().fmul(total_mu_grad, sigmoid_grad)
                }
                _ => total_mu_grad,
            }
        } else {
            total_mu_grad
        }
    } else {
        total_mu_grad
    };

    // Accumulate mu gradient (load existing, add, store back)
    let mu_grad_offset = builder.ins().iconst(types::I64, (param_indices[0] as i64) * 8);
    let mu_grad_addr = builder.ins().iadd(grads_ptr, mu_grad_offset);
    let existing_grad = builder.ins().load(types::F64, MemFlags::new(), mu_grad_addr, 0);
    let accumulated_grad = builder.ins().fadd(existing_grad, final_grad);
    builder.ins().store(MemFlags::new(), accumulated_grad, mu_grad_addr, 0);

    // Compute and accumulate sigma gradient if sigma is a parameter
    if param_indices.len() > 1 {
        // d/dsigma log p = -1/sigma + (x - mu)^2 / sigma^3
        let one = builder.ins().f64const(1.0);
        let inv_sigma = builder.ins().fdiv(one, sigma);
        let neg_inv_sigma = builder.ins().fneg(inv_sigma);

        let diff_sq = builder.ins().fmul(diff, diff);
        let sigma_cubed = builder.ins().fmul(sigma_sq, sigma);
        let term2 = builder.ins().fdiv(diff_sq, sigma_cubed);

        let sigma_grad = builder.ins().fadd(neg_inv_sigma, term2);

        // Apply transform chain rule for positive sigma parameter
        let final_sigma_grad = if param_indices[1] < trace_transforms.len() {
            if let Some(ref transform) = trace_transforms[param_indices[1]] {
                match transform.as_str() {
                    "log" | "exp" => {
                        // For log transform: σ = exp(log_σ), so dσ/d(log_σ) = σ
                        builder.ins().fmul(sigma_grad, sigma)
                    }
                    _ => sigma_grad,
                }
            } else {
                sigma_grad
            }
        } else {
            sigma_grad
        };

        // Accumulate sigma gradient
        let sigma_grad_offset = builder.ins().iconst(types::I64, (param_indices[1] as i64) * 8);
        let sigma_grad_addr = builder.ins().iadd(grads_ptr, sigma_grad_offset);
        let existing_sigma_grad = builder.ins().load(types::F64, MemFlags::new(), sigma_grad_addr, 0);
        let accumulated_sigma_grad = builder.ins().fadd(existing_sigma_grad, final_sigma_grad);
        builder
            .ins()
            .store(MemFlags::new(), accumulated_sigma_grad, sigma_grad_addr, 0);
    }

    // Return only the distribution log probability (no forced prior)
    log_pdf
}

/// Emit Categorical distribution log probability and gradient computation.
///
/// The Categorical distribution over k categories with probabilities p = [p₁, p₂, ..., pₖ]
/// where Σpᵢ = 1. For observed category i, log p(x=i) = log(pᵢ).
///
/// Gradients: ∂/∂pᵢ log p(x=j) = δᵢⱼ/pᵢ where δᵢⱼ is Kronecker delta.
/// But since probabilities are constrained to sum to 1, we typically work with
/// unconstrained logits and apply softmax transformation.
pub fn emit_categorical_log_prob_and_gradient(
    builder: &mut FunctionBuilder,
    grads_ptr: Value,
    param_indices: &[usize],
    observed_category: usize,
    trace_values: &[Value],
    trace_transforms: &[Option<String>],
) -> Value {
    // Categorical distribution expects logits as parameters
    // We'll compute log probabilities using log-softmax for numerical stability

    if param_indices.is_empty() {
        // Degenerate case: single category
        return builder.ins().f64const(0.0);
    }

    // Load all logit parameters
    let mut logits = Vec::new();
    for &param_idx in param_indices {
        logits.push(trace_values[param_idx]);
    }

    // Find maximum logit for numerical stability (log-sum-exp trick)
    let mut max_logit = logits[0];
    for &logit in &logits[1..] {
        max_logit = builder.ins().fmax(max_logit, logit);
    }

    // Compute exp(logit_i - max_logit) for all categories
    let mut exp_shifted_logits = Vec::new();
    for &logit in &logits {
        let shifted = builder.ins().fsub(logit, max_logit);
        let exp_shifted = emit_exp_approx(builder, shifted);
        exp_shifted_logits.push(exp_shifted);
    }

    // Compute sum of exp(logit_i - max_logit)
    let mut sum_exp = exp_shifted_logits[0];
    for &exp_logit in &exp_shifted_logits[1..] {
        sum_exp = builder.ins().fadd(sum_exp, exp_logit);
    }

    // Log probability for observed category: logit_j - max_logit - log(sum_exp)
    // This equals log(p_j) where p_j = exp(logit_j) / Σexp(logit_i)
    let log_sum_exp = emit_log_approx(builder, sum_exp);
    let observed_logit = logits[observed_category.min(logits.len() - 1)]; // Bounds check
    let shifted_observed = builder.ins().fsub(observed_logit, max_logit);
    let log_prob = builder.ins().fsub(shifted_observed, log_sum_exp);

    // Compute gradients: ∂log p(x=j)/∂logit_i = δᵢⱼ - p_i
    // where p_i = exp(logit_i) / Σexp(logit_k) is the softmax probability
    for (i, &param_idx) in param_indices.iter().enumerate() {
        let is_observed_category = i == observed_category;

        // Compute softmax probability p_i = exp(logit_i - max) / sum_exp
        let p_i = builder.ins().fdiv(exp_shifted_logits[i], sum_exp);

        // Gradient: δᵢⱼ - p_i (where j is observed category)
        let gradient = if is_observed_category {
            let one = builder.ins().f64const(1.0);
            builder.ins().fsub(one, p_i) // 1 - p_i
        } else {
            builder.ins().fneg(p_i) // -p_i
        };

        // Apply transform chain rule if needed
        let final_gradient = if param_idx < trace_transforms.len() {
            if let Some(ref transform) = trace_transforms[param_idx] {
                match transform.as_str() {
                    "exp" => {
                        // If logits were exp-transformed: multiply by exp(raw) = logit
                        let logit = trace_values[param_idx];
                        builder.ins().fmul(gradient, logit)
                    }
                    _ => gradient,
                }
            } else {
                gradient
            }
        } else {
            gradient
        };

        // Accumulate gradient
        let grad_offset = builder.ins().iconst(types::I64, (param_idx as i64) * 8);
        let grad_addr = builder.ins().iadd(grads_ptr, grad_offset);
        let existing_grad = builder.ins().load(types::F64, MemFlags::new(), grad_addr, 0);
        let accumulated_grad = builder.ins().fadd(existing_grad, final_gradient);
        builder.ins().store(MemFlags::new(), accumulated_grad, grad_addr, 0);
    }

    log_prob
}

/// Emit Gamma distribution log PDF and gradient computation.
pub fn emit_gamma_log_pdf_and_gradient(
    builder: &mut FunctionBuilder,
    grads_ptr: Value,
    param_indices: &[usize],
    observed: f64,
    trace_values: &[Value],
    trace_transforms: &[Option<String>],
) -> Value {
    // Gamma(alpha, beta) log pdf
    let alpha = trace_values[param_indices[0]];
    let beta = if param_indices.len() > 1 {
        trace_values[param_indices[1]]
    } else {
        builder.ins().f64const(1.0) // Default beta = 1
    };
    let observed_val = builder.ins().f64const(observed);

    // Log pdf: (alpha - 1) * log(x) - beta * x + alpha * log(beta) - log_gamma(alpha)
    let one = builder.ins().f64const(1.0);
    let alpha_minus_1 = builder.ins().fsub(alpha, one);
    let log_x = emit_log_approx(builder, observed_val);
    let term1 = builder.ins().fmul(alpha_minus_1, log_x);

    let beta_x = builder.ins().fmul(beta, observed_val);
    let neg_beta_x = builder.ins().fneg(beta_x);

    let log_beta = emit_log_approx(builder, beta);
    let alpha_log_beta = builder.ins().fmul(alpha, log_beta);

    // Simplified: ignore log_gamma for now (would need special function)
    let log_pdf = builder.ins().fadd(term1, neg_beta_x);
    let log_pdf = builder.ins().fadd(log_pdf, alpha_log_beta);

    // Emit gradient computation inline for Gamma
    // d/dalpha log p ≈ log(x) + log(beta)
    let alpha_grad = builder.ins().fadd(log_x, log_beta);

    // Apply transform chain rule for positive parameters
    let final_alpha_grad = if param_indices[0] < trace_transforms.len() {
        if let Some(ref transform) = trace_transforms[param_indices[0]] {
            match transform.as_str() {
                "log" | "exp" => {
                    // For log transform: α = exp(log_α), so dα/d(log_α) = α
                    // Both "log" and "exp" refer to the same transform (legacy naming)
                    builder.ins().fmul(alpha_grad, alpha)
                }
                _ => alpha_grad,
            }
        } else {
            alpha_grad
        }
    } else {
        alpha_grad
    };

    // Accumulate gradient
    let alpha_grad_offset = builder.ins().iconst(types::I64, (param_indices[0] as i64) * 8);
    let alpha_grad_addr = builder.ins().iadd(grads_ptr, alpha_grad_offset);
    let existing_alpha_grad = builder.ins().load(types::F64, MemFlags::new(), alpha_grad_addr, 0);
    let accumulated_alpha_grad = builder.ins().fadd(existing_alpha_grad, final_alpha_grad);
    builder
        .ins()
        .store(MemFlags::new(), accumulated_alpha_grad, alpha_grad_addr, 0);

    log_pdf
}

/// Emit Beta distribution log PDF and gradient computation.
pub fn emit_beta_log_pdf_and_gradient(
    builder: &mut FunctionBuilder,
    grads_ptr: Value,
    param_indices: &[usize],
    observed: f64,
    trace_values: &[Value],
    trace_transforms: &[Option<String>],
) -> Value {
    let observed_val = builder.ins().f64const(observed);
    let alpha = trace_values[param_indices[0]];
    let beta = if param_indices.len() > 1 {
        trace_values[param_indices[1]]
    } else {
        builder.ins().f64const(1.0) // Default beta = 1 → Uniform(0,1)
    };

    // Beta log PDF: (alpha - 1) * log(x) + (beta - 1) * log(1 - x) - log_beta(alpha, beta)
    let one = builder.ins().f64const(1.0);
    let alpha_minus_1 = builder.ins().fsub(alpha, one);
    let beta_minus_1 = builder.ins().fsub(beta, one);

    let log_observed = emit_log_approx(builder, observed_val);
    let one_minus_observed = builder.ins().fsub(one, observed_val);
    let log_one_minus_observed = emit_log_approx(builder, one_minus_observed);

    let term1 = builder.ins().fmul(alpha_minus_1, log_observed);
    let term2 = builder.ins().fmul(beta_minus_1, log_one_minus_observed);

    // Complete Beta log PDF with proper normalization:
    // log B(α, β) = log Γ(α) + log Γ(β) - log Γ(α + β)
    // NOTE: This matches the implementation in graph_compiler.rs. Previously this
    // was simplified and omitted normalization, but that creates mathematical
    // inconsistencies and prevents proper model comparison.
    let log_gamma_alpha = emit_log_gamma_approx(builder, alpha);
    let log_gamma_beta = emit_log_gamma_approx(builder, beta);
    let alpha_plus_beta = builder.ins().fadd(alpha, beta);
    let log_gamma_alpha_plus_beta = emit_log_gamma_approx(builder, alpha_plus_beta);

    let log_beta_normalization = builder.ins().fadd(log_gamma_alpha, log_gamma_beta);
    let log_beta_normalization = builder.ins().fsub(log_beta_normalization, log_gamma_alpha_plus_beta);

    // Final log PDF: (α-1)*log(x) + (β-1)*log(1-x) - log B(α,β)
    let sum = builder.ins().fadd(term1, term2);
    let log_pdf = builder.ins().fsub(sum, log_beta_normalization);

    // Gradient w.r.t. alpha: d/dalpha log Beta(x|alpha,beta) = log(x)
    let alpha_grad = log_observed;

    // Apply transform chain rule for alpha parameter
    let final_alpha_grad = if param_indices[0] < trace_transforms.len() {
        if let Some(ref transform) = trace_transforms[param_indices[0]] {
            match transform.as_str() {
                "log" => {
                    // For log transform: α = exp(log_α), so dα/d(log_α) = α
                    // Chain rule: df/d(log_α) = df/dα * α
                    builder.ins().fmul(alpha_grad, alpha)
                }
                "sigmoid" => {
                    // Legacy sigmoid transform (less stable, but kept for compatibility)
                    let one2 = builder.ins().f64const(1.0);
                    let one_minus_alpha = builder.ins().fsub(one2, alpha);
                    let sigmoid_derivative = builder.ins().fmul(alpha, one_minus_alpha);
                    builder.ins().fmul(alpha_grad, sigmoid_derivative)
                }
                _ => alpha_grad,
            }
        } else {
            alpha_grad
        }
    } else {
        alpha_grad
    };

    // Accumulate alpha gradient
    let alpha_grad_offset = builder.ins().iconst(types::I64, (param_indices[0] as i64) * 8);
    let alpha_grad_addr = builder.ins().iadd(grads_ptr, alpha_grad_offset);
    let existing_alpha_grad = builder.ins().load(types::F64, MemFlags::new(), alpha_grad_addr, 0);
    let accumulated_alpha_grad = builder.ins().fadd(existing_alpha_grad, final_alpha_grad);
    builder
        .ins()
        .store(MemFlags::new(), accumulated_alpha_grad, alpha_grad_addr, 0);

    log_pdf
}

/// Emit Bernoulli distribution log probability and gradient computation.
pub fn emit_bernoulli_log_prob_and_gradient(
    builder: &mut FunctionBuilder,
    grads_ptr: Value,
    param_indices: &[usize],
    observed: f64,
    trace_values: &[Value],
    trace_transforms: &[Option<String>],
) -> Value {
    let p = trace_values[param_indices[0]];
    let observed_val = builder.ins().f64const(observed);

    // Log probability: x * log(p) + (1 - x) * log(1 - p)
    let one = builder.ins().f64const(1.0);
    let one_minus_p = builder.ins().fsub(one, p);

    let log_p = emit_log_approx(builder, p);
    let log_one_minus_p = emit_log_approx(builder, one_minus_p);

    let term1 = builder.ins().fmul(observed_val, log_p);
    let one_minus_x = builder.ins().fsub(one, observed_val);
    let term2 = builder.ins().fmul(one_minus_x, log_one_minus_p);

    let log_prob = builder.ins().fadd(term1, term2);

    // Gradient w.r.t. p: x/p - (1-x)/(1-p)
    let grad_term1 = builder.ins().fdiv(observed_val, p);
    let grad_term2 = builder.ins().fdiv(one_minus_x, one_minus_p);
    let p_grad = builder.ins().fsub(grad_term1, grad_term2);

    // Apply transform chain rule if probability was transformed
    let final_grad = if param_indices[0] < trace_transforms.len() {
        if let Some(ref transform) = trace_transforms[param_indices[0]] {
            match transform.as_str() {
                "logit" => {
                    // For logit transform: p = inv_logit(x), so dp/dx = p * (1-p)
                    // This is the same as sigmoid derivative but conceptually clearer
                    let one_const = builder.ins().f64const(1.0);
                    let one_minus_p = builder.ins().fsub(one_const, p);
                    let logit_derivative = builder.ins().fmul(p, one_minus_p);
                    builder.ins().fmul(p_grad, logit_derivative)
                }
                "sigmoid" => {
                    // Legacy sigmoid transform (same math as logit, kept for compatibility)
                    let one_const = builder.ins().f64const(1.0);
                    let one_minus_p2 = builder.ins().fsub(one_const, p);
                    let sigmoid_grad = builder.ins().fmul(p, one_minus_p2);
                    builder.ins().fmul(p_grad, sigmoid_grad)
                }
                _ => p_grad,
            }
        } else {
            p_grad
        }
    } else {
        p_grad
    };

    // Accumulate gradient
    let grad_offset = builder.ins().iconst(types::I64, (param_indices[0] as i64) * 8);
    let grad_addr = builder.ins().iadd(grads_ptr, grad_offset);
    let existing_grad = builder.ins().load(types::F64, MemFlags::new(), grad_addr, 0);
    let accumulated_grad = builder.ins().fadd(existing_grad, final_grad);
    builder.ins().store(MemFlags::new(), accumulated_grad, grad_addr, 0);

    log_prob
}

/// Emit Uniform distribution log PDF and gradient computation.
pub fn emit_uniform_log_pdf_and_gradient(
    builder: &mut FunctionBuilder,
    grads_ptr: Value,
    param_indices: &[usize],
    _observed: f64,
    trace_values: &[Value],
    trace_transforms: &[Option<String>],
) -> Value {
    let min_val = trace_values[param_indices[0]];
    let max_val = if param_indices.len() > 1 {
        trace_values[param_indices[1]]
    } else {
        builder.ins().f64const(1.0) // Default max = 1
    };

    // Log pdf: -log(max - min) if min <= x <= max, else -inf
    let width = builder.ins().fsub(max_val, min_val);
    let log_width = emit_log_approx(builder, width);
    let log_pdf = builder.ins().fneg(log_width);

    // Gradients for Uniform: d/dmin = 1/(max-min), d/dmax = -1/(max-min)
    if !param_indices.is_empty() {
        let one = builder.ins().f64const(1.0);
        let inv_width = builder.ins().fdiv(one, width);

        // Gradient w.r.t. min parameter
        let min_grad = inv_width;

        // Apply transform if needed
        let final_min_grad = if param_indices[0] < trace_transforms.len() {
            if let Some(ref transform) = trace_transforms[param_indices[0]] {
                if transform == "sigmoid" {
                    let one_const = builder.ins().f64const(1.0);
                    let one_minus_min = builder.ins().fsub(one_const, min_val);
                    let sigmoid_grad = builder.ins().fmul(min_val, one_minus_min);
                    builder.ins().fmul(min_grad, sigmoid_grad)
                } else {
                    min_grad
                }
            } else {
                min_grad
            }
        } else {
            min_grad
        };

        // Accumulate min gradient
        let min_grad_offset = builder.ins().iconst(types::I64, (param_indices[0] as i64) * 8);
        let min_grad_addr = builder.ins().iadd(grads_ptr, min_grad_offset);
        let existing_min_grad = builder.ins().load(types::F64, MemFlags::new(), min_grad_addr, 0);
        let accumulated_min_grad = builder.ins().fadd(existing_min_grad, final_min_grad);
        builder
            .ins()
            .store(MemFlags::new(), accumulated_min_grad, min_grad_addr, 0);

        // Handle max gradient if it's a parameter
        if param_indices.len() > 1 {
            let max_grad = builder.ins().fneg(inv_width);

            // Apply transform if needed
            let final_max_grad = if param_indices[1] < trace_transforms.len() {
                if let Some(ref transform) = trace_transforms[param_indices[1]] {
                    if transform == "sigmoid" {
                        let one_const = builder.ins().f64const(1.0);
                        let one_minus_max = builder.ins().fsub(one_const, max_val);
                        let sigmoid_grad = builder.ins().fmul(max_val, one_minus_max);
                        builder.ins().fmul(max_grad, sigmoid_grad)
                    } else {
                        max_grad
                    }
                } else {
                    max_grad
                }
            } else {
                max_grad
            };

            // Accumulate max gradient
            let max_grad_offset = builder.ins().iconst(types::I64, (param_indices[1] as i64) * 8);
            let max_grad_addr = builder.ins().iadd(grads_ptr, max_grad_offset);
            let existing_max_grad = builder.ins().load(types::F64, MemFlags::new(), max_grad_addr, 0);
            let accumulated_max_grad = builder.ins().fadd(existing_max_grad, final_max_grad);
            builder
                .ins()
                .store(MemFlags::new(), accumulated_max_grad, max_grad_addr, 0);
        }
    }

    log_pdf
}
