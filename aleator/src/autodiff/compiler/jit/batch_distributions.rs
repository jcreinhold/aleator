//! Batch distribution implementations using sufficient statistics.
//!
//! This module provides efficient log PDF and gradient computations for
//! batch observations using sufficient statistics instead of processing
//! each observation individually.

#![allow(clippy::indexing_slicing)] // All array accesses are bounds-checked by trace construction
#![allow(clippy::arithmetic_side_effects)] // Mathematical operations are bounded by problem domain
#![allow(clippy::panic)] // Panics used for debug assertions on incorrect usage

use cranelift::prelude::*;
use cranelift_frontend::FunctionBuilder;

use super::super::graphs::sufficient_stats::SufficientStats;
use super::math::emit_log_approx;

/// Emit Normal distribution batch log PDF and gradient computation using sufficient statistics.
///
/// For n observations with sufficient statistics (count, sum, `sum_of_squares`),
/// the log likelihood is: n * (-0.5 * log(2π) - log(σ)) - 0.5 * (`sum_of_squares` - 2*μ*sum + n*μ²) / σ²
///
/// # Panics
/// Panics if provided sufficient statistics are not for Normal distribution
pub fn emit_normal_batch_log_pdf_and_gradient(
    builder: &mut FunctionBuilder,
    grads_ptr: Value,
    param_indices: &[usize],
    sufficient_stats: &SufficientStats,
    trace_values: &[Value],
    trace_transforms: &[Option<String>],
) -> Value {
    let SufficientStats::Normal {
        count,
        sum,
        sum_of_squares,
    } = sufficient_stats
    else {
        panic!("Expected Normal sufficient statistics for Normal batch");
    };

    let mu = trace_values[param_indices[0]];
    let sigma = if param_indices.len() > 1 {
        trace_values[param_indices[1]]
    } else {
        builder.ins().f64const(1.0) // Default sigma = 1
    };

    let n = builder.ins().f64const(*count as f64);
    let sum_val = builder.ins().f64const(*sum);
    let sum_of_squares_val = builder.ins().f64const(*sum_of_squares);

    // Compute log pdf: n * (-0.5 * log(2*pi) - log(sigma)) - 0.5 * (sum_of_squares - 2*mu*sum + n*mu²) / sigma²
    #[allow(clippy::unreadable_literal)] // Mathematical constant log(2*pi) precision needed
    let log_2pi = builder.ins().f64const(1.8378770664093453); // log(2*pi)
    let neg_half = builder.ins().f64const(-0.5);
    let neg_half_log_2pi = builder.ins().fmul(neg_half, log_2pi);

    // n * (-0.5 * log(2*pi) - log(sigma))
    let log_sigma = emit_log_approx(builder, sigma);
    let neg_log_sigma = builder.ins().fneg(log_sigma);
    let constant_term = builder.ins().fadd(neg_half_log_2pi, neg_log_sigma);
    let n_constant = builder.ins().fmul(n, constant_term);

    // Quadratic term: -0.5 * (sum_of_squares - 2*mu*sum + n*mu²) / sigma²
    let mu_sq = builder.ins().fmul(mu, mu);
    let n_mu_sq = builder.ins().fmul(n, mu_sq);
    let two = builder.ins().f64const(2.0);
    let mu_sum = builder.ins().fmul(mu, sum_val);
    let two_mu_sum = builder.ins().fmul(two, mu_sum);

    let quadratic = builder.ins().fsub(sum_of_squares_val, two_mu_sum);
    let quadratic = builder.ins().fadd(quadratic, n_mu_sq);

    let sigma_sq = builder.ins().fmul(sigma, sigma);
    let normalized_quadratic = builder.ins().fdiv(quadratic, sigma_sq);
    let neg_half_normalized = builder.ins().fmul(neg_half, normalized_quadratic);

    let log_pdf = builder.ins().fadd(n_constant, neg_half_normalized);

    // Emit gradient computation
    // d/dmu log p = (sum - n*mu) / sigma²
    let n_mu = builder.ins().fmul(n, mu);
    let sum_minus_n_mu = builder.ins().fsub(sum_val, n_mu);
    let mu_grad = builder.ins().fdiv(sum_minus_n_mu, sigma_sq);

    // Add prior gradient for mu (Normal(0, 1))
    let neg_mu = builder.ins().fneg(mu);
    let total_mu_grad = builder.ins().fadd(mu_grad, neg_mu);

    // Apply transform chain rule if needed
    let final_grad = if param_indices[0] < trace_transforms.len() {
        if let Some(ref transform) = trace_transforms[param_indices[0]] {
            match transform.as_str() {
                "exp" => builder.ins().fmul(total_mu_grad, mu),
                "sigmoid" => {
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

    // Accumulate mu gradient
    let mu_grad_offset = builder.ins().iconst(types::I64, (param_indices[0] as i64) * 8);
    let mu_grad_addr = builder.ins().iadd(grads_ptr, mu_grad_offset);
    let existing_grad = builder.ins().load(types::F64, MemFlags::new(), mu_grad_addr, 0);
    let accumulated_grad = builder.ins().fadd(existing_grad, final_grad);
    builder.ins().store(MemFlags::new(), accumulated_grad, mu_grad_addr, 0);

    // Handle sigma gradient if sigma is a parameter
    if param_indices.len() > 1 {
        // d/dsigma log p = -n/sigma + (sum_of_squares - 2*mu*sum + n*mu²) / sigma³
        let n_over_sigma = builder.ins().fdiv(n, sigma);
        let neg_n_over_sigma = builder.ins().fneg(n_over_sigma);

        let sigma_cubed = builder.ins().fmul(sigma_sq, sigma);
        let term2 = builder.ins().fdiv(quadratic, sigma_cubed);

        let sigma_grad = builder.ins().fadd(neg_n_over_sigma, term2);

        // Apply transform chain rule if needed
        let final_sigma_grad = if param_indices[1] < trace_transforms.len() {
            if let Some(ref transform) = trace_transforms[param_indices[1]] {
                if transform == "exp" {
                    builder.ins().fmul(sigma_grad, sigma)
                } else {
                    sigma_grad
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

    // Prior log prob for mu (same as single observation case)
    let mu_sq = builder.ins().fmul(mu, mu);
    let neg_half2 = builder.ins().f64const(-0.5);
    let neg_half_mu_sq = builder.ins().fmul(neg_half2, mu_sq);
    let prior_log_prob = builder.ins().fadd(neg_half_log_2pi, neg_half_mu_sq);

    // Return total log probability
    builder.ins().fadd(log_pdf, prior_log_prob)
}

/// Emit Gamma distribution batch log PDF and gradient computation using sufficient statistics.
///
/// # Panics
/// Panics if provided sufficient statistics are not for Gamma distribution
pub fn emit_gamma_batch_log_pdf_and_gradient(
    builder: &mut FunctionBuilder,
    grads_ptr: Value,
    param_indices: &[usize],
    sufficient_stats: &SufficientStats,
    trace_values: &[Value],
    trace_transforms: &[Option<String>],
) -> Value {
    let SufficientStats::Gamma {
        count,
        sum,
        sum_of_logs,
    } = sufficient_stats
    else {
        panic!("Expected Gamma sufficient statistics for Gamma batch");
    };

    let alpha = trace_values[param_indices[0]];
    let beta = if param_indices.len() > 1 {
        trace_values[param_indices[1]]
    } else {
        builder.ins().f64const(1.0) // Default beta = 1
    };

    let n = builder.ins().f64const(*count as f64);
    let sum_val = builder.ins().f64const(*sum);
    let sum_of_logs_val = builder.ins().f64const(*sum_of_logs);

    // Batch log pdf: n * (alpha * log(beta) - log_gamma(alpha)) + (alpha - 1) * sum_of_logs - beta * sum
    let one = builder.ins().f64const(1.0);
    let alpha_minus_1 = builder.ins().fsub(alpha, one);
    let term1 = builder.ins().fmul(alpha_minus_1, sum_of_logs_val);

    let beta_sum = builder.ins().fmul(beta, sum_val);
    let neg_beta_sum = builder.ins().fneg(beta_sum);

    let log_beta = emit_log_approx(builder, beta);
    let alpha_log_beta = builder.ins().fmul(alpha, log_beta);
    let n_alpha_log_beta = builder.ins().fmul(n, alpha_log_beta);

    // Simplified: ignore log_gamma for now
    let log_pdf = builder.ins().fadd(term1, neg_beta_sum);
    let log_pdf = builder.ins().fadd(log_pdf, n_alpha_log_beta);

    // Batch gradient computation
    // d/dalpha log p = n * log(beta) + sum_of_logs
    let alpha_grad = builder.ins().fmul(n, log_beta);
    let alpha_grad = builder.ins().fadd(alpha_grad, sum_of_logs_val);

    // Apply exp transform chain rule
    let final_alpha_grad = if param_indices[0] < trace_transforms.len() {
        if let Some(ref transform) = trace_transforms[param_indices[0]] {
            if transform == "exp" {
                builder.ins().fmul(alpha_grad, alpha)
            } else {
                alpha_grad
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

/// Emit Bernoulli distribution batch log probability and gradient computation using sufficient statistics.
///
/// # Panics
/// Panics if provided sufficient statistics are not for Bernoulli distribution
pub fn emit_bernoulli_batch_log_prob_and_gradient(
    builder: &mut FunctionBuilder,
    grads_ptr: Value,
    param_indices: &[usize],
    sufficient_stats: &SufficientStats,
    trace_values: &[Value],
    trace_transforms: &[Option<String>],
) -> Value {
    let SufficientStats::Bernoulli { count, successes } = sufficient_stats else {
        panic!("Expected Bernoulli sufficient statistics for Bernoulli batch");
    };

    let p = trace_values[param_indices[0]];

    let successes_val = builder.ins().f64const(*successes as f64);
    let failures_val = builder.ins().f64const((*count - *successes) as f64);

    // Batch log probability: successes * log(p) + failures * log(1 - p)
    let one = builder.ins().f64const(1.0);
    let one_minus_p = builder.ins().fsub(one, p);

    let log_p = emit_log_approx(builder, p);
    let log_one_minus_p = emit_log_approx(builder, one_minus_p);

    let term1 = builder.ins().fmul(successes_val, log_p);
    let term2 = builder.ins().fmul(failures_val, log_one_minus_p);
    let log_prob = builder.ins().fadd(term1, term2);

    // Batch gradient: d/dp log p = successes/p - failures/(1-p)
    let grad_term1 = builder.ins().fdiv(successes_val, p);
    let grad_term2 = builder.ins().fdiv(failures_val, one_minus_p);
    let p_grad = builder.ins().fsub(grad_term1, grad_term2);

    // Apply sigmoid transform chain rule if probability was transformed
    let final_grad = if param_indices[0] < trace_transforms.len() {
        if let Some(ref transform) = trace_transforms[param_indices[0]] {
            if transform == "sigmoid" {
                let one_const = builder.ins().f64const(1.0);
                let one_minus_p2 = builder.ins().fsub(one_const, p);
                let sigmoid_grad = builder.ins().fmul(p, one_minus_p2);
                builder.ins().fmul(p_grad, sigmoid_grad)
            } else {
                p_grad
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
