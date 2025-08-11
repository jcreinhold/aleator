//! Sufficient statistics operations for forward pass compilation.
//!
//! This module handles compilation of sufficient statistics optimizations for
//! batch observations from the same distribution. Instead of computing individual
//! log PDFs, these operations compute batch statistics for improved performance.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::unreachable)] // Valid: caller ensures only sufficient stats instructions are passed

use cranelift_codegen::ir::{InstBuilder, Value};
use cranelift_frontend::FunctionBuilder;
use cranelift_jit::JITModule;
use cranelift_module::Module;
use fxhash::FxHashMap;

use crate::autodiff::compilation::ir::{Instruction, TypedReg};

/// Handles sufficient statistics instruction compilation.
pub fn compile_sufficient_stats_instruction(
    inst: &Instruction,
    builder: &mut FunctionBuilder,
    reg_values: &mut FxHashMap<u32, Value>,
    log_prob_accum: Value,
    module: &mut JITModule,
    log_func: Option<cranelift_module::FuncId>,
) -> Value {
    match inst {
        Instruction::NormalSufficientStats {
            dest,
            sum,
            sum_sq,
            count,
            mu,
            sigma,
        } => {
            let result = compile_normal_sufficient_stats(
                builder, reg_values, module, log_func, *sum, *sum_sq, *count, mu, sigma,
            );
            reg_values.insert(dest.reg(), result);
            builder.ins().fadd(log_prob_accum, result)
        }

        Instruction::BernoulliSufficientStats {
            dest,
            successes,
            count,
            p,
        } => {
            let result =
                compile_bernoulli_sufficient_stats(builder, reg_values, module, log_func, *successes, *count, p);
            reg_values.insert(dest.reg(), result);
            builder.ins().fadd(log_prob_accum, result)
        }

        Instruction::GammaSufficientStats {
            dest,
            sum,
            sum_log,
            count,
            alpha,
            beta,
        } => {
            let result = compile_gamma_sufficient_stats(
                builder, reg_values, module, log_func, *sum, *sum_log, *count, alpha, beta,
            );
            reg_values.insert(dest.reg(), result);
            builder.ins().fadd(log_prob_accum, result)
        }

        _ => {
            // Should not reach here if called correctly
            unreachable!("Non-sufficient-stats instruction passed to sufficient stats handler");
        }
    }
}

/// Compiles Normal distribution sufficient statistics computation.
fn compile_normal_sufficient_stats(
    builder: &mut FunctionBuilder,
    reg_values: &FxHashMap<u32, Value>,
    module: &mut JITModule,
    log_func: Option<cranelift_module::FuncId>,
    sum: f64,
    sum_sq: f64,
    count: usize,
    mu: &TypedReg,
    sigma: &TypedReg,
) -> Value {
    // Compute log probability using sufficient statistics
    // log p(x|μ,σ) = -n/2 * log(2π) - n * log(σ) - 1/(2σ²) * Σ(x - μ)²
    // where Σ(x - μ)² = Σx² - 2μΣx + nμ²

    let mu_val = reg_values[&mu.reg()];
    let sigma_val = reg_values[&sigma.reg()];

    // Constants
    let n = builder.ins().f64const(count as f64);
    let sum_const = builder.ins().f64const(sum);
    let sum_sq_const = builder.ins().f64const(sum_sq);
    let neg_half = builder.ins().f64const(-0.5);
    let two = builder.ins().f64const(2.0);
    let log_2pi = builder.ins().f64const(1.837_877_066_409_345_3);

    // -n/2 * log(2π)
    let n_half = builder.ins().fmul(n, neg_half);
    let term1 = builder.ins().fmul(n_half, log_2pi);

    // -n * log(σ)
    let log_sigma = if let Some(log_func_id) = log_func {
        let log_ref = module.declare_func_in_func(log_func_id, builder.func);
        let call_inst = builder.ins().call(log_ref, &[sigma_val]);
        builder.inst_results(call_inst)[0]
    } else {
        builder.ins().f64const(0.0)
    };
    let n_log_sigma = builder.ins().fmul(n, log_sigma);
    let term2 = builder.ins().fneg(n_log_sigma);

    // Σ(x - μ)² = Σx² - 2μΣx + nμ²
    let two_mu = builder.ins().fmul(two, mu_val);
    let two_mu_sum = builder.ins().fmul(two_mu, sum_const);
    let sum_sq_centered_part1 = builder.ins().fsub(sum_sq_const, two_mu_sum);
    let mu_sq = builder.ins().fmul(mu_val, mu_val);
    let n_mu_sq = builder.ins().fmul(n, mu_sq);
    let sum_sq_centered = builder.ins().fadd(sum_sq_centered_part1, n_mu_sq);

    // -1/(2σ²) * Σ(x - μ)²
    let sigma_sq = builder.ins().fmul(sigma_val, sigma_val);
    let inv_two_sigma_sq = builder.ins().fdiv(neg_half, sigma_sq);
    let term3 = builder.ins().fmul(inv_two_sigma_sq, sum_sq_centered);

    // Sum all terms
    let partial = builder.ins().fadd(term1, term2);
    builder.ins().fadd(partial, term3)
}

/// Compiles Bernoulli distribution sufficient statistics computation.
fn compile_bernoulli_sufficient_stats(
    builder: &mut FunctionBuilder,
    reg_values: &FxHashMap<u32, Value>,
    module: &mut JITModule,
    log_func: Option<cranelift_module::FuncId>,
    successes: usize,
    count: usize,
    p: &TypedReg,
) -> Value {
    // log p(x|p) = k * log(p) + (n-k) * log(1-p)
    let p_val = reg_values[&p.reg()];

    let k = builder.ins().f64const(successes as f64);
    let n = builder.ins().f64const(count as f64);
    let one = builder.ins().f64const(1.0);

    // log(p) and log(1-p)
    let log_p = if let Some(log_func_id) = log_func {
        let log_ref = module.declare_func_in_func(log_func_id, builder.func);
        let call_inst = builder.ins().call(log_ref, &[p_val]);
        builder.inst_results(call_inst)[0]
    } else {
        builder.ins().f64const(0.0)
    };

    let one_minus_p = builder.ins().fsub(one, p_val);
    let log_one_minus_p = if let Some(log_func_id) = log_func {
        let log_ref = module.declare_func_in_func(log_func_id, builder.func);
        let call_inst = builder.ins().call(log_ref, &[one_minus_p]);
        builder.inst_results(call_inst)[0]
    } else {
        builder.ins().f64const(0.0)
    };

    // k * log(p)
    let term1 = builder.ins().fmul(k, log_p);

    // (n-k) * log(1-p)
    let n_minus_k = builder.ins().fsub(n, k);
    let term2 = builder.ins().fmul(n_minus_k, log_one_minus_p);

    // Sum terms
    builder.ins().fadd(term1, term2)
}

/// Compiles Gamma distribution sufficient statistics computation.
fn compile_gamma_sufficient_stats(
    builder: &mut FunctionBuilder,
    reg_values: &FxHashMap<u32, Value>,
    module: &mut JITModule,
    log_func: Option<cranelift_module::FuncId>,
    sum: f64,
    sum_log: f64,
    count: usize,
    alpha: &TypedReg,
    beta: &TypedReg,
) -> Value {
    // log p(x|α,β) = n*α*log(β) - n*log(Γ(α)) + (α-1)*Σlog(x) - β*Σx
    let alpha_val = reg_values[&alpha.reg()];
    let beta_val = reg_values[&beta.reg()];

    let n = builder.ins().f64const(count as f64);
    let sum_const = builder.ins().f64const(sum);
    let sum_log_const = builder.ins().f64const(sum_log);
    let one = builder.ins().f64const(1.0);

    // n*α*log(β)
    let n_alpha = builder.ins().fmul(n, alpha_val);
    let log_beta = if let Some(log_func_id) = log_func {
        let log_ref = module.declare_func_in_func(log_func_id, builder.func);
        let call_inst = builder.ins().call(log_ref, &[beta_val]);
        builder.inst_results(call_inst)[0]
    } else {
        builder.ins().f64const(0.0)
    };
    let term1 = builder.ins().fmul(n_alpha, log_beta);

    // -n*log(Γ(α)) - using Stirling's approximation
    let half = builder.ins().f64const(0.5);
    let log_2pi = builder.ins().f64const(1.837_877_066_409_345_3);
    let alpha_minus_half = builder.ins().fsub(alpha_val, half);
    let log_alpha = if let Some(log_func_id) = log_func {
        let log_ref = module.declare_func_in_func(log_func_id, builder.func);
        let call_inst = builder.ins().call(log_ref, &[alpha_val]);
        builder.inst_results(call_inst)[0]
    } else {
        builder.ins().f64const(0.0)
    };
    let stirling1 = builder.ins().fmul(alpha_minus_half, log_alpha);
    let stirling2 = builder.ins().fsub(stirling1, alpha_val);
    let half_log_2pi = builder.ins().fmul(half, log_2pi);
    let log_gamma_alpha = builder.ins().fadd(stirling2, half_log_2pi);
    let n_log_gamma_alpha = builder.ins().fmul(n, log_gamma_alpha);
    let term2 = builder.ins().fneg(n_log_gamma_alpha);

    // (α-1)*Σlog(x)
    let alpha_minus_one = builder.ins().fsub(alpha_val, one);
    let term3 = builder.ins().fmul(alpha_minus_one, sum_log_const);

    // -β*Σx
    let beta_sum = builder.ins().fmul(beta_val, sum_const);
    let term4 = builder.ins().fneg(beta_sum);

    // Sum all terms
    let partial1 = builder.ins().fadd(term1, term2);
    let partial2 = builder.ins().fadd(partial1, term3);
    builder.ins().fadd(partial2, term4)
}

/// Checks if an instruction is a sufficient statistics operation.
pub fn is_sufficient_stats_instruction(inst: &Instruction) -> bool {
    matches!(
        inst,
        Instruction::NormalSufficientStats { .. }
            | Instruction::BernoulliSufficientStats { .. }
            | Instruction::GammaSufficientStats { .. }
    )
}
