//! Distribution log PDF operations for forward pass compilation.
//!
//! This module handles compilation of log probability density function computations
//! for various probability distributions including:
//! - Normal distribution with proper log(2π) handling
//! - Gamma distribution with Stirling's approximation
//! - Beta distribution with log-gamma function approximations
//! - Uniform distribution with bounds checking
//! - Bernoulli distribution for binary outcomes

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::unreachable)] // Valid: caller ensures only distribution instructions are passed

use cranelift_codegen::ir::{InstBuilder, Value};
use cranelift_frontend::FunctionBuilder;
use cranelift_jit::JITModule;
use cranelift_module::Module;
use fxhash::FxHashMap;

use crate::autodiff::compilation::ir::{Instruction, TypedReg};

/// Handles distribution log PDF instruction compilation.
pub fn compile_distribution_instruction(
    inst: &Instruction,
    builder: &mut FunctionBuilder,
    reg_values: &mut FxHashMap<u32, Value>,
    log_prob_accum: Value,
    module: &mut JITModule,
    log_func: Option<cranelift_module::FuncId>,
) -> Value {
    match inst {
        Instruction::NormalLogPdf { dest, x, mu, sigma } => {
            let result = compile_normal_log_pdf(builder, reg_values, module, log_func, x, mu, sigma);
            reg_values.insert(dest.reg(), result);
            builder.ins().fadd(log_prob_accum, result)
        }

        Instruction::GammaLogPdf { dest, x, alpha, beta } => {
            let result = compile_gamma_log_pdf(builder, reg_values, module, log_func, x, alpha, beta);
            reg_values.insert(dest.reg(), result);
            builder.ins().fadd(log_prob_accum, result)
        }

        Instruction::BetaLogPdf { dest, x, alpha, beta } => {
            let result = compile_beta_log_pdf(builder, reg_values, module, log_func, x, alpha, beta);
            reg_values.insert(dest.reg(), result);
            builder.ins().fadd(log_prob_accum, result)
        }

        Instruction::UniformLogPdf { dest, x, min, max } => {
            let result = compile_uniform_log_pdf(builder, reg_values, module, log_func, x, min, max);
            reg_values.insert(dest.reg(), result);
            builder.ins().fadd(log_prob_accum, result)
        }

        Instruction::BernoulliLogProb { dest, x, p } => {
            let result = compile_bernoulli_log_prob(builder, reg_values, module, log_func, x, p);
            reg_values.insert(dest.reg(), result);
            builder.ins().fadd(log_prob_accum, result)
        }

        _ => {
            // Should not reach here if called correctly
            unreachable!("Non-distribution instruction passed to distribution handler");
        }
    }
}

/// Compiles normal distribution log PDF computation.
fn compile_normal_log_pdf(
    builder: &mut FunctionBuilder,
    reg_values: &FxHashMap<u32, Value>,
    module: &mut JITModule,
    log_func: Option<cranelift_module::FuncId>,
    x: &TypedReg,
    mu: &TypedReg,
    sigma: &TypedReg,
) -> Value {
    // log_pdf = -0.5 * log(2π) - log(sigma) - 0.5 * ((x - mu) / sigma)^2
    let x_val = reg_values.get(&x.reg()).copied().unwrap_or_else(|| {
        tracing::error!("Missing x register {} in reg_values", x.reg());
        panic!("Missing x register {} in reg_values", x.reg());
    });
    let mu_val = reg_values.get(&mu.reg()).copied().unwrap_or_else(|| {
        tracing::error!("Missing mu register {} in reg_values", mu.reg());
        panic!("Missing mu register {} in reg_values", mu.reg());
    });
    let sigma_val = reg_values.get(&sigma.reg()).copied().unwrap_or_else(|| {
        tracing::error!(
            "Missing sigma register {} in reg_values. Available registers: {:?}",
            sigma.reg(),
            reg_values.keys().copied().collect::<Vec<_>>()
        );
        tracing::error!("Sigma TypedReg: {:?}", sigma);
        tracing::error!("All typed regs - x: {:?}, mu: {:?}, sigma: {:?}", x, mu, sigma);
        panic!("Missing sigma register {} in reg_values", sigma.reg());
    });

    // Constants
    let neg_half = builder.ins().f64const(-0.5);
    let log_2pi = builder.ins().f64const(1.837_877_066_409_345_3); // log(2π)
    let half_log_2pi = builder.ins().fmul(neg_half, log_2pi);

    // -log(sigma) using proper log instruction
    let log_sigma = if let Some(log_func_id) = log_func {
        let log_ref = module.declare_func_in_func(log_func_id, builder.func);
        let call_inst = builder.ins().call(log_ref, &[sigma_val]);
        builder.inst_results(call_inst)[0]
    } else {
        // Fallback approximation if log function is not available
        // This should rarely happen on modern systems
        tracing::error!("Log function not available for NormalLogPdf - using 0.0 fallback for log(sigma)");
        builder.ins().f64const(0.0)
    };
    let neg_log_sigma = builder.ins().fneg(log_sigma);

    // ((x - mu) / sigma)^2
    let diff = builder.ins().fsub(x_val, mu_val);
    let standardized = builder.ins().fdiv(diff, sigma_val);
    let sq = builder.ins().fmul(standardized, standardized);
    let neg_half_sq = builder.ins().fmul(neg_half, sq);

    // Combine
    let result = builder.ins().fadd(half_log_2pi, neg_log_sigma);
    builder.ins().fadd(result, neg_half_sq)
}

/// Compiles gamma distribution log PDF computation using Stirling's approximation.
fn compile_gamma_log_pdf(
    builder: &mut FunctionBuilder,
    reg_values: &FxHashMap<u32, Value>,
    module: &mut JITModule,
    log_func: Option<cranelift_module::FuncId>,
    x: &TypedReg,
    alpha: &TypedReg,
    beta: &TypedReg,
) -> Value {
    // Gamma log PDF: (alpha - 1) * log(x) - beta * x + alpha * log(beta) - log(Gamma(alpha))
    let x_val = reg_values[&x.reg()];
    let alpha_val = reg_values[&alpha.reg()];
    let beta_val = reg_values[&beta.reg()];

    // (alpha - 1) * log(x)
    let minus_one = builder.ins().f64const(-1.0);
    let alpha_minus_one = builder.ins().fadd(alpha_val, minus_one);
    let log_x = if let Some(log_func_id) = log_func {
        let log_ref = module.declare_func_in_func(log_func_id, builder.func);
        let call_inst = builder.ins().call(log_ref, &[x_val]);
        builder.inst_results(call_inst)[0]
    } else {
        tracing::error!("Log function not available for GammaLogPdf - using 0.0 fallback for log(x)");
        builder.ins().f64const(0.0)
    };
    let term1 = builder.ins().fmul(alpha_minus_one, log_x);

    // -beta * x
    let neg_beta = builder.ins().fneg(beta_val);
    let term2 = builder.ins().fmul(neg_beta, x_val);

    // alpha * log(beta)
    let log_beta = if let Some(log_func_id) = log_func {
        let log_ref = module.declare_func_in_func(log_func_id, builder.func);
        let call_inst = builder.ins().call(log_ref, &[beta_val]);
        builder.inst_results(call_inst)[0]
    } else {
        tracing::error!("Log function not available for GammaLogPdf - using 0.0 fallback for log(beta)");
        builder.ins().f64const(0.0)
    };
    let term3 = builder.ins().fmul(alpha_val, log_beta);

    // For log(Gamma(alpha)), we use Stirling's approximation with correction terms
    // log(Gamma(alpha)) ≈ (alpha - 0.5) * log(alpha) - alpha + 0.5 * log(2π) + 1/(12*alpha)
    // This improves accuracy for smaller alpha values
    let half = builder.ins().f64const(0.5);
    let alpha_minus_half = builder.ins().fsub(alpha_val, half);
    let log_alpha = if let Some(log_func_id) = log_func {
        let log_ref = module.declare_func_in_func(log_func_id, builder.func);
        let call_inst = builder.ins().call(log_ref, &[alpha_val]);
        builder.inst_results(call_inst)[0]
    } else {
        tracing::error!(
            "Log function not available for GammaLogPdf - using 0.0 fallback for log(alpha) in Stirling's approximation"
        );
        builder.ins().f64const(0.0)
    };
    let log_gamma_term1 = builder.ins().fmul(alpha_minus_half, log_alpha);
    let log_gamma_term2 = builder.ins().fneg(alpha_val);
    let log_2pi = builder.ins().f64const(1.837_877_066_409_345_3);
    let half_log_2pi = builder.ins().fmul(half, log_2pi);

    // Add correction term: 1/(12*alpha)
    let twelve = builder.ins().f64const(12.0);
    let twelve_alpha = builder.ins().fmul(twelve, alpha_val);
    let one_const = builder.ins().f64const(1.0);
    let correction = builder.ins().fdiv(one_const, twelve_alpha);

    let log_gamma_approx = builder.ins().fadd(log_gamma_term1, log_gamma_term2);
    let log_gamma_approx = builder.ins().fadd(log_gamma_approx, half_log_2pi);
    let log_gamma_approx = builder.ins().fadd(log_gamma_approx, correction);

    // Combine all terms
    let result = builder.ins().fadd(term1, term2);
    let result = builder.ins().fadd(result, term3);
    builder.ins().fsub(result, log_gamma_approx)
}

/// Compiles beta distribution log PDF computation using log-gamma approximations.
fn compile_beta_log_pdf(
    builder: &mut FunctionBuilder,
    reg_values: &FxHashMap<u32, Value>,
    module: &mut JITModule,
    log_func: Option<cranelift_module::FuncId>,
    x: &TypedReg,
    alpha: &TypedReg,
    beta: &TypedReg,
) -> Value {
    // Beta log PDF: (alpha - 1) * log(x) + (beta - 1) * log(1 - x) - log(B(alpha, beta))
    // where log(B(alpha, beta)) = log(Gamma(alpha)) + log(Gamma(beta)) - log(Gamma(alpha + beta))
    let x_val = reg_values[&x.reg()];
    let alpha_val = reg_values[&alpha.reg()];
    let beta_val = reg_values[&beta.reg()];

    // (alpha - 1) * log(x)
    let one = builder.ins().f64const(1.0);
    let alpha_minus_one = builder.ins().fsub(alpha_val, one);
    let log_x = if let Some(log_func_id) = log_func {
        let log_ref = module.declare_func_in_func(log_func_id, builder.func);
        let call_inst = builder.ins().call(log_ref, &[x_val]);
        builder.inst_results(call_inst)[0]
    } else {
        tracing::error!("Log function not available for BetaLogPdf - using 0.0 fallback for log(x)");
        builder.ins().f64const(0.0)
    };
    let term1 = builder.ins().fmul(alpha_minus_one, log_x);

    // (beta - 1) * log(1 - x)
    let beta_minus_one = builder.ins().fsub(beta_val, one);
    let one_minus_x = builder.ins().fsub(one, x_val);
    let log_one_minus_x = if let Some(log_func_id) = log_func {
        let log_ref = module.declare_func_in_func(log_func_id, builder.func);
        let call_inst = builder.ins().call(log_ref, &[one_minus_x]);
        builder.inst_results(call_inst)[0]
    } else {
        tracing::error!("Log function not available for BetaLogPdf - using 0.0 fallback for log(1-x)");
        builder.ins().f64const(0.0)
    };
    let term2 = builder.ins().fmul(beta_minus_one, log_one_minus_x);

    // Use Stirling's approximation for log-gamma functions
    let log_beta_fn = compile_log_beta_function(builder, module, log_func, alpha_val, beta_val);

    // Combine all terms
    let result = builder.ins().fadd(term1, term2);
    builder.ins().fsub(result, log_beta_fn)
}

/// Helper function to compute log(B(alpha, beta)) using Stirling's approximation.
fn compile_log_beta_function(
    builder: &mut FunctionBuilder,
    module: &mut JITModule,
    log_func: Option<cranelift_module::FuncId>,
    alpha_val: Value,
    beta_val: Value,
) -> Value {
    // log(B(alpha, beta)) = log(Gamma(alpha)) + log(Gamma(beta)) - log(Gamma(alpha + beta))
    let half = builder.ins().f64const(0.5);
    let log_2pi = builder.ins().f64const(1.837_877_066_409_345_3);
    let twelve = builder.ins().f64const(12.0);
    let one_const = builder.ins().f64const(1.0);

    // log(Gamma(alpha)) using Stirling's approximation with correction term
    let alpha_minus_half = builder.ins().fsub(alpha_val, half);
    let log_alpha = if let Some(log_func_id) = log_func {
        let log_ref = module.declare_func_in_func(log_func_id, builder.func);
        let call_inst = builder.ins().call(log_ref, &[alpha_val]);
        builder.inst_results(call_inst)[0]
    } else {
        tracing::error!(
            "Log function not available for BetaLogPdf - using 0.0 fallback for log(alpha) in log(Gamma(alpha))"
        );
        builder.ins().f64const(0.0)
    };
    let log_gamma_alpha_term1 = builder.ins().fmul(alpha_minus_half, log_alpha);
    let log_gamma_alpha_term2 = builder.ins().fneg(alpha_val);
    let half_log_2pi = builder.ins().fmul(half, log_2pi);
    let log_gamma_alpha = builder.ins().fadd(log_gamma_alpha_term1, log_gamma_alpha_term2);
    let log_gamma_alpha = builder.ins().fadd(log_gamma_alpha, half_log_2pi);

    // Add correction term: 1/(12*alpha)
    let twelve_alpha = builder.ins().fmul(twelve, alpha_val);
    let correction_alpha = builder.ins().fdiv(one_const, twelve_alpha);
    let log_gamma_alpha = builder.ins().fadd(log_gamma_alpha, correction_alpha);

    // log(Gamma(beta)) using Stirling's approximation with correction term
    let beta_minus_half = builder.ins().fsub(beta_val, half);
    let log_beta_val = if let Some(log_func_id) = log_func {
        let log_ref = module.declare_func_in_func(log_func_id, builder.func);
        let call_inst = builder.ins().call(log_ref, &[beta_val]);
        builder.inst_results(call_inst)[0]
    } else {
        tracing::error!(
            "Log function not available for BetaLogPdf - using 0.0 fallback for log(beta) in log(Gamma(beta))"
        );
        builder.ins().f64const(0.0)
    };
    let log_gamma_beta_term1 = builder.ins().fmul(beta_minus_half, log_beta_val);
    let log_gamma_beta_term2 = builder.ins().fneg(beta_val);
    let log_gamma_beta = builder.ins().fadd(log_gamma_beta_term1, log_gamma_beta_term2);
    let log_gamma_beta = builder.ins().fadd(log_gamma_beta, half_log_2pi);

    // Add correction term: 1/(12*beta)
    let twelve_beta = builder.ins().fmul(twelve, beta_val);
    let correction_beta = builder.ins().fdiv(one_const, twelve_beta);
    let log_gamma_beta = builder.ins().fadd(log_gamma_beta, correction_beta);

    // log(Gamma(alpha + beta)) using Stirling's approximation with correction term
    let alpha_plus_beta = builder.ins().fadd(alpha_val, beta_val);
    let alpha_beta_minus_half = builder.ins().fsub(alpha_plus_beta, half);
    let log_alpha_beta = if let Some(log_func_id) = log_func {
        let log_ref = module.declare_func_in_func(log_func_id, builder.func);
        let call_inst = builder.ins().call(log_ref, &[alpha_plus_beta]);
        builder.inst_results(call_inst)[0]
    } else {
        tracing::error!(
            "Log function not available for BetaLogPdf - using 0.0 fallback for log(alpha+beta) in log(Gamma(alpha+beta))"
        );
        builder.ins().f64const(0.0)
    };
    let log_gamma_ab_term1 = builder.ins().fmul(alpha_beta_minus_half, log_alpha_beta);
    let log_gamma_ab_term2 = builder.ins().fneg(alpha_plus_beta);
    let log_gamma_alpha_beta = builder.ins().fadd(log_gamma_ab_term1, log_gamma_ab_term2);
    let log_gamma_alpha_beta = builder.ins().fadd(log_gamma_alpha_beta, half_log_2pi);

    // Add correction term: 1/(12*(alpha+beta))
    let twelve_alpha_beta = builder.ins().fmul(twelve, alpha_plus_beta);
    let correction_alpha_beta = builder.ins().fdiv(one_const, twelve_alpha_beta);
    let log_gamma_alpha_beta = builder.ins().fadd(log_gamma_alpha_beta, correction_alpha_beta);

    // log(B(alpha, beta)) = log(Gamma(alpha)) + log(Gamma(beta)) - log(Gamma(alpha + beta))
    let log_beta_fn = builder.ins().fadd(log_gamma_alpha, log_gamma_beta);
    builder.ins().fsub(log_beta_fn, log_gamma_alpha_beta)
}

/// Compiles uniform distribution log PDF with bounds checking.
fn compile_uniform_log_pdf(
    builder: &mut FunctionBuilder,
    reg_values: &FxHashMap<u32, Value>,
    module: &mut JITModule,
    log_func: Option<cranelift_module::FuncId>,
    x: &TypedReg,
    min: &TypedReg,
    max: &TypedReg,
) -> Value {
    // Uniform log PDF: -log(max - min) if min <= x < max, else -inf
    let x_val = reg_values[&x.reg()];
    let min_val = reg_values[&min.reg()];
    let max_val = reg_values[&max.reg()];

    tracing::trace!("UniformLogPdf: x_reg={:?}, min_reg={:?}, max_reg={:?}", x, min, max);

    // Calculate width = max - min
    let width = builder.ins().fsub(max_val, min_val);

    // Compute log(width) using libcall
    let log_width = if let Some(log_func_id) = log_func {
        let log_ref = module.declare_func_in_func(log_func_id, builder.func);
        let call_inst = builder.ins().call(log_ref, &[width]);
        builder.inst_results(call_inst)[0]
    } else {
        // Fallback if log not available
        tracing::error!("Log function not available for UniformLogPdf - using 0.0 fallback for log(width)");
        builder.ins().f64const(0.0)
    };

    // -log(width)
    let neg_log_width = builder.ins().fneg(log_width);

    // Check bounds: min <= x < max
    // If x is out of bounds, log probability is -infinity
    let x_ge_min = builder.ins().fcmp(
        cranelift_codegen::ir::condcodes::FloatCC::GreaterThanOrEqual,
        x_val,
        min_val,
    );
    let x_lt_max = builder
        .ins()
        .fcmp(cranelift_codegen::ir::condcodes::FloatCC::LessThan, x_val, max_val);
    let in_bounds = builder.ins().band(x_ge_min, x_lt_max);

    // Use select to return -log(width) if in bounds, -inf if out of bounds
    let neg_inf = builder.ins().f64const(f64::NEG_INFINITY);
    builder.ins().select(in_bounds, neg_log_width, neg_inf)
}

/// Compiles Bernoulli log probability computation.
fn compile_bernoulli_log_prob(
    builder: &mut FunctionBuilder,
    reg_values: &FxHashMap<u32, Value>,
    module: &mut JITModule,
    log_func: Option<cranelift_module::FuncId>,
    x: &TypedReg,
    p: &TypedReg,
) -> Value {
    // Bernoulli log prob: x * log(p) + (1 - x) * log(1 - p)
    let x_val = reg_values[&x.reg()];
    let p_val = reg_values[&p.reg()];

    // x * log(p)
    let log_p = if let Some(log_func_id) = log_func {
        let log_ref = module.declare_func_in_func(log_func_id, builder.func);
        let call_inst = builder.ins().call(log_ref, &[p_val]);
        builder.inst_results(call_inst)[0]
    } else {
        tracing::error!("Log function not available for BernoulliLogProb - using 0.0 fallback for log(p)");
        builder.ins().f64const(0.0)
    };
    let term1 = builder.ins().fmul(x_val, log_p);

    // (1 - x) * log(1 - p)
    let one = builder.ins().f64const(1.0);
    let one_minus_x = builder.ins().fsub(one, x_val);
    let one_minus_p = builder.ins().fsub(one, p_val);
    let log_one_minus_p = if let Some(log_func_id) = log_func {
        let log_ref = module.declare_func_in_func(log_func_id, builder.func);
        let call_inst = builder.ins().call(log_ref, &[one_minus_p]);
        builder.inst_results(call_inst)[0]
    } else {
        tracing::error!("Log function not available for BernoulliLogProb - using 0.0 fallback for log(1-p)");
        builder.ins().f64const(0.0)
    };
    let term2 = builder.ins().fmul(one_minus_x, log_one_minus_p);

    // Combine terms
    builder.ins().fadd(term1, term2)
}

/// Checks if an instruction is a distribution log PDF operation.
pub fn is_distribution_instruction(inst: &Instruction) -> bool {
    matches!(
        inst,
        Instruction::NormalLogPdf { .. }
            | Instruction::GammaLogPdf { .. }
            | Instruction::BetaLogPdf { .. }
            | Instruction::UniformLogPdf { .. }
            | Instruction::BernoulliLogProb { .. }
    )
}
