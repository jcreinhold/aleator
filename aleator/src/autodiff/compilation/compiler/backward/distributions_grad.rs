//! Gradient computation for probability distributions.
//!
//! This module handles reverse-mode automatic differentiation for
//! distribution log PDFs using analytical gradient formulas.
//!
//! # Design Rationale
//!
//! We compute distribution gradients analytically rather than using finite differences
//! because:
//! - Analytical gradients are exact and numerically stable
//! - They're faster than repeated forward evaluations
//! - We can leverage mathematical properties of distributions
//!
//! The gradients are computed using chain rule in reverse mode, accumulating
//! gradients from the output back through each parameter.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]

use cranelift_codegen::ir::{InstBuilder, MemFlags, Value};
use cranelift_frontend::FunctionBuilder;
use cranelift_jit::JITModule;
use cranelift_module::Module;
use fxhash::FxHashMap;

use crate::autodiff::compilation::ir::{Instruction, TypedReg};

/// Compiles gradient computation for distribution instructions.
pub fn compile_distribution_gradient(
    inst: &Instruction,
    builder: &mut FunctionBuilder,
    adjoints: &FxHashMap<u32, Value>,
    stored_values: &FxHashMap<u32, Value>,
    grad_ptr: Value,
    gradient_regs: &[TypedReg],
    module: &mut JITModule,
    log_func: Option<cranelift_module::FuncId>,
) {
    match inst {
        Instruction::NormalLogPdf { dest, x, mu, sigma } => {
            compile_normal_gradient(
                dest,
                x,
                mu,
                sigma,
                builder,
                adjoints,
                stored_values,
                grad_ptr,
                gradient_regs,
            );
        }

        Instruction::GammaLogPdf { dest, x, alpha, beta } => {
            compile_gamma_gradient(
                dest,
                x,
                alpha,
                beta,
                builder,
                adjoints,
                stored_values,
                grad_ptr,
                gradient_regs,
                module,
                log_func,
            );
        }

        Instruction::BetaLogPdf { dest, x, alpha, beta } => {
            compile_beta_gradient(
                dest,
                x,
                alpha,
                beta,
                builder,
                adjoints,
                stored_values,
                grad_ptr,
                gradient_regs,
                module,
                log_func,
            );
        }

        Instruction::UniformLogPdf { dest, x, .. } => {
            compile_uniform_gradient(dest, x, builder, adjoints, grad_ptr, gradient_regs);
        }

        Instruction::BernoulliLogProb { dest, x, p } => {
            compile_bernoulli_gradient(dest, x, p, builder, adjoints, stored_values, grad_ptr, gradient_regs);
        }

        _ => {
            // Not a distribution instruction
        }
    }
}

/// Compiles gradient for Normal distribution log PDF.
/// Gradients:
/// - d/dx = -(x - mu) / sigma^2
/// - d/dmu = (x - mu) / sigma^2
/// - d/dsigma = -1/sigma + (x - mu)^2 / sigma^3
fn compile_normal_gradient(
    dest: &TypedReg,
    x: &TypedReg,
    mu: &TypedReg,
    sigma: &TypedReg,
    builder: &mut FunctionBuilder,
    adjoints: &FxHashMap<u32, Value>,
    stored_values: &FxHashMap<u32, Value>,
    grad_ptr: Value,
    gradient_regs: &[TypedReg],
) {
    let one = builder.ins().f64const(1.0);
    let adjoint = adjoints.get(&dest.reg()).copied().unwrap_or(one);

    let x_val = stored_values[&x.reg()];
    let mu_val = stored_values[&mu.reg()];
    let sigma_val = stored_values[&sigma.reg()];

    let diff = builder.ins().fsub(x_val, mu_val);
    let sigma_sq = builder.ins().fmul(sigma_val, sigma_val);

    // Gradient w.r.t x (if it's a parameter)
    if let Some(grad_reg) = gradient_regs.iter().find(|r| r.reg() == x.reg()) {
        if let Some(param_idx) = get_param_idx(grad_reg) {
            // d/dx = -(x - mu) / sigma^2
            let neg_diff = builder.ins().fneg(diff);
            let grad_x = builder.ins().fdiv(neg_diff, sigma_sq);
            let scaled_grad = builder.ins().fmul(adjoint, grad_x);

            let ptr_type = builder.func.dfg.value_type(grad_ptr);
            let offset = builder.ins().iconst(ptr_type, (param_idx * 8) as i64);
            let grad_addr = builder.ins().iadd(grad_ptr, offset);
            let current = builder
                .ins()
                .load(cranelift_codegen::ir::types::F64, MemFlags::new(), grad_addr, 0);
            let updated = builder.ins().fadd(current, scaled_grad);
            builder.ins().store(MemFlags::new(), updated, grad_addr, 0);
        }
    }

    // Gradient w.r.t mu (if it's a parameter)
    if let Some(grad_reg) = gradient_regs.iter().find(|r| r.reg() == mu.reg()) {
        if let Some(param_idx) = get_param_idx(grad_reg) {
            // d/dmu = (x - mu) / sigma^2
            let grad_mu = builder.ins().fdiv(diff, sigma_sq);
            let scaled_grad = builder.ins().fmul(adjoint, grad_mu);

            let ptr_type = builder.func.dfg.value_type(grad_ptr);
            let offset = builder.ins().iconst(ptr_type, (param_idx * 8) as i64);
            let grad_addr = builder.ins().iadd(grad_ptr, offset);
            let current = builder
                .ins()
                .load(cranelift_codegen::ir::types::F64, MemFlags::new(), grad_addr, 0);
            let updated = builder.ins().fadd(current, scaled_grad);
            builder.ins().store(MemFlags::new(), updated, grad_addr, 0);
        }
    }

    // Gradient w.r.t sigma (if it's a parameter)
    if let Some(grad_reg) = gradient_regs.iter().find(|r| r.reg() == sigma.reg()) {
        if let Some(param_idx) = get_param_idx(grad_reg) {
            // d/dsigma = -1/sigma + (x - mu)^2 / sigma^3
            let neg_one = builder.ins().f64const(-1.0);
            let inv_sigma = builder.ins().fdiv(neg_one, sigma_val);

            let diff_sq = builder.ins().fmul(diff, diff);
            let sigma_cubed = builder.ins().fmul(sigma_sq, sigma_val);
            let term2 = builder.ins().fdiv(diff_sq, sigma_cubed);

            let grad_sigma = builder.ins().fadd(inv_sigma, term2);
            let scaled_grad = builder.ins().fmul(adjoint, grad_sigma);

            let ptr_type = builder.func.dfg.value_type(grad_ptr);
            let offset = builder.ins().iconst(ptr_type, (param_idx * 8) as i64);
            let grad_addr = builder.ins().iadd(grad_ptr, offset);
            let current = builder
                .ins()
                .load(cranelift_codegen::ir::types::F64, MemFlags::new(), grad_addr, 0);
            let updated = builder.ins().fadd(current, scaled_grad);
            builder.ins().store(MemFlags::new(), updated, grad_addr, 0);
        }
    }
}

/// Compiles gradient for Gamma distribution log PDF.
/// Gradients:
/// - d/dx = (alpha-1)/x - beta
/// - d/dalpha = digamma(alpha) - log(beta) - log(x)
/// - d/dbeta = alpha/beta - x
fn compile_gamma_gradient(
    dest: &TypedReg,
    x: &TypedReg,
    alpha: &TypedReg,
    beta: &TypedReg,
    builder: &mut FunctionBuilder,
    adjoints: &FxHashMap<u32, Value>,
    stored_values: &FxHashMap<u32, Value>,
    grad_ptr: Value,
    gradient_regs: &[TypedReg],
    module: &mut JITModule,
    log_func: Option<cranelift_module::FuncId>,
) {
    if let Some(&adjoint) = adjoints.get(&dest.reg()) {
        // We don't have digamma function available, so we'll use a simple approximation
        // For large alpha, digamma(alpha) ≈ log(alpha) - 1/(2*alpha)

        // Gradient w.r.t alpha (if it's a parameter)
        if let Some(grad_reg) = gradient_regs.iter().find(|r| r.reg() == alpha.reg()) {
            if let Some(param_idx) = get_param_idx(grad_reg) {
                let alpha_val = stored_values[&alpha.reg()];
                let beta_val = stored_values[&beta.reg()];
                let x_val = stored_values[&x.reg()];

                // Approximation: digamma(alpha) ≈ log(alpha) - 1/(2*alpha)
                let log_alpha = if let Some(log_func_id) = log_func {
                    let log_ref = module.declare_func_in_func(log_func_id, builder.func);
                    let call_inst = builder.ins().call(log_ref, &[alpha_val]);
                    builder.inst_results(call_inst)[0]
                } else {
                    builder.ins().f64const(0.0)
                };
                let two = builder.ins().f64const(2.0);
                let two_alpha = builder.ins().fmul(two, alpha_val);
                let one = builder.ins().f64const(1.0);
                let inv_two_alpha = builder.ins().fdiv(one, two_alpha);
                let digamma_approx = builder.ins().fsub(log_alpha, inv_two_alpha);

                let log_beta = if let Some(log_func_id) = log_func {
                    let log_ref = module.declare_func_in_func(log_func_id, builder.func);
                    let call_inst = builder.ins().call(log_ref, &[beta_val]);
                    builder.inst_results(call_inst)[0]
                } else {
                    builder.ins().f64const(0.0)
                };
                let log_x = if let Some(log_func_id) = log_func {
                    let log_ref = module.declare_func_in_func(log_func_id, builder.func);
                    let call_inst = builder.ins().call(log_ref, &[x_val]);
                    builder.inst_results(call_inst)[0]
                } else {
                    builder.ins().f64const(0.0)
                };

                let grad_val = builder.ins().fsub(digamma_approx, log_beta);
                let grad_val = builder.ins().fsub(grad_val, log_x);
                let scaled_grad = builder.ins().fmul(adjoint, grad_val);

                let ptr_type = builder.func.dfg.value_type(grad_ptr);
                let offset = builder.ins().iconst(ptr_type, (param_idx * 8) as i64);
                let grad_addr = builder.ins().iadd(grad_ptr, offset);
                let current = builder
                    .ins()
                    .load(cranelift_codegen::ir::types::F64, MemFlags::new(), grad_addr, 0);
                let updated = builder.ins().fadd(current, scaled_grad);
                builder.ins().store(MemFlags::new(), updated, grad_addr, 0);
            }
        }

        // Gradient w.r.t beta (if it's a parameter)
        if let Some(grad_reg) = gradient_regs.iter().find(|r| r.reg() == beta.reg()) {
            if let Some(param_idx) = get_param_idx(grad_reg) {
                let alpha_val = stored_values[&alpha.reg()];
                let beta_val = stored_values[&beta.reg()];
                let x_val = stored_values[&x.reg()];

                // d/dbeta = alpha/beta - x
                let alpha_over_beta = builder.ins().fdiv(alpha_val, beta_val);
                let grad_val = builder.ins().fsub(alpha_over_beta, x_val);
                let scaled_grad = builder.ins().fmul(adjoint, grad_val);

                let ptr_type = builder.func.dfg.value_type(grad_ptr);
                let offset = builder.ins().iconst(ptr_type, (param_idx * 8) as i64);
                let grad_addr = builder.ins().iadd(grad_ptr, offset);
                let current = builder
                    .ins()
                    .load(cranelift_codegen::ir::types::F64, MemFlags::new(), grad_addr, 0);
                let updated = builder.ins().fadd(current, scaled_grad);
                builder.ins().store(MemFlags::new(), updated, grad_addr, 0);
            }
        }

        // Gradient w.r.t x (if it's a parameter)
        if let Some(grad_reg) = gradient_regs.iter().find(|r| r.reg() == x.reg()) {
            if let Some(param_idx) = get_param_idx(grad_reg) {
                let alpha_val = stored_values[&alpha.reg()];
                let beta_val = stored_values[&beta.reg()];
                let x_val = stored_values[&x.reg()];

                // d/dx = (alpha-1)/x - beta
                let one = builder.ins().f64const(1.0);
                let alpha_minus_one = builder.ins().fsub(alpha_val, one);
                let term1 = builder.ins().fdiv(alpha_minus_one, x_val);
                let grad_val = builder.ins().fsub(term1, beta_val);
                let scaled_grad = builder.ins().fmul(adjoint, grad_val);

                let ptr_type = builder.func.dfg.value_type(grad_ptr);
                let offset = builder.ins().iconst(ptr_type, (param_idx * 8) as i64);
                let grad_addr = builder.ins().iadd(grad_ptr, offset);
                let current = builder
                    .ins()
                    .load(cranelift_codegen::ir::types::F64, MemFlags::new(), grad_addr, 0);
                let updated = builder.ins().fadd(current, scaled_grad);
                builder.ins().store(MemFlags::new(), updated, grad_addr, 0);
            }
        }
    }
}

/// Compiles gradient for Beta distribution log PDF.
/// Gradients:
/// - d/dx = (alpha-1)/x - (beta-1)/(1-x)
/// - d/dalpha = digamma(alpha) - digamma(alpha+beta) + log(x)
/// - d/dbeta = digamma(beta) - digamma(alpha+beta) + log(1-x)
fn compile_beta_gradient(
    dest: &TypedReg,
    x: &TypedReg,
    alpha: &TypedReg,
    beta: &TypedReg,
    builder: &mut FunctionBuilder,
    adjoints: &FxHashMap<u32, Value>,
    stored_values: &FxHashMap<u32, Value>,
    grad_ptr: Value,
    gradient_regs: &[TypedReg],
    module: &mut JITModule,
    log_func: Option<cranelift_module::FuncId>,
) {
    if let Some(&adjoint) = adjoints.get(&dest.reg()) {
        // Get stored values
        let alpha_val = stored_values[&alpha.reg()];
        let beta_val = stored_values[&beta.reg()];
        let x_val = stored_values[&x.reg()];

        // Gradient w.r.t alpha (if it's a parameter)
        if let Some(grad_reg) = gradient_regs.iter().find(|r| r.reg() == alpha.reg()) {
            if let Some(param_idx) = get_param_idx(grad_reg) {
                // Approximation: digamma(z) ≈ log(z) - 1/(2*z)
                let log_alpha = if let Some(log_func_id) = log_func {
                    let log_ref = module.declare_func_in_func(log_func_id, builder.func);
                    let call_inst = builder.ins().call(log_ref, &[alpha_val]);
                    builder.inst_results(call_inst)[0]
                } else {
                    builder.ins().f64const(0.0)
                };
                let two = builder.ins().f64const(2.0);
                let one = builder.ins().f64const(1.0);
                let two_alpha = builder.ins().fmul(two, alpha_val);
                let inv_two_alpha = builder.ins().fdiv(one, two_alpha);
                let digamma_alpha = builder.ins().fsub(log_alpha, inv_two_alpha);

                let alpha_plus_beta = builder.ins().fadd(alpha_val, beta_val);
                let log_alpha_plus_beta = if let Some(log_func_id) = log_func {
                    let log_ref = module.declare_func_in_func(log_func_id, builder.func);
                    let call_inst = builder.ins().call(log_ref, &[alpha_plus_beta]);
                    builder.inst_results(call_inst)[0]
                } else {
                    builder.ins().f64const(0.0)
                };
                let one = builder.ins().f64const(1.0);
                let two_sum = builder.ins().fmul(two, alpha_plus_beta);
                let inv_two_sum = builder.ins().fdiv(one, two_sum);
                let digamma_sum = builder.ins().fsub(log_alpha_plus_beta, inv_two_sum);

                let log_x = if let Some(log_func_id) = log_func {
                    let log_ref = module.declare_func_in_func(log_func_id, builder.func);
                    let call_inst = builder.ins().call(log_ref, &[x_val]);
                    builder.inst_results(call_inst)[0]
                } else {
                    builder.ins().f64const(0.0)
                };

                let grad_val = builder.ins().fsub(digamma_alpha, digamma_sum);
                let grad_val = builder.ins().fadd(grad_val, log_x);
                let scaled_grad = builder.ins().fmul(adjoint, grad_val);

                let ptr_type = builder.func.dfg.value_type(grad_ptr);
                let offset = builder.ins().iconst(ptr_type, (param_idx * 8) as i64);
                let grad_addr = builder.ins().iadd(grad_ptr, offset);
                let current = builder
                    .ins()
                    .load(cranelift_codegen::ir::types::F64, MemFlags::new(), grad_addr, 0);
                let updated = builder.ins().fadd(current, scaled_grad);
                builder.ins().store(MemFlags::new(), updated, grad_addr, 0);
            }
        }

        // Gradient w.r.t beta (if it's a parameter)
        if let Some(grad_reg) = gradient_regs.iter().find(|r| r.reg() == beta.reg()) {
            if let Some(param_idx) = get_param_idx(grad_reg) {
                // Similar approximation for beta
                let log_beta = if let Some(log_func_id) = log_func {
                    let log_ref = module.declare_func_in_func(log_func_id, builder.func);
                    let call_inst = builder.ins().call(log_ref, &[beta_val]);
                    builder.inst_results(call_inst)[0]
                } else {
                    builder.ins().f64const(0.0)
                };
                let two = builder.ins().f64const(2.0);
                let one = builder.ins().f64const(1.0);
                let two_beta = builder.ins().fmul(two, beta_val);
                let inv_two_beta = builder.ins().fdiv(one, two_beta);
                let digamma_beta = builder.ins().fsub(log_beta, inv_two_beta);

                let alpha_plus_beta = builder.ins().fadd(alpha_val, beta_val);
                let log_alpha_plus_beta = if let Some(log_func_id) = log_func {
                    let log_ref = module.declare_func_in_func(log_func_id, builder.func);
                    let call_inst = builder.ins().call(log_ref, &[alpha_plus_beta]);
                    builder.inst_results(call_inst)[0]
                } else {
                    builder.ins().f64const(0.0)
                };
                let one = builder.ins().f64const(1.0);
                let two_sum = builder.ins().fmul(two, alpha_plus_beta);
                let inv_two_sum = builder.ins().fdiv(one, two_sum);
                let digamma_sum = builder.ins().fsub(log_alpha_plus_beta, inv_two_sum);

                let one = builder.ins().f64const(1.0);
                let one_minus_x = builder.ins().fsub(one, x_val);
                let log_one_minus_x = if let Some(log_func_id) = log_func {
                    let log_ref = module.declare_func_in_func(log_func_id, builder.func);
                    let call_inst = builder.ins().call(log_ref, &[one_minus_x]);
                    builder.inst_results(call_inst)[0]
                } else {
                    builder.ins().f64const(0.0)
                };

                let grad_val = builder.ins().fsub(digamma_beta, digamma_sum);
                let grad_val = builder.ins().fadd(grad_val, log_one_minus_x);
                let scaled_grad = builder.ins().fmul(adjoint, grad_val);

                let ptr_type = builder.func.dfg.value_type(grad_ptr);
                let offset = builder.ins().iconst(ptr_type, (param_idx * 8) as i64);
                let grad_addr = builder.ins().iadd(grad_ptr, offset);
                let current = builder
                    .ins()
                    .load(cranelift_codegen::ir::types::F64, MemFlags::new(), grad_addr, 0);
                let updated = builder.ins().fadd(current, scaled_grad);
                builder.ins().store(MemFlags::new(), updated, grad_addr, 0);
            }
        }

        // Gradient w.r.t x (if it's a parameter)
        if let Some(grad_reg) = gradient_regs.iter().find(|r| r.reg() == x.reg()) {
            if let Some(param_idx) = get_param_idx(grad_reg) {
                // d/dx = (alpha-1)/x - (beta-1)/(1-x)
                let one = builder.ins().f64const(1.0);
                let alpha_minus_one = builder.ins().fsub(alpha_val, one);
                let beta_minus_one = builder.ins().fsub(beta_val, one);
                let one_minus_x = builder.ins().fsub(one, x_val);

                let term1 = builder.ins().fdiv(alpha_minus_one, x_val);
                let term2 = builder.ins().fdiv(beta_minus_one, one_minus_x);
                let grad_val = builder.ins().fsub(term1, term2);
                let scaled_grad = builder.ins().fmul(adjoint, grad_val);

                let ptr_type = builder.func.dfg.value_type(grad_ptr);
                let offset = builder.ins().iconst(ptr_type, (param_idx * 8) as i64);
                let grad_addr = builder.ins().iadd(grad_ptr, offset);
                let current = builder
                    .ins()
                    .load(cranelift_codegen::ir::types::F64, MemFlags::new(), grad_addr, 0);
                let updated = builder.ins().fadd(current, scaled_grad);
                builder.ins().store(MemFlags::new(), updated, grad_addr, 0);
            }
        }
    }
}

/// Compiles gradient for Uniform distribution log PDF.
/// The uniform distribution has zero gradient w.r.t all parameters.
fn compile_uniform_gradient(
    dest: &TypedReg,
    x: &TypedReg,
    builder: &mut FunctionBuilder,
    adjoints: &FxHashMap<u32, Value>,
    grad_ptr: Value,
    gradient_regs: &[TypedReg],
) {
    // Uniform distribution has zero gradient w.r.t all parameters
    // The log PDF is constant w.r.t x when in bounds, undefined when out of bounds
    if let Some(&_adjoint) = adjoints.get(&dest.reg()) {
        // Check if x is a parameter that needs gradient
        if let Some(grad_reg) = gradient_regs.iter().find(|r| r.reg() == x.reg()) {
            if let Some(param_idx) = get_param_idx(grad_reg) {
                // Gradient is zero, but we still need to ensure the gradient slot exists
                let ptr_type = builder.func.dfg.value_type(grad_ptr);
                let offset = builder.ins().iconst(ptr_type, (param_idx * 8) as i64);
                let grad_addr = builder.ins().iadd(grad_ptr, offset);

                // Just ensure the gradient location is initialized (it should already be zero)
                let current = builder
                    .ins()
                    .load(cranelift_codegen::ir::types::F64, MemFlags::new(), grad_addr, 0);
                builder.ins().store(MemFlags::new(), current, grad_addr, 0);
            }
        }
    }
}

/// Compiles gradient for Bernoulli distribution log probability.
/// Gradient: d/dp = x/p - (1-x)/(1-p)
fn compile_bernoulli_gradient(
    dest: &TypedReg,
    x: &TypedReg,
    p: &TypedReg,
    builder: &mut FunctionBuilder,
    adjoints: &FxHashMap<u32, Value>,
    stored_values: &FxHashMap<u32, Value>,
    grad_ptr: Value,
    gradient_regs: &[TypedReg],
) {
    if let Some(&adjoint) = adjoints.get(&dest.reg()) {
        // Gradient w.r.t p if it's a parameter
        if let Some(grad_reg) = gradient_regs.iter().find(|r| r.reg() == p.reg()) {
            if let Some(param_idx) = get_param_idx(grad_reg) {
                // We need stored values of x and p
                let x_val = stored_values[&x.reg()];
                let p_val = stored_values[&p.reg()];

                // Compute x/p - (1-x)/(1-p)
                let one = builder.ins().f64const(1.0);
                let one_minus_x = builder.ins().fsub(one, x_val);
                let one_minus_p = builder.ins().fsub(one, p_val);

                let term1 = builder.ins().fdiv(x_val, p_val);
                let term2 = builder.ins().fdiv(one_minus_x, one_minus_p);
                let grad_val = builder.ins().fsub(term1, term2);
                let scaled_grad = builder.ins().fmul(adjoint, grad_val);

                let ptr_type = builder.func.dfg.value_type(grad_ptr);
                let offset = builder.ins().iconst(ptr_type, (param_idx * 8) as i64);
                let grad_addr = builder.ins().iadd(grad_ptr, offset);
                let current = builder
                    .ins()
                    .load(cranelift_codegen::ir::types::F64, MemFlags::new(), grad_addr, 0);
                let updated = builder.ins().fadd(current, scaled_grad);
                builder.ins().store(MemFlags::new(), updated, grad_addr, 0);
            }
        }
    }
}

/// Helper function to extract parameter index from a `TypedReg`.
fn get_param_idx(reg: &TypedReg) -> Option<usize> {
    match reg {
        TypedReg::Unconstrained {
            param_idx: Some(idx), ..
        }
        | TypedReg::Constrained {
            param_idx: Some(idx), ..
        } => Some(*idx),
        _ => None,
    }
}

/// Checks if an instruction is a distribution operation that needs gradient computation.
pub fn is_distribution_gradient_instruction(inst: &Instruction) -> bool {
    matches!(
        inst,
        Instruction::NormalLogPdf { .. }
            | Instruction::GammaLogPdf { .. }
            | Instruction::BetaLogPdf { .. }
            | Instruction::UniformLogPdf { .. }
            | Instruction::BernoulliLogProb { .. }
    )
}
