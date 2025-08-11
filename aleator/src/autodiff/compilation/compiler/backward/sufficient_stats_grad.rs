//! Gradient computation for sufficient statistics.
//!
//! This module handles reverse-mode automatic differentiation for
//! sufficient statistics used in batch gradient computation.
//!
//! # Design Rationale
//!
//! Sufficient statistics optimization is crucial for performance because:
//! - It replaces O(n) distribution evaluations with O(1) sufficient stat computation
//! - Common in hierarchical models where the same distribution appears many times
//! - Allows vectorization opportunities that individual calls cannot exploit
//!
//! We compute gradients w.r.t. the distribution parameters, not the data,
//! since the data is typically observed (fixed) in inference problems.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]

use cranelift_codegen::ir::{InstBuilder, MemFlags, Value};
use cranelift_frontend::FunctionBuilder;
use cranelift_jit::JITModule;
use cranelift_module::Module;
use fxhash::FxHashMap;

use crate::autodiff::compilation::ir::{Instruction, TypedReg};

/// Compiles gradient computation for sufficient statistics instructions.
pub fn compile_sufficient_stats_gradient(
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
        Instruction::NormalSufficientStats {
            dest,
            sum,
            sum_sq,
            count,
            mu,
            sigma,
        } => {
            compile_normal_sufficient_stats_gradient(
                dest,
                *sum,
                *sum_sq,
                *count,
                mu,
                sigma,
                builder,
                adjoints,
                stored_values,
                grad_ptr,
                gradient_regs,
            );
        }

        Instruction::BernoulliSufficientStats {
            dest,
            successes,
            count,
            p,
        } => {
            compile_bernoulli_sufficient_stats_gradient(
                dest,
                *successes,
                *count,
                p,
                builder,
                adjoints,
                stored_values,
                grad_ptr,
                gradient_regs,
            );
        }

        Instruction::GammaSufficientStats {
            dest,
            sum,
            sum_log,
            count,
            alpha,
            beta,
        } => {
            compile_gamma_sufficient_stats_gradient(
                dest,
                *sum,
                *sum_log,
                *count,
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

        _ => {
            // Not a sufficient stats instruction
        }
    }
}

/// Compiles gradient for Normal sufficient statistics.
/// log p(x|μ,σ) = -n/2 * log(2π) - n * log(σ) - 1/(2σ²) * Σ(x - μ)²
/// Gradients:
/// - ∂/∂μ = (Σx - nμ) / σ²
/// - ∂/∂σ = -n/σ + Σ(x - μ)² / σ³
fn compile_normal_sufficient_stats_gradient(
    dest: &TypedReg,
    sum: f64,
    sum_sq: f64,
    count: usize,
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

    // Use the constant values passed in
    let count_val = builder.ins().f64const(count as f64);
    let sum_val = builder.ins().f64const(sum);
    let sum_sq_val = builder.ins().f64const(sum_sq);
    let mu_val = stored_values[&mu.reg()];
    let sigma_val = stored_values[&sigma.reg()];

    // Gradient w.r.t mu (if it's a parameter)
    if let Some(grad_reg) = gradient_regs.iter().find(|r| r.reg() == mu.reg()) {
        if let Some(param_idx) = get_param_idx(grad_reg) {
            // ∂/∂μ = (Σx - nμ) / σ²
            let n_mu = builder.ins().fmul(count_val, mu_val);
            let sum_minus_n_mu = builder.ins().fsub(sum_val, n_mu);
            let sigma_sq = builder.ins().fmul(sigma_val, sigma_val);
            let grad_val = builder.ins().fdiv(sum_minus_n_mu, sigma_sq);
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

    // Gradient w.r.t sigma (if it's a parameter)
    if let Some(grad_reg) = gradient_regs.iter().find(|r| r.reg() == sigma.reg()) {
        if let Some(param_idx) = get_param_idx(grad_reg) {
            // ∂/∂σ = -n/σ + Σ(x - μ)² / σ³
            // Σ(x - μ)² = Σx² - 2μΣx + nμ²
            let two = builder.ins().f64const(2.0);
            let two_mu = builder.ins().fmul(two, mu_val);
            let two_mu_sum = builder.ins().fmul(two_mu, sum_val);
            let mu_sq = builder.ins().fmul(mu_val, mu_val);
            let n_mu_sq = builder.ins().fmul(count_val, mu_sq);

            let sum_diff_sq = builder.ins().fsub(sum_sq_val, two_mu_sum);
            let sum_diff_sq = builder.ins().fadd(sum_diff_sq, n_mu_sq);

            let sigma_sq = builder.ins().fmul(sigma_val, sigma_val);
            let sigma_cubed = builder.ins().fmul(sigma_sq, sigma_val);

            let neg_n = builder.ins().fneg(count_val);
            let term1 = builder.ins().fdiv(neg_n, sigma_val);
            let term2 = builder.ins().fdiv(sum_diff_sq, sigma_cubed);

            let grad_val = builder.ins().fadd(term1, term2);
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

/// Compiles gradient for Bernoulli sufficient statistics.
/// log p(x|p) = k * log(p) + (n-k) * log(1-p)
/// Gradient: ∂/∂p = k/p - (n-k)/(1-p)
fn compile_bernoulli_sufficient_stats_gradient(
    dest: &TypedReg,
    successes: usize,
    count: usize,
    p: &TypedReg,
    builder: &mut FunctionBuilder,
    adjoints: &FxHashMap<u32, Value>,
    stored_values: &FxHashMap<u32, Value>,
    grad_ptr: Value,
    gradient_regs: &[TypedReg],
) {
    let one = builder.ins().f64const(1.0);
    let adjoint = adjoints.get(&dest.reg()).copied().unwrap_or(one);

    // Get stored CONSTRAINED value for computation
    let p_val = stored_values[&p.reg()];

    // Gradient w.r.t p (if it's a parameter)
    if let Some(grad_reg) = gradient_regs.iter().find(|r| r.reg() == p.reg()) {
        if let Some(param_idx) = get_param_idx(grad_reg) {
            let k_val = builder.ins().f64const(successes as f64);
            let n_val = builder.ins().f64const(count as f64);

            // ∂/∂p = k/p - (n-k)/(1-p)
            let n_minus_k = builder.ins().fsub(n_val, k_val);
            let one_minus_p = builder.ins().fsub(one, p_val);

            let term1 = builder.ins().fdiv(k_val, p_val);
            let term2 = builder.ins().fdiv(n_minus_k, one_minus_p);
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

/// Compiles gradient for Gamma sufficient statistics.
/// log p(x|α,β) = n*α*log(β) - n*log(Γ(α)) + (α-1)*Σlog(x) - β*Σx
/// Gradients:
/// - ∂/∂α = n*log(β) - n*ψ(α) + Σlog(x)
/// - ∂/∂β = n*α/β - Σx
fn compile_gamma_sufficient_stats_gradient(
    dest: &TypedReg,
    sum: f64,
    sum_log: f64,
    count: usize,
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
    let one = builder.ins().f64const(1.0);
    let adjoint = adjoints.get(&dest.reg()).copied().unwrap_or(one);

    // Use the constant values passed in
    let n_val = builder.ins().f64const(count as f64);
    let sum_val = builder.ins().f64const(sum);
    let sum_log_val = builder.ins().f64const(sum_log);
    let alpha_val = stored_values[&alpha.reg()];
    let beta_val = stored_values[&beta.reg()];

    // Gradient w.r.t alpha (if it's a parameter)
    if let Some(grad_reg) = gradient_regs.iter().find(|r| r.reg() == alpha.reg()) {
        if let Some(param_idx) = get_param_idx(grad_reg) {
            // ∂/∂α = n*log(β) - n*ψ(α) + Σlog(x)
            // Approximation: ψ(α) ≈ log(α) - 1/(2α)

            // n * log(β)
            let log_beta = if let Some(log_func_id) = log_func {
                let log_ref = module.declare_func_in_func(log_func_id, builder.func);
                let call_inst = builder.ins().call(log_ref, &[beta_val]);
                builder.inst_results(call_inst)[0]
            } else {
                builder.ins().f64const(0.0)
            };
            let n_log_beta = builder.ins().fmul(n_val, log_beta);

            // n * ψ(α) approximation
            let log_alpha = if let Some(log_func_id) = log_func {
                let log_ref = module.declare_func_in_func(log_func_id, builder.func);
                let call_inst = builder.ins().call(log_ref, &[alpha_val]);
                builder.inst_results(call_inst)[0]
            } else {
                builder.ins().f64const(0.0)
            };
            let two = builder.ins().f64const(2.0);
            let two_alpha = builder.ins().fmul(two, alpha_val);
            let inv_two_alpha = builder.ins().fdiv(one, two_alpha);
            let digamma_approx = builder.ins().fsub(log_alpha, inv_two_alpha);
            let n_digamma = builder.ins().fmul(n_val, digamma_approx);

            let grad_val = builder.ins().fsub(n_log_beta, n_digamma);
            let grad_val = builder.ins().fadd(grad_val, sum_log_val);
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
            // ∂/∂β = n*α/β - Σx
            let n_alpha = builder.ins().fmul(n_val, alpha_val);
            let n_alpha_over_beta = builder.ins().fdiv(n_alpha, beta_val);
            let grad_val = builder.ins().fsub(n_alpha_over_beta, sum_val);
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

/// Checks if an instruction is a sufficient stats operation that needs gradient computation.
pub fn is_sufficient_stats_gradient_instruction(inst: &Instruction) -> bool {
    matches!(
        inst,
        Instruction::NormalSufficientStats { .. }
            | Instruction::BernoulliSufficientStats { .. }
            | Instruction::GammaSufficientStats { .. }
    )
}
