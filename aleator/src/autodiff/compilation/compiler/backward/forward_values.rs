//! Forward value computation for gradient calculation.
//!
//! This module handles computing and storing intermediate values during
//! the forward pass that are needed for gradient computation.
//!
//! # Design Rationale
//!
//! We compute and store forward values before the backward pass because:
//! - Many gradient computations need intermediate values (e.g., Mul needs both operands)
//! - Recomputing during backward pass would double the computational cost
//! - Memory overhead is acceptable for the models we target (typically <1000 parameters)
//!
//! This is a classic time-memory tradeoff in automatic differentiation.
//! We chose memory efficiency over recomputation because modern systems have
//! ample RAM but CPU cycles are precious in MCMC sampling.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]

use cranelift_codegen::ir::Value;
use cranelift_frontend::FunctionBuilder;
use cranelift_jit::JITModule;
use fxhash::FxHashMap;

use crate::autodiff::compilation::compiler::forward::{
    compile_arithmetic_instruction, compile_distribution_instruction, compile_function_instruction,
    compile_memory_instruction, compile_special_instruction, compile_sufficient_stats_instruction,
    is_arithmetic_instruction, is_distribution_instruction, is_function_instruction, is_memory_instruction,
    is_special_instruction, is_sufficient_stats_instruction,
};
use crate::autodiff::compilation::ir::{Instruction, TypedReg};

/// Computes forward values for an instruction and stores them for gradient computation.
///
/// This function reuses the forward pass compilation logic but also stores
/// intermediate values that will be needed during the backward pass.
pub fn compute_and_store_forward_values(
    inst: &Instruction,
    builder: &mut FunctionBuilder,
    reg_values: &mut FxHashMap<u32, Value>,
    stored_values: &mut FxHashMap<u32, Value>,
    log_prob_accum: &mut Value,
    params_ptr: Value,
    memory_ptr: Value,
    module: &mut JITModule,
    log_func: Option<cranelift_module::FuncId>,
    exp_func: Option<cranelift_module::FuncId>,
) {
    // First compute the forward values using existing logic
    if is_memory_instruction(inst) {
        compile_memory_instruction(inst, builder, reg_values, params_ptr, memory_ptr);
    } else if is_arithmetic_instruction(inst) {
        compile_arithmetic_instruction(inst, builder, reg_values);
    } else if is_function_instruction(inst) {
        compile_function_instruction(inst, builder, reg_values, module, log_func, exp_func);
    } else if is_distribution_instruction(inst) {
        *log_prob_accum =
            compile_distribution_instruction(inst, builder, reg_values, *log_prob_accum, module, log_func);
    } else if is_sufficient_stats_instruction(inst) {
        *log_prob_accum =
            compile_sufficient_stats_instruction(inst, builder, reg_values, *log_prob_accum, module, log_func);
    } else if is_special_instruction(inst) {
        compile_special_instruction(inst, builder, reg_values, module, log_func, exp_func);
    }

    // Store values that we'll need for gradients
    store_values_for_gradient(inst, reg_values, stored_values);
}

/// Stores intermediate values needed for gradient computation.
fn store_values_for_gradient(
    inst: &Instruction,
    reg_values: &FxHashMap<u32, Value>,
    stored_values: &mut FxHashMap<u32, Value>,
) {
    match inst {
        // Store result and operands for arithmetic operations
        Instruction::Add { dest, lhs, rhs }
        | Instruction::Sub { dest, lhs, rhs }
        | Instruction::Mul { dest, lhs, rhs }
        | Instruction::Div { dest, lhs, rhs } => {
            if let Some(&val) = reg_values.get(&dest.reg()) {
                stored_values.insert(dest.reg(), val);
            }
            if let Some(&val) = reg_values.get(&lhs.reg()) {
                stored_values.insert(lhs.reg(), val);
            }
            if let Some(&val) = reg_values.get(&rhs.reg()) {
                stored_values.insert(rhs.reg(), val);
            }
        }

        // Store result and operand for unary operations
        Instruction::Neg { dest, operand }
        | Instruction::Sqrt { dest, operand }
        | Instruction::Log { dest, operand }
        | Instruction::Exp { dest, operand }
        | Instruction::Logit { dest, operand }
        | Instruction::Sigmoid { dest, operand }
        | Instruction::Softplus { dest, operand } => {
            if let Some(&val) = reg_values.get(&dest.reg()) {
                stored_values.insert(dest.reg(), val);
            }
            if let Some(&val) = reg_values.get(&operand.reg()) {
                stored_values.insert(operand.reg(), val);
            }
        }

        // Store parameters for distribution operations
        Instruction::NormalLogPdf { dest, x, mu, sigma } => {
            store_reg_value(dest, reg_values, stored_values);
            store_reg_value(x, reg_values, stored_values);
            store_reg_value(mu, reg_values, stored_values);
            store_reg_value(sigma, reg_values, stored_values);
        }

        Instruction::GammaLogPdf { dest, x, alpha, beta } | Instruction::BetaLogPdf { dest, x, alpha, beta } => {
            store_reg_value(dest, reg_values, stored_values);
            store_reg_value(x, reg_values, stored_values);
            store_reg_value(alpha, reg_values, stored_values);
            store_reg_value(beta, reg_values, stored_values);
        }

        Instruction::UniformLogPdf { dest, x, min, max } => {
            store_reg_value(dest, reg_values, stored_values);
            store_reg_value(x, reg_values, stored_values);
            store_reg_value(min, reg_values, stored_values);
            store_reg_value(max, reg_values, stored_values);
        }

        Instruction::BernoulliLogProb { dest, x, p } => {
            store_reg_value(dest, reg_values, stored_values);
            store_reg_value(x, reg_values, stored_values);
            store_reg_value(p, reg_values, stored_values);
        }

        // Store parameters for sufficient stats operations
        Instruction::NormalSufficientStats { dest, mu, sigma, .. } => {
            store_reg_value(dest, reg_values, stored_values);
            store_reg_value(mu, reg_values, stored_values);
            store_reg_value(sigma, reg_values, stored_values);
        }

        Instruction::BernoulliSufficientStats { dest, p, .. } => {
            store_reg_value(dest, reg_values, stored_values);
            store_reg_value(p, reg_values, stored_values);
        }

        Instruction::GammaSufficientStats { dest, alpha, beta, .. } => {
            store_reg_value(dest, reg_values, stored_values);
            store_reg_value(alpha, reg_values, stored_values);
            store_reg_value(beta, reg_values, stored_values);
        }

        // Store values for special operations
        Instruction::LogSumExp { dest, operands } => {
            if let Some(&val) = reg_values.get(&dest.reg()) {
                stored_values.insert(dest.reg(), val);
            }
            for op in operands {
                store_reg_value(op, reg_values, stored_values);
            }
        }

        Instruction::Fma {
            dest,
            mul_lhs,
            mul_rhs,
            add_val,
        } => {
            store_reg_value(dest, reg_values, stored_values);
            store_reg_value(mul_lhs, reg_values, stored_values);
            store_reg_value(mul_rhs, reg_values, stored_values);
            store_reg_value(add_val, reg_values, stored_values);
        }

        Instruction::LogJacobianAdjustment { dest, value, .. } => {
            store_reg_value(dest, reg_values, stored_values);
            store_reg_value(value, reg_values, stored_values);
        }

        // Memory operations
        Instruction::LoadParam { dest, .. } | Instruction::LoadConst { dest, .. } | Instruction::Load { dest, .. } => {
            if let Some(&val) = reg_values.get(&dest.reg()) {
                stored_values.insert(dest.reg(), val);
            }
        }

        _ => {
            // Other instructions don't need stored values
        }
    }
}

/// Helper to store a register value.
fn store_reg_value(reg: &TypedReg, reg_values: &FxHashMap<u32, Value>, stored_values: &mut FxHashMap<u32, Value>) {
    if let Some(&val) = reg_values.get(&reg.reg()) {
        stored_values.insert(reg.reg(), val);
    }
}
