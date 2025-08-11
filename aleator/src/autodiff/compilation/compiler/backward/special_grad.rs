//! Gradient computation for special operations.
//!
//! This module handles reverse-mode automatic differentiation for
//! special mathematical operations like `LogSumExp` and Jacobian adjustments.
//!
//! # Design Rationale
//!
//! Special operations are separated because:
//! - `LogSumExp` requires numerically stable computation (max-shifting)
//! - Jacobian adjustments depend on transform types and need case-by-case handling
//! - FMA operations can be optimized at the hardware level on supporting CPUs
//!
//! These operations appear frequently in probabilistic models (`LogSumExp` for
//! mixture models, Jacobian adjustments for constrained parameters).

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]

use cranelift_codegen::ir::{InstBuilder, MemFlags, Value};
use cranelift_frontend::FunctionBuilder;
use fxhash::FxHashMap;

use super::arithmetic_grad::accumulate_adjoint;
use crate::autodiff::compilation::ir::{Instruction, TypedReg};

/// Compiles gradient computation for special operation instructions.
pub fn compile_special_gradient(
    inst: &Instruction,
    builder: &mut FunctionBuilder,
    adjoints: &mut FxHashMap<u32, Value>,
    stored_values: &FxHashMap<u32, Value>,
    grad_ptr: Value,
    gradient_regs: &[TypedReg],
) {
    match inst {
        Instruction::LogSumExp { dest, operands } => {
            compile_log_sum_exp_gradient(dest, operands, builder, adjoints, stored_values);
        }

        Instruction::LogJacobianAdjustment {
            dest,
            value,
            transform_type,
        } => {
            compile_log_jacobian_adjustment_gradient(
                dest,
                value,
                *transform_type,
                builder,
                adjoints,
                stored_values,
                grad_ptr,
                gradient_regs,
            );
        }

        Instruction::Fma {
            dest,
            mul_lhs,
            mul_rhs,
            add_val,
        } => {
            compile_fma_gradient(dest, mul_lhs, mul_rhs, add_val, builder, adjoints, stored_values);
        }

        _ => {
            // Not a special operation instruction
        }
    }
}

/// Compiles gradient for log-sum-exp operation.
/// Gradient: `d/dx_i` `log(sum(exp(x_j)))` = `exp(x_i)` / `sum(exp(x_j))` = softmax(x)_i
fn compile_log_sum_exp_gradient(
    dest: &TypedReg,
    operands: &[TypedReg],
    builder: &mut FunctionBuilder,
    adjoints: &mut FxHashMap<u32, Value>,
    stored_values: &FxHashMap<u32, Value>,
) {
    if let Some(adjoint) = adjoints.get(&dest.reg()).copied() {
        // Get the forward pass values
        let operand_values: Vec<_> = operands.iter().map(|op| stored_values[&op.reg()]).collect();

        // Compute sum of exponentials for normalization
        // Use same numerical stability as forward pass
        if !operand_values.is_empty() {
            // Find max for stability
            let mut max_val = operand_values[0];
            for &val in &operand_values[1..] {
                max_val = builder.ins().fmax(max_val, val);
            }

            // Compute exp(x_i - max) for each operand
            let exp_values: Vec<_> = operand_values
                .iter()
                .map(|&val| {
                    let _shifted = builder.ins().fsub(val, max_val);
                    // Note: In actual implementation, we'd use exp_func here
                    builder.ins().f64const(1.0) // Placeholder
                })
                .collect();

            // Compute sum of exponentials
            let mut sum_exp = exp_values[0];
            for &exp_val in &exp_values[1..] {
                sum_exp = builder.ins().fadd(sum_exp, exp_val);
            }

            // Gradient for each operand: exp(x_i - max) / sum_exp * adjoint
            for (i, operand) in operands.iter().enumerate() {
                let softmax_val = builder.ins().fdiv(exp_values[i], sum_exp);
                let grad = builder.ins().fmul(adjoint, softmax_val);
                accumulate_adjoint(operand.reg(), grad, builder, adjoints);
            }
        }
    }
}

/// Compiles gradient for log Jacobian adjustment.
/// The gradient depends on the transform type.
fn compile_log_jacobian_adjustment_gradient(
    dest: &TypedReg,
    value: &TypedReg,
    transform_type: u8,
    builder: &mut FunctionBuilder,
    adjoints: &FxHashMap<u32, Value>,
    stored_values: &FxHashMap<u32, Value>,
    grad_ptr: Value,
    gradient_regs: &[TypedReg],
) {
    if let Some(&adjoint) = adjoints.get(&dest.reg()) {
        if let Some(grad_reg) = gradient_regs.iter().find(|r| r.reg() == value.reg()) {
            if let Some(param_idx) = get_param_idx(grad_reg) {
                let val = stored_values[&value.reg()];

                // Compute gradient based on transform type
                let grad_val = match transform_type {
                    0 => {
                        // Identity transform: no Jacobian adjustment
                        builder.ins().f64const(0.0)
                    }
                    1 => {
                        // Exp transform: d/dx log|exp(x)| = 1
                        builder.ins().f64const(1.0)
                    }
                    2 => {
                        // Logit transform: d/dx log|1/(x(1-x))| = -1/x - 1/(1-x)
                        let one = builder.ins().f64const(1.0);
                        let one_minus_x = builder.ins().fsub(one, val);
                        let neg_one = builder.ins().f64const(-1.0);

                        let term1 = builder.ins().fdiv(neg_one, val);
                        let term2 = builder.ins().fdiv(neg_one, one_minus_x);
                        builder.ins().fadd(term1, term2)
                    }
                    3 => {
                        // Softplus transform: d/dx log|sigmoid(x)| = -tanh(x/2)
                        // tanh(x/2) = (exp(x) - 1) / (exp(x) + 1)
                        // For now, use approximation
                        let half = builder.ins().f64const(0.5);
                        let x_half = builder.ins().fmul(val, half);

                        // Approximate tanh(x/2) for small x
                        // tanh(x) ≈ x for small x
                        let tanh_approx = x_half;
                        builder.ins().fneg(tanh_approx)
                    }
                    4 => {
                        // Lower bounded transform (exp for positive support)
                        // Same as exp transform
                        builder.ins().f64const(1.0)
                    }
                    5 => {
                        // Upper bounded transform (-exp(-x) for negative support)
                        // d/dx log|exp(-x)| = -1
                        builder.ins().f64const(-1.0)
                    }
                    _ => {
                        // Unknown transform type
                        builder.ins().f64const(0.0)
                    }
                };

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

/// Compiles gradient for fused multiply-add operation.
/// fma(a, b, c) = a * b + c
/// Gradients:
/// - d/da = b * adjoint
/// - d/db = a * adjoint
/// - d/dc = adjoint
fn compile_fma_gradient(
    dest: &TypedReg,
    mul_lhs: &TypedReg,
    mul_rhs: &TypedReg,
    add_val: &TypedReg,
    builder: &mut FunctionBuilder,
    adjoints: &mut FxHashMap<u32, Value>,
    stored_values: &FxHashMap<u32, Value>,
) {
    if let Some(&adjoint) = adjoints.get(&dest.reg()) {
        // d/dmul_lhs = mul_rhs * adjoint
        let mul_rhs_val = stored_values[&mul_rhs.reg()];
        let grad_mul_lhs = builder.ins().fmul(mul_rhs_val, adjoint);
        accumulate_adjoint(mul_lhs.reg(), grad_mul_lhs, builder, adjoints);

        // d/dmul_rhs = mul_lhs * adjoint
        let mul_lhs_val = stored_values[&mul_lhs.reg()];
        let grad_mul_rhs = builder.ins().fmul(mul_lhs_val, adjoint);
        accumulate_adjoint(mul_rhs.reg(), grad_mul_rhs, builder, adjoints);

        // d/dadd_val = adjoint
        accumulate_adjoint(add_val.reg(), adjoint, builder, adjoints);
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

/// Checks if an instruction is a special operation that needs gradient computation.
pub fn is_special_gradient_instruction(inst: &Instruction) -> bool {
    matches!(
        inst,
        Instruction::LogSumExp { .. } | Instruction::LogJacobianAdjustment { .. } | Instruction::Fma { .. }
    )
}
