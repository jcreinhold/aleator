//! Special operations for forward pass compilation.
//!
//! This module handles specialized mathematical operations including:
//! - Fused multiply-add (FMA) operations
//! - Numerically stable log-sum-exp computation
//! - Log Jacobian adjustments for various transforms
//! - Gradient accumulation (not used in forward pass)

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::unreachable)] // Valid: caller ensures only special instructions are passed

use cranelift_codegen::ir::{InstBuilder, Value};
use cranelift_frontend::FunctionBuilder;
use cranelift_jit::JITModule;
use cranelift_module::Module;
use fxhash::FxHashMap;

use crate::autodiff::compilation::ir::{Instruction, TypedReg};

/// Handles special operation instruction compilation.
pub fn compile_special_instruction(
    inst: &Instruction,
    builder: &mut FunctionBuilder,
    reg_values: &mut FxHashMap<u32, Value>,
    module: &mut JITModule,
    log_func: Option<cranelift_module::FuncId>,
    exp_func: Option<cranelift_module::FuncId>,
) {
    match inst {
        Instruction::Fma {
            dest,
            mul_lhs,
            mul_rhs,
            add_val,
        } => {
            let result = compile_fma(builder, reg_values, mul_lhs, mul_rhs, add_val);
            reg_values.insert(dest.reg(), result);
        }

        Instruction::LogSumExp { dest, operands } => {
            let result = compile_log_sum_exp(builder, reg_values, module, log_func, exp_func, operands);
            reg_values.insert(dest.reg(), result);
        }

        Instruction::LogJacobianAdjustment {
            dest,
            value,
            transform_type,
        } => {
            let result = compile_log_jacobian_adjustment(builder, reg_values, module, log_func, value, *transform_type);
            reg_values.insert(dest.reg(), result);
        }

        Instruction::AccumulateGradient { .. } => {
            // This is only used in the gradient function, not forward
        }

        _ => {
            // Should not reach here if called correctly
            unreachable!("Non-special instruction passed to special handler");
        }
    }
}

/// Compiles fused multiply-add operation.
fn compile_fma(
    builder: &mut FunctionBuilder,
    reg_values: &FxHashMap<u32, Value>,
    mul_lhs: &TypedReg,
    mul_rhs: &TypedReg,
    add_val: &TypedReg,
) -> Value {
    let lhs = reg_values[&mul_lhs.reg()];
    let rhs = reg_values[&mul_rhs.reg()];
    let add = reg_values[&add_val.reg()];
    builder.ins().fma(lhs, rhs, add)
}

/// Compiles numerically stable log-sum-exp computation.
fn compile_log_sum_exp(
    builder: &mut FunctionBuilder,
    reg_values: &FxHashMap<u32, Value>,
    module: &mut JITModule,
    log_func: Option<cranelift_module::FuncId>,
    exp_func: Option<cranelift_module::FuncId>,
    operands: &[TypedReg],
) -> Value {
    // Numerically stable log-sum-exp implementation
    // log(sum(exp(x_i))) = max_val + log(sum(exp(x_i - max_val)))
    if operands.is_empty() {
        // Empty log-sum-exp is -infinity
        builder.ins().f64const(f64::NEG_INFINITY)
    } else if operands.len() == 1 {
        // Single operand: log(exp(x)) = x
        reg_values[&operands[0].reg()]
    } else {
        // Multiple operands: use stable algorithm
        let operand_vals: Vec<_> = operands.iter().map(|r| reg_values[&r.reg()]).collect();

        // Find maximum value for numerical stability
        let mut max_val = operand_vals[0];
        for &val in &operand_vals[1..] {
            max_val = builder.ins().fmax(max_val, val);
        }

        // Compute sum of exp(x_i - max_val)
        let mut sum = builder.ins().f64const(0.0);
        for &val in &operand_vals {
            let shifted = builder.ins().fsub(val, max_val);
            let exp_shifted = if let Some(exp_func_id) = exp_func {
                let exp_ref = module.declare_func_in_func(exp_func_id, builder.func);
                let call_inst = builder.ins().call(exp_ref, &[shifted]);
                builder.inst_results(call_inst)[0]
            } else {
                tracing::error!("Exp function not available for LogSumExp instruction - using linear approximation");
                // Use 1 + x as linear approximation for small x
                let one = builder.ins().f64const(1.0);
                builder.ins().fadd(one, shifted)
            };
            sum = builder.ins().fadd(sum, exp_shifted);
        }

        // Compute log(sum) and add back max_val
        let log_sum = if let Some(log_func_id) = log_func {
            let log_ref = module.declare_func_in_func(log_func_id, builder.func);
            let call_inst = builder.ins().call(log_ref, &[sum]);
            builder.inst_results(call_inst)[0]
        } else {
            tracing::error!("Log function not available for LogSumExp instruction - using linear approximation");
            // Use x - 1 as linear approximation for small positive x
            let one = builder.ins().f64const(1.0);
            builder.ins().fsub(sum, one)
        };

        builder.ins().fadd(max_val, log_sum)
    }
}

/// Compiles log Jacobian adjustment computation for various transforms.
fn compile_log_jacobian_adjustment(
    builder: &mut FunctionBuilder,
    reg_values: &FxHashMap<u32, Value>,
    module: &mut JITModule,
    log_func: Option<cranelift_module::FuncId>,
    value: &TypedReg,
    transform_type: u8,
) -> Value {
    // Compute log|Jacobian| for various transforms
    let x = reg_values[&value.reg()];

    match transform_type {
        0 => builder.ins().f64const(0.0), // Identity
        1 => {
            // Log transform
            // log|J| = -log(x)
            if let Some(log_func_id) = log_func {
                let log_ref = module.declare_func_in_func(log_func_id, builder.func);
                let call_inst = builder.ins().call(log_ref, &[x]);
                let log_x = builder.inst_results(call_inst)[0];
                builder.ins().fneg(log_x)
            } else {
                builder.ins().f64const(0.0)
            }
        }
        2 => {
            // Exp transform
            // log|J| = x
            x
        }
        3 => {
            // Logit transform
            // log|J| = -log(x) - log(1-x)
            let one = builder.ins().f64const(1.0);
            let one_minus_x = builder.ins().fsub(one, x);

            if let Some(log_func_id) = log_func {
                let log_ref = module.declare_func_in_func(log_func_id, builder.func);

                let call1 = builder.ins().call(log_ref, &[x]);
                let log_x = builder.inst_results(call1)[0];
                let neg_log_x = builder.ins().fneg(log_x);

                let call2 = builder.ins().call(log_ref, &[one_minus_x]);
                let log_one_minus_x = builder.inst_results(call2)[0];
                let neg_log_one_minus_x = builder.ins().fneg(log_one_minus_x);

                builder.ins().fadd(neg_log_x, neg_log_one_minus_x)
            } else {
                builder.ins().f64const(0.0)
            }
        }
        _ => {
            tracing::warn!("Unknown transform type {}", transform_type);
            builder.ins().f64const(0.0)
        }
    }
}

/// Checks if an instruction is a special operation.
pub fn is_special_instruction(inst: &Instruction) -> bool {
    matches!(
        inst,
        Instruction::Fma { .. }
            | Instruction::LogSumExp { .. }
            | Instruction::LogJacobianAdjustment { .. }
            | Instruction::AccumulateGradient { .. }
    )
}
