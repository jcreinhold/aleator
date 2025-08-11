//! Arithmetic operations for forward pass compilation.
//!
//! This module handles the basic arithmetic operations including:
//! - Add, Sub, Mul operations
//! - Safe division with zero-check and infinity handling
//! - Safe square root with negative input handling
//! - Negation operation

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::unreachable)] // Valid: caller ensures only arithmetic instructions are passed

use cranelift_codegen::ir::{InstBuilder, Value};
use cranelift_frontend::FunctionBuilder;
use fxhash::FxHashMap;

use crate::autodiff::compilation::ir::{Instruction, TypedReg};

/// Handles arithmetic instruction compilation.
pub fn compile_arithmetic_instruction(
    inst: &Instruction,
    builder: &mut FunctionBuilder,
    reg_values: &mut FxHashMap<u32, Value>,
) {
    match inst {
        Instruction::Add { dest, lhs, rhs } => {
            let lhs_val = reg_values[&lhs.reg()];
            let rhs_val = reg_values[&rhs.reg()];
            let result = builder.ins().fadd(lhs_val, rhs_val);
            reg_values.insert(dest.reg(), result);
        }

        Instruction::Sub { dest, lhs, rhs } => {
            let lhs_val = reg_values[&lhs.reg()];
            let rhs_val = reg_values[&rhs.reg()];
            let result = builder.ins().fsub(lhs_val, rhs_val);
            reg_values.insert(dest.reg(), result);
        }

        Instruction::Mul { dest, lhs, rhs } => {
            let lhs_val = reg_values[&lhs.reg()];
            let rhs_val = reg_values[&rhs.reg()];
            let result = builder.ins().fmul(lhs_val, rhs_val);
            reg_values.insert(dest.reg(), result);
        }

        Instruction::Div { dest, lhs, rhs } => {
            let result = compile_safe_division(builder, reg_values, lhs, rhs);
            reg_values.insert(dest.reg(), result);
        }

        Instruction::Sqrt { dest, operand } => {
            let result = compile_safe_sqrt(builder, reg_values, operand);
            reg_values.insert(dest.reg(), result);
        }

        Instruction::Neg { dest, operand } => {
            let operand_val = reg_values[&operand.reg()];
            let result = builder.ins().fneg(operand_val);
            reg_values.insert(dest.reg(), result);
        }

        _ => {
            // Should not reach here if called correctly
            unreachable!("Non-arithmetic instruction passed to arithmetic handler");
        }
    }
}

/// Compiles safe division with proper zero-checking and infinity handling.
fn compile_safe_division(
    builder: &mut FunctionBuilder,
    reg_values: &FxHashMap<u32, Value>,
    lhs: &TypedReg,
    rhs: &TypedReg,
) -> Value {
    let lhs_val = reg_values[&lhs.reg()];
    let rhs_val = reg_values[&rhs.reg()];

    // Use safe division to prevent crashes
    let zero = builder.ins().f64const(0.0);
    let is_zero = builder
        .ins()
        .fcmp(cranelift_codegen::ir::condcodes::FloatCC::Equal, rhs_val, zero);

    // Check numerator sign for infinity selection
    let is_lhs_positive = builder
        .ins()
        .fcmp(cranelift_codegen::ir::condcodes::FloatCC::GreaterThan, lhs_val, zero);
    let is_lhs_negative = builder
        .ins()
        .fcmp(cranelift_codegen::ir::condcodes::FloatCC::LessThan, lhs_val, zero);

    // Normal division
    let div_result = builder.ins().fdiv(lhs_val, rhs_val);

    // Select appropriate infinity or NaN for division by zero
    let pos_inf = builder.ins().f64const(f64::INFINITY);
    let neg_inf = builder.ins().f64const(f64::NEG_INFINITY);
    let nan = builder.ins().f64const(f64::NAN);

    let inf_result = builder.ins().select(is_lhs_positive, pos_inf, neg_inf);
    let zero_div_result = builder.ins().select(is_lhs_negative, inf_result, nan);

    // Final selection: use normal division if denominator is non-zero
    builder.ins().select(is_zero, zero_div_result, div_result)
}

/// Compiles safe square root with negative input handling.
fn compile_safe_sqrt(builder: &mut FunctionBuilder, reg_values: &FxHashMap<u32, Value>, operand: &TypedReg) -> Value {
    let operand_val = reg_values[&operand.reg()];

    // Use safe sqrt to prevent crashes on negative values
    let zero = builder.ins().f64const(0.0);
    let is_negative = builder
        .ins()
        .fcmp(cranelift_codegen::ir::condcodes::FloatCC::LessThan, operand_val, zero);

    // Normal sqrt
    let sqrt_result = builder.ins().sqrt(operand_val);

    // Return NaN for negative inputs
    let nan = builder.ins().f64const(f64::NAN);
    builder.ins().select(is_negative, nan, sqrt_result)
}

/// Checks if an instruction is an arithmetic operation.
pub fn is_arithmetic_instruction(inst: &Instruction) -> bool {
    matches!(
        inst,
        Instruction::Add { .. }
            | Instruction::Sub { .. }
            | Instruction::Mul { .. }
            | Instruction::Div { .. }
            | Instruction::Sqrt { .. }
            | Instruction::Neg { .. }
    )
}
