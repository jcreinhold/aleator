//! Gradient computation for arithmetic operations.
//!
//! This module handles reverse-mode automatic differentiation for
//! basic arithmetic operations using the chain rule.
//!
//! # Design Rationale
//!
//! We separate arithmetic gradients from other operations because:
//! - Arithmetic gradients have simple, well-defined derivatives
//! - They're the most common operations requiring fast gradient computation
//! - Separating them allows targeted optimization (e.g., fusing multiply-adds)
//!
//! Each operation applies the chain rule: ∂L/∂x = ∂L/∂y * ∂y/∂x
//! where L is the loss, y is the output, and x is an input.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]

use cranelift_codegen::ir::{InstBuilder, Value};
use cranelift_frontend::FunctionBuilder;
use fxhash::FxHashMap;

use crate::autodiff::compilation::ir::{Instruction, TypedReg};

/// Compiles gradient computation for arithmetic instructions.
pub fn compile_arithmetic_gradient(
    inst: &Instruction,
    builder: &mut FunctionBuilder,
    adjoints: &mut FxHashMap<u32, Value>,
    stored_values: &FxHashMap<u32, Value>,
) {
    match inst {
        Instruction::Add { dest, lhs, rhs } => {
            compile_add_gradient(dest, lhs, rhs, builder, adjoints);
        }

        Instruction::Sub { dest, lhs, rhs } => {
            compile_sub_gradient(dest, lhs, rhs, builder, adjoints);
        }

        Instruction::Mul { dest, lhs, rhs } => {
            compile_mul_gradient(dest, lhs, rhs, builder, adjoints, stored_values);
        }

        Instruction::Div { dest, lhs, rhs } => {
            compile_div_gradient(dest, lhs, rhs, builder, adjoints, stored_values);
        }

        Instruction::Neg { dest, operand } => {
            compile_neg_gradient(dest, operand, builder, adjoints);
        }

        Instruction::Sqrt { dest, operand } => {
            compile_sqrt_gradient(dest, operand, builder, adjoints, stored_values);
        }

        _ => {
            // Not an arithmetic instruction
        }
    }
}

/// Compiles gradient for addition: d/dlhs = adjoint, d/drhs = adjoint
fn compile_add_gradient(
    dest: &TypedReg,
    lhs: &TypedReg,
    rhs: &TypedReg,
    builder: &mut FunctionBuilder,
    adjoints: &mut FxHashMap<u32, Value>,
) {
    if let Some(&adjoint) = adjoints.get(&dest.reg()) {
        // d/dlhs = adjoint
        // d/drhs = adjoint
        accumulate_adjoint(lhs.reg(), adjoint, builder, adjoints);
        accumulate_adjoint(rhs.reg(), adjoint, builder, adjoints);
    }
}

/// Compiles gradient for subtraction: d/dlhs = adjoint, d/drhs = -adjoint
fn compile_sub_gradient(
    dest: &TypedReg,
    lhs: &TypedReg,
    rhs: &TypedReg,
    builder: &mut FunctionBuilder,
    adjoints: &mut FxHashMap<u32, Value>,
) {
    if let Some(&adjoint) = adjoints.get(&dest.reg()) {
        // d/dlhs = adjoint
        // d/drhs = -adjoint
        let neg_adjoint = builder.ins().fneg(adjoint);

        accumulate_adjoint(lhs.reg(), adjoint, builder, adjoints);
        accumulate_adjoint(rhs.reg(), neg_adjoint, builder, adjoints);
    }
}

/// Compiles gradient for multiplication: d/dlhs = rhs * adjoint, d/drhs = lhs * adjoint
fn compile_mul_gradient(
    dest: &TypedReg,
    lhs: &TypedReg,
    rhs: &TypedReg,
    builder: &mut FunctionBuilder,
    adjoints: &mut FxHashMap<u32, Value>,
    stored_values: &FxHashMap<u32, Value>,
) {
    if let Some(&adjoint) = adjoints.get(&dest.reg()) {
        // d/dlhs = rhs * adjoint
        // d/drhs = lhs * adjoint
        let lhs_val = stored_values[&lhs.reg()];
        let rhs_val = stored_values[&rhs.reg()];

        let dlhs = builder.ins().fmul(rhs_val, adjoint);
        let drhs = builder.ins().fmul(lhs_val, adjoint);

        accumulate_adjoint(lhs.reg(), dlhs, builder, adjoints);
        accumulate_adjoint(rhs.reg(), drhs, builder, adjoints);
    }
}

/// Compiles gradient for division: d/dlhs = adjoint/rhs, d/drhs = -adjoint*lhs/rhs²
fn compile_div_gradient(
    dest: &TypedReg,
    lhs: &TypedReg,
    rhs: &TypedReg,
    builder: &mut FunctionBuilder,
    adjoints: &mut FxHashMap<u32, Value>,
    stored_values: &FxHashMap<u32, Value>,
) {
    if let Some(&adjoint) = adjoints.get(&dest.reg()) {
        // d/dlhs = adjoint / rhs
        // d/drhs = -adjoint * lhs / rhs^2
        let rhs_val = stored_values[&rhs.reg()];
        let lhs_val = stored_values[&lhs.reg()];

        let dlhs = builder.ins().fdiv(adjoint, rhs_val);

        let neg_adjoint = builder.ins().fneg(adjoint);
        let adj_lhs = builder.ins().fmul(neg_adjoint, lhs_val);
        let rhs_sq = builder.ins().fmul(rhs_val, rhs_val);
        let drhs = builder.ins().fdiv(adj_lhs, rhs_sq);

        accumulate_adjoint(lhs.reg(), dlhs, builder, adjoints);
        accumulate_adjoint(rhs.reg(), drhs, builder, adjoints);
    }
}

/// Compiles gradient for negation: d/doperand = -adjoint
fn compile_neg_gradient(
    dest: &TypedReg,
    operand: &TypedReg,
    builder: &mut FunctionBuilder,
    adjoints: &mut FxHashMap<u32, Value>,
) {
    if let Some(&adjoint) = adjoints.get(&dest.reg()) {
        // d/doperand = -adjoint
        let neg_adjoint = builder.ins().fneg(adjoint);
        accumulate_adjoint(operand.reg(), neg_adjoint, builder, adjoints);
    }
}

/// Compiles gradient for square root: d/doperand = adjoint / (2 * sqrt(operand))
fn compile_sqrt_gradient(
    dest: &TypedReg,
    operand: &TypedReg,
    builder: &mut FunctionBuilder,
    adjoints: &mut FxHashMap<u32, Value>,
    stored_values: &FxHashMap<u32, Value>,
) {
    if let Some(&adjoint) = adjoints.get(&dest.reg()) {
        // d/doperand = adjoint / (2 * sqrt(operand))
        let sqrt_val = stored_values[&dest.reg()]; // The result of sqrt

        let two = builder.ins().f64const(2.0);
        let two_sqrt = builder.ins().fmul(two, sqrt_val);
        let grad = builder.ins().fdiv(adjoint, two_sqrt);

        accumulate_adjoint(operand.reg(), grad, builder, adjoints);
    }
}

/// Helper function to accumulate adjoints (gradients).
///
/// If an adjoint already exists for this register, adds to it.
/// Otherwise, creates a new adjoint entry.
pub fn accumulate_adjoint(reg: u32, value: Value, builder: &mut FunctionBuilder, adjoints: &mut FxHashMap<u32, Value>) {
    adjoints
        .entry(reg)
        .and_modify(|v| *v = builder.ins().fadd(*v, value))
        .or_insert(value);
}

/// Checks if an instruction is an arithmetic operation that needs gradient computation.
pub fn is_arithmetic_gradient_instruction(inst: &Instruction) -> bool {
    matches!(
        inst,
        Instruction::Add { .. }
            | Instruction::Sub { .. }
            | Instruction::Mul { .. }
            | Instruction::Div { .. }
            | Instruction::Neg { .. }
            | Instruction::Sqrt { .. }
    )
}
