//! Gradient computation for mathematical functions.
//!
//! This module handles reverse-mode automatic differentiation for
//! mathematical functions like log, exp, sigmoid, etc.
//!
//! # Design Rationale
//!
//! Mathematical functions are separated from arithmetic operations because:
//! - They often require special handling for numerical stability (e.g., log near 0)
//! - Some functions (exp, sigmoid) can reuse their forward-pass results for gradients
//! - They may need external libcalls that require module-level management
//!
//! We store forward values to avoid recomputation during backward pass,
//! trading memory for computation time - critical for expensive functions like `exp()`.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]

use cranelift_codegen::ir::{InstBuilder, Value};
use cranelift_frontend::FunctionBuilder;
use cranelift_jit::JITModule;
use cranelift_module::Module;
use fxhash::FxHashMap;

use super::arithmetic_grad::accumulate_adjoint;
use crate::autodiff::compilation::ir::{Instruction, TypedReg};

/// Compiles gradient computation for mathematical function instructions.
pub fn compile_function_gradient(
    inst: &Instruction,
    builder: &mut FunctionBuilder,
    adjoints: &mut FxHashMap<u32, Value>,
    stored_values: &FxHashMap<u32, Value>,
    module: &mut JITModule,
    exp_func: Option<cranelift_module::FuncId>,
) {
    match inst {
        Instruction::Log { dest, operand } => {
            compile_log_gradient(dest, operand, builder, adjoints, stored_values);
        }

        Instruction::Exp { dest, operand } => {
            compile_exp_gradient(dest, operand, builder, adjoints, stored_values);
        }

        Instruction::Sigmoid { dest, operand } => {
            compile_sigmoid_gradient(dest, operand, builder, adjoints, stored_values);
        }

        Instruction::Softplus { dest, operand } => {
            compile_softplus_gradient(dest, operand, builder, adjoints, stored_values, module, exp_func);
        }

        Instruction::Logit { dest, operand } => {
            compile_logit_gradient(dest, operand, builder, adjoints, stored_values);
        }

        _ => {
            // Not a function instruction
        }
    }
}

/// Compiles gradient for logarithm: d/doperand = adjoint / operand
fn compile_log_gradient(
    dest: &TypedReg,
    operand: &TypedReg,
    builder: &mut FunctionBuilder,
    adjoints: &mut FxHashMap<u32, Value>,
    stored_values: &FxHashMap<u32, Value>,
) {
    if let Some(&adjoint) = adjoints.get(&dest.reg()) {
        // d/doperand = adjoint / operand
        let operand_val = stored_values[&operand.reg()];
        let grad = builder.ins().fdiv(adjoint, operand_val);

        accumulate_adjoint(operand.reg(), grad, builder, adjoints);
    }
}

/// Compiles gradient for exponential: d/doperand = adjoint * exp(operand)
fn compile_exp_gradient(
    dest: &TypedReg,
    operand: &TypedReg,
    builder: &mut FunctionBuilder,
    adjoints: &mut FxHashMap<u32, Value>,
    stored_values: &FxHashMap<u32, Value>,
) {
    if let Some(&adjoint) = adjoints.get(&dest.reg()) {
        // d/doperand = adjoint * exp(operand)
        // We already have exp(operand) stored as the result
        let exp_val = stored_values[&dest.reg()];
        let grad = builder.ins().fmul(adjoint, exp_val);

        accumulate_adjoint(operand.reg(), grad, builder, adjoints);
    }
}

/// Compiles gradient for sigmoid: d/dx = adjoint * sigmoid(x) * (1 - sigmoid(x))
fn compile_sigmoid_gradient(
    dest: &TypedReg,
    operand: &TypedReg,
    builder: &mut FunctionBuilder,
    adjoints: &mut FxHashMap<u32, Value>,
    stored_values: &FxHashMap<u32, Value>,
) {
    if let Some(&adjoint) = adjoints.get(&dest.reg()) {
        // d/dx = adjoint * sigmoid(x) * (1 - sigmoid(x))
        let sigmoid_val = stored_values[&dest.reg()];
        let one = builder.ins().f64const(1.0);
        let one_minus_sigmoid = builder.ins().fsub(one, sigmoid_val);
        let sigmoid_grad = builder.ins().fmul(sigmoid_val, one_minus_sigmoid);
        let grad = builder.ins().fmul(adjoint, sigmoid_grad);

        accumulate_adjoint(operand.reg(), grad, builder, adjoints);
    }
}

/// Compiles gradient for softplus: d/dx = adjoint * sigmoid(x)
fn compile_softplus_gradient(
    dest: &TypedReg,
    operand: &TypedReg,
    builder: &mut FunctionBuilder,
    adjoints: &mut FxHashMap<u32, Value>,
    stored_values: &FxHashMap<u32, Value>,
    module: &mut JITModule,
    exp_func: Option<cranelift_module::FuncId>,
) {
    if let Some(&adjoint) = adjoints.get(&dest.reg()) {
        // d/dx = adjoint * sigmoid(x) = adjoint / (1 + exp(-x))
        let x_val = stored_values[&operand.reg()];
        let neg_x = builder.ins().fneg(x_val);

        let exp_neg_x = if let Some(exp_func_id) = exp_func {
            let exp_ref = module.declare_func_in_func(exp_func_id, builder.func);
            let call_inst = builder.ins().call(exp_ref, &[neg_x]);
            builder.inst_results(call_inst)[0]
        } else {
            builder.ins().f64const(1.0)
        };

        let one = builder.ins().f64const(1.0);
        let one_plus_exp = builder.ins().fadd(one, exp_neg_x);
        let sigmoid_val = builder.ins().fdiv(one, one_plus_exp);
        let grad = builder.ins().fmul(adjoint, sigmoid_val);

        accumulate_adjoint(operand.reg(), grad, builder, adjoints);
    }
}

/// Compiles gradient for logit: d/dx = adjoint / (x * (1 - x))
fn compile_logit_gradient(
    dest: &TypedReg,
    operand: &TypedReg,
    builder: &mut FunctionBuilder,
    adjoints: &mut FxHashMap<u32, Value>,
    stored_values: &FxHashMap<u32, Value>,
) {
    if let Some(&adjoint) = adjoints.get(&dest.reg()) {
        // d/dx = adjoint / (x * (1 - x))
        let x_val = stored_values[&operand.reg()];
        let one = builder.ins().f64const(1.0);
        let one_minus_x = builder.ins().fsub(one, x_val);
        let x_times_one_minus_x = builder.ins().fmul(x_val, one_minus_x);
        let grad = builder.ins().fdiv(adjoint, x_times_one_minus_x);

        accumulate_adjoint(operand.reg(), grad, builder, adjoints);
    }
}

/// Checks if an instruction is a function operation that needs gradient computation.
///
/// We handle these separately from arithmetic ops because they often need
/// special numerical stability handling and may call external math libraries.
pub fn is_function_gradient_instruction(inst: &Instruction) -> bool {
    matches!(
        inst,
        Instruction::Log { .. }
            | Instruction::Exp { .. }
            | Instruction::Sigmoid { .. }
            | Instruction::Softplus { .. }
            | Instruction::Logit { .. }
    )
}
