//! Mathematical function operations for forward pass compilation.
//!
//! This module handles mathematical function operations including:
//! - Safe logarithm with negative/zero input handling
//! - Safe exponential with overflow prevention
//! - Logit transform with numerical stability
//! - Sigmoid function using exponential
//! - Softplus function using log and exponential

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::unreachable)] // Valid: caller ensures only function instructions are passed

use cranelift_codegen::ir::{InstBuilder, Value};
use cranelift_frontend::FunctionBuilder;
use cranelift_jit::JITModule;
use cranelift_module::Module;
use fxhash::FxHashMap;

use crate::autodiff::compilation::ir::{Instruction, TypedReg};

/// Handles mathematical function instruction compilation.
pub fn compile_function_instruction(
    inst: &Instruction,
    builder: &mut FunctionBuilder,
    reg_values: &mut FxHashMap<u32, Value>,
    module: &mut JITModule,
    log_func: Option<cranelift_module::FuncId>,
    exp_func: Option<cranelift_module::FuncId>,
) {
    match inst {
        Instruction::Log { dest, operand } => {
            let result = compile_safe_log(builder, reg_values, module, log_func, operand);
            reg_values.insert(dest.reg(), result);
        }

        Instruction::Exp { dest, operand } => {
            let result = compile_safe_exp(builder, reg_values, module, exp_func, operand);
            reg_values.insert(dest.reg(), result);
        }

        Instruction::Logit { dest, operand } => {
            let result = compile_logit(builder, reg_values, module, log_func, operand);
            reg_values.insert(dest.reg(), result);
        }

        Instruction::Sigmoid { dest, operand } => {
            let result = compile_sigmoid(builder, reg_values, module, exp_func, operand);
            reg_values.insert(dest.reg(), result);
        }

        Instruction::Softplus { dest, operand } => {
            let result = compile_softplus(builder, reg_values, module, log_func, exp_func, operand);
            reg_values.insert(dest.reg(), result);
        }

        _ => {
            // Should not reach here if called correctly
            unreachable!("Non-function instruction passed to function handler");
        }
    }
}

/// Compiles safe logarithm with negative/zero input handling.
fn compile_safe_log(
    builder: &mut FunctionBuilder,
    reg_values: &FxHashMap<u32, Value>,
    module: &mut JITModule,
    log_func: Option<cranelift_module::FuncId>,
    operand: &TypedReg,
) -> Value {
    let operand_val = reg_values[&operand.reg()];

    // Use safe log to prevent crashes
    let zero = builder.ins().f64const(0.0);
    let is_positive = builder.ins().fcmp(
        cranelift_codegen::ir::condcodes::FloatCC::GreaterThan,
        operand_val,
        zero,
    );
    let is_zero = builder
        .ins()
        .fcmp(cranelift_codegen::ir::condcodes::FloatCC::Equal, operand_val, zero);

    // Call log function if available
    let log_result = if let Some(log_func_id) = log_func {
        let log_ref = module.declare_func_in_func(log_func_id, builder.func);
        let call_inst = builder.ins().call(log_ref, &[operand_val]);
        builder.inst_results(call_inst)[0]
    } else {
        tracing::error!("Log function not available - using NaN");
        builder.ins().f64const(f64::NAN)
    };

    // Return -inf for log(0), NaN for log(negative)
    let neg_inf = builder.ins().f64const(f64::NEG_INFINITY);
    let nan = builder.ins().f64const(f64::NAN);

    let result_if_not_positive = builder.ins().select(is_zero, neg_inf, nan);
    builder.ins().select(is_positive, log_result, result_if_not_positive)
}

/// Compiles safe exponential with overflow prevention.
fn compile_safe_exp(
    builder: &mut FunctionBuilder,
    reg_values: &FxHashMap<u32, Value>,
    module: &mut JITModule,
    exp_func: Option<cranelift_module::FuncId>,
    operand: &TypedReg,
) -> Value {
    let operand_val = reg_values[&operand.reg()];

    // Use safe exp to prevent overflow
    const MAX_EXP_ARG: f64 = 709.0;
    const MIN_EXP_ARG: f64 = -745.0;

    let max_arg = builder.ins().f64const(MAX_EXP_ARG);
    let min_arg = builder.ins().f64const(MIN_EXP_ARG);
    let is_too_large = builder.ins().fcmp(
        cranelift_codegen::ir::condcodes::FloatCC::GreaterThan,
        operand_val,
        max_arg,
    );
    let is_too_small = builder.ins().fcmp(
        cranelift_codegen::ir::condcodes::FloatCC::LessThan,
        operand_val,
        min_arg,
    );

    // Call exp function if available
    let exp_result = if let Some(exp_func_id) = exp_func {
        let exp_ref = module.declare_func_in_func(exp_func_id, builder.func);
        let call_inst = builder.ins().call(exp_ref, &[operand_val]);
        builder.inst_results(call_inst)[0]
    } else {
        tracing::error!("Exp function not available - using 1.0");
        builder.ins().f64const(1.0)
    };

    // Return infinity for overflow, zero for underflow
    let inf = builder.ins().f64const(f64::INFINITY);
    let zero = builder.ins().f64const(0.0);

    let result_if_large = builder.ins().select(is_too_large, inf, exp_result);
    builder.ins().select(is_too_small, zero, result_if_large)
}

/// Compiles logit transform with numerical stability.
fn compile_logit(
    builder: &mut FunctionBuilder,
    reg_values: &FxHashMap<u32, Value>,
    module: &mut JITModule,
    log_func: Option<cranelift_module::FuncId>,
    operand: &TypedReg,
) -> Value {
    // Logit transform: log(x/(1-x))
    let x = reg_values[&operand.reg()];
    // Clamp to avoid numerical issues
    let eps = builder.ins().f64const(1e-8);
    let one = builder.ins().f64const(1.0);
    let one_minus_eps = builder.ins().fsub(one, eps);

    // x_safe = max(eps, min(x, 1 - eps))
    let x_low = builder.ins().fmax(x, eps);
    let x_safe = builder.ins().fmin(x_low, one_minus_eps);

    // log(x_safe / (1 - x_safe))
    let one_minus_x = builder.ins().fsub(one, x_safe);
    let ratio = builder.ins().fdiv(x_safe, one_minus_x);

    if let Some(log_func_id) = log_func {
        let log_ref = module.declare_func_in_func(log_func_id, builder.func);
        let call_inst = builder.ins().call(log_ref, &[ratio]);
        builder.inst_results(call_inst)[0]
    } else {
        tracing::error!("Log function not available for Logit - using fallback");
        builder.ins().f64const(0.0)
    }
}

/// Compiles sigmoid function using exponential.
fn compile_sigmoid(
    builder: &mut FunctionBuilder,
    reg_values: &FxHashMap<u32, Value>,
    module: &mut JITModule,
    exp_func: Option<cranelift_module::FuncId>,
    operand: &TypedReg,
) -> Value {
    // Sigmoid: 1/(1 + exp(-x))
    let x = reg_values[&operand.reg()];
    let neg_x = builder.ins().fneg(x);

    let exp_neg_x = if let Some(exp_func_id) = exp_func {
        let exp_ref = module.declare_func_in_func(exp_func_id, builder.func);
        let call_inst = builder.ins().call(exp_ref, &[neg_x]);
        builder.inst_results(call_inst)[0]
    } else {
        tracing::error!("Exp function not available for Sigmoid - using fallback");
        builder.ins().f64const(1.0)
    };

    let one = builder.ins().f64const(1.0);
    let one_plus_exp = builder.ins().fadd(one, exp_neg_x);
    builder.ins().fdiv(one, one_plus_exp)
}

/// Compiles softplus function using log and exponential.
fn compile_softplus(
    builder: &mut FunctionBuilder,
    reg_values: &FxHashMap<u32, Value>,
    module: &mut JITModule,
    log_func: Option<cranelift_module::FuncId>,
    exp_func: Option<cranelift_module::FuncId>,
    operand: &TypedReg,
) -> Value {
    // Softplus: log(1 + exp(x))
    let x = reg_values[&operand.reg()];

    let exp_x = if let Some(exp_func_id) = exp_func {
        let exp_ref = module.declare_func_in_func(exp_func_id, builder.func);
        let call_inst = builder.ins().call(exp_ref, &[x]);
        builder.inst_results(call_inst)[0]
    } else {
        tracing::error!("Exp function not available for Softplus - using fallback");
        builder.ins().f64const(1.0)
    };

    let one = builder.ins().f64const(1.0);
    let one_plus_exp = builder.ins().fadd(one, exp_x);

    if let Some(log_func_id) = log_func {
        let log_ref = module.declare_func_in_func(log_func_id, builder.func);
        let call_inst = builder.ins().call(log_ref, &[one_plus_exp]);
        builder.inst_results(call_inst)[0]
    } else {
        tracing::error!("Log function not available for Softplus - using fallback");
        builder.ins().f64const(0.0)
    }
}

/// Checks if an instruction is a mathematical function operation.
pub fn is_function_instruction(inst: &Instruction) -> bool {
    matches!(
        inst,
        Instruction::Log { .. }
            | Instruction::Exp { .. }
            | Instruction::Logit { .. }
            | Instruction::Sigmoid { .. }
            | Instruction::Softplus { .. }
    )
}
