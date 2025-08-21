//! Constraint transform operations for automatic differentiation.
//!
//! This module handles transformation of unconstrained parameters to their
//! constrained domains (e.g., positive, unit interval) along with computing
//! the associated Jacobian adjustments needed for correct gradients.

use cranelift::prelude::*;
use cranelift_module::Module;

use crate::compiler::jit::math::{emit_exp_approx, emit_log_approx, emit_sigmoid_approx};
use crate::compiler::jit::native_bridge::NativeFunctionIds;
use crate::compiler::jit::stack_slot_pool::StackSlotPool;
use crate::compiler::shared::ir::Constraint;

/// Emit constraint transform using native functions or IR.
///
/// This method decides whether to use native transform functions (fast)
/// or generate IR instructions (debuggable) based on configuration.
///
/// Returns (`constrained_value`, `log_jacobian`) where the `log_jacobian`
/// is the log of the absolute value of the Jacobian determinant.
pub fn emit_constraint_transform<M: Module>(
    builder: &mut FunctionBuilder,
    constraint: Constraint,
    unconstrained: Value,
    module: &mut M,
    native_functions: Option<&NativeFunctionIds>,
    slot_pool: &mut StackSlotPool,
) -> (Value, Value) {
    // Use native transforms if configured and available
    if let Some(funcs) = native_functions {
        match constraint {
            Constraint::Positive => {
                // Get pooled stack slots for outputs
                let (slot_value, slot_jacobian) = slot_pool.acquire_pair(builder);

                // Get stack addresses
                let addr_value = builder
                    .ins()
                    .stack_addr(module.target_config().pointer_type(), slot_value, 0);
                let addr_jacobian = builder
                    .ins()
                    .stack_addr(module.target_config().pointer_type(), slot_jacobian, 0);

                // Call native exp_with_jacobian
                let func_ref = module.declare_func_in_func(funcs.exp_with_jacobian, builder.func);
                builder
                    .ins()
                    .call(func_ref, &[unconstrained, addr_value, addr_jacobian]);

                // Load results from stack
                let value = builder.ins().load(types::F64, MemFlags::trusted(), addr_value, 0);
                let jacobian = builder.ins().load(types::F64, MemFlags::trusted(), addr_jacobian, 0);

                (value, jacobian)
            }
            Constraint::UnitInterval => {
                // Get pooled stack slots for outputs
                let (slot_value, slot_jacobian) = slot_pool.acquire_pair(builder);

                // Get stack addresses
                let addr_value = builder
                    .ins()
                    .stack_addr(module.target_config().pointer_type(), slot_value, 0);
                let addr_jacobian = builder
                    .ins()
                    .stack_addr(module.target_config().pointer_type(), slot_jacobian, 0);

                // Call native sigmoid_with_jacobian
                let func_ref = module.declare_func_in_func(funcs.sigmoid_with_jacobian, builder.func);
                builder
                    .ins()
                    .call(func_ref, &[unconstrained, addr_value, addr_jacobian]);

                // Load results from stack
                let value = builder.ins().load(types::F64, MemFlags::trusted(), addr_value, 0);
                let jacobian = builder.ins().load(types::F64, MemFlags::trusted(), addr_jacobian, 0);

                (value, jacobian)
            }
            Constraint::Unconstrained => {
                // No transform needed
                let zero = builder.ins().f64const(0.0);
                (unconstrained, zero)
            }
        }
    } else {
        // Fall back to IR generation (original implementation)
        emit_constraint_transform_ir(builder, constraint, unconstrained)
    }
}

/// Emit constraint transform using pure IR instructions.
///
/// This is the fallback implementation when native functions are not available.
/// It generates all transformations using Cranelift IR instructions and our
/// mathematical approximation functions.
pub fn emit_constraint_transform_ir(
    builder: &mut FunctionBuilder,
    constraint: Constraint,
    unconstrained: Value,
) -> (Value, Value) {
    match constraint {
        Constraint::Positive => {
            // Transform: y = exp(x)
            // Jacobian: |dy/dx| = exp(x), so log|J| = x

            // NUMERICAL STABILITY: Clamp input to prevent overflow/underflow
            // exp(100) ≈ 2.7e43 (large but safe), exp(-100) ≈ 3.7e-44 (small but non-zero)
            let max_val = builder.ins().f64const(100.0);
            let min_val = builder.ins().f64const(-100.0);
            let clamped = builder.ins().fmax(unconstrained, min_val);
            let clamped = builder.ins().fmin(clamped, max_val);

            let transformed = emit_exp_approx(builder, clamped);
            (transformed, clamped) // log_jacobian = clamped x
        }
        Constraint::UnitInterval => {
            // Transform: y = sigmoid(x) = 1/(1 + exp(-x))
            // Jacobian: |dy/dx| = sigmoid(x) * (1 - sigmoid(x))
            // log|J| = log(sigmoid(x)) + log(1 - sigmoid(x))

            // NUMERICAL STABILITY: emit_sigmoid_approx already handles stability
            // but we add extra guards for the log computations
            let transformed = emit_sigmoid_approx(builder, unconstrained);

            // Ensure sigmoid output is in (epsilon, 1-epsilon) for stable log
            let epsilon = builder.ins().f64const(1e-10);
            let one = builder.ins().f64const(1.0);
            let one_minus_epsilon = builder.ins().f64const(1.0 - 1e-10);

            // Clamp transformed to [epsilon, 1-epsilon]
            let clamped_y = builder.ins().fmax(transformed, epsilon);
            let clamped_y = builder.ins().fmin(clamped_y, one_minus_epsilon);

            let one_minus_y = builder.ins().fsub(one, clamped_y);
            let log_y = emit_log_approx(builder, clamped_y);
            let log_one_minus_y = emit_log_approx(builder, one_minus_y);
            let log_jacobian = builder.ins().fadd(log_y, log_one_minus_y);
            (transformed, log_jacobian)
        }
        Constraint::Unconstrained => {
            // No transform needed, identity has jacobian = 1, log|J| = 0
            let zero = builder.ins().f64const(0.0);
            (unconstrained, zero)
        }
    }
}

// === Native function helpers for forward mode ===

/// Emit native exp function call.
pub fn emit_native_exp<M: Module>(
    builder: &mut FunctionBuilder,
    x: Value,
    module: &mut M,
    natives: &NativeFunctionIds,
) -> Value {
    let func_ref = module.declare_func_in_func(natives.exp, builder.func);
    let inst = builder.ins().call(func_ref, &[x]);
    builder.inst_results(inst)[0]
}

/// Emit native log function call.
pub fn emit_native_log<M: Module>(
    builder: &mut FunctionBuilder,
    x: Value,
    module: &mut M,
    natives: &NativeFunctionIds,
) -> Value {
    let func_ref = module.declare_func_in_func(natives.log, builder.func);
    let inst = builder.ins().call(func_ref, &[x]);
    builder.inst_results(inst)[0]
}

/// Emit native sin function call.
pub fn emit_native_sin<M: Module>(
    builder: &mut FunctionBuilder,
    x: Value,
    module: &mut M,
    natives: &NativeFunctionIds,
) -> Value {
    let func_ref = module.declare_func_in_func(natives.sin, builder.func);
    let inst = builder.ins().call(func_ref, &[x]);
    builder.inst_results(inst)[0]
}

/// Emit native cos function call.
pub fn emit_native_cos<M: Module>(
    builder: &mut FunctionBuilder,
    x: Value,
    module: &mut M,
    natives: &NativeFunctionIds,
) -> Value {
    let func_ref = module.declare_func_in_func(natives.cos, builder.func);
    let inst = builder.ins().call(func_ref, &[x]);
    builder.inst_results(inst)[0]
}
