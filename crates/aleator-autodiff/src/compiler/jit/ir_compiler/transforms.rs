//! Constraint transform operations for automatic differentiation.
//!
//! This module handles transformation of unconstrained parameters to their
//! constrained domains (e.g., positive, unit interval) along with computing
//! the associated Jacobian adjustments needed for correct gradients.

use cranelift::prelude::*;
use cranelift_module::Module;

use crate::compiler::jit::math::{emit_exp_approx, emit_log_approx, emit_sigmoid_approx};
use crate::compiler::jit::native_bridge::NativeFunctionIds;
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
) -> (Value, Value) {
    // Use native transforms if configured and available
    if let Some(funcs) = native_functions {
        match constraint {
            Constraint::Positive => {
                // Create stack slots for outputs
                let slot_value = builder.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 8, 3)); // 8 bytes, 8-byte aligned (2^3)
                let slot_jacobian =
                    builder.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 8, 3)); // 8 bytes, 8-byte aligned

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

                // Load results
                let value = builder.ins().load(types::F64, MemFlags::trusted(), addr_value, 0);
                let jacobian = builder.ins().load(types::F64, MemFlags::trusted(), addr_jacobian, 0);

                (value, jacobian)
            }
            Constraint::UnitInterval => {
                // Create stack slots for outputs
                let slot_value = builder.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 8, 3)); // 8 bytes, 8-byte aligned (2^3)
                let slot_jacobian =
                    builder.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 8, 3)); // 8 bytes, 8-byte aligned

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

                // Load results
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
        // Fall back to IR implementation
        emit_constraint_transform_ir(builder, constraint, unconstrained)
    }
}

/// Emit constraint transform using pure IR instructions.
///
/// This is the fallback when native functions are not available,
/// and useful for debugging the transform logic.
pub fn emit_constraint_transform_ir(
    builder: &mut FunctionBuilder,
    constraint: Constraint,
    unconstrained: Value,
) -> (Value, Value) {
    match constraint {
        Constraint::Positive => {
            // exp transform: constrained = exp(unconstrained)
            // log jacobian = unconstrained
            let constrained = emit_exp_approx(builder, unconstrained);
            (constrained, unconstrained)
        }
        Constraint::UnitInterval => {
            // sigmoid transform: constrained = 1 / (1 + exp(-unconstrained))
            // log jacobian = log(sigmoid(x) * (1 - sigmoid(x)))
            let constrained = emit_sigmoid_approx(builder, unconstrained);

            // Compute log jacobian
            // log(sigmoid(x) * (1 - sigmoid(x))) = log(sigmoid(x)) + log(1 - sigmoid(x))
            let one = builder.ins().f64const(1.0);
            let one_minus_sig = builder.ins().fsub(one, constrained);

            let log_sig = emit_log_approx(builder, constrained);
            let log_one_minus_sig = emit_log_approx(builder, one_minus_sig);
            let log_jacobian = builder.ins().fadd(log_sig, log_one_minus_sig);

            (constrained, log_jacobian)
        }
        Constraint::Unconstrained => {
            // No transform needed
            let zero = builder.ins().f64const(0.0);
            (unconstrained, zero)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_transform_types() {
        // Verify constraint enum exists and has expected variants
        assert_eq!(
            std::mem::size_of::<Constraint>(),
            1,
            "Constraint should be a single byte enum"
        );
    }
}
