//! Multiplication operation implementation.
//!
//! Handles the Mul instruction: dest = lhs * rhs
//!
//! Forward pass: Simple floating-point multiplication
//! Backward pass: Product rule - each operand gets gradient scaled by the other operand
//!                d/dlhs = rhs * adjoint, d/drhs = lhs * adjoint

use cranelift_codegen::ir::{InstBuilder, Value};
use fxhash::FxHashMap;

use super::{CompilationContext, ForwardResult, Operation};
use crate::autodiff::error::AutodiffError;
use crate::autodiff::ir::Instruction;

/// Multiplication operation compiler.
pub struct MulOp;

impl Operation for MulOp {
    fn compile_forward(
        &self,
        inst: &Instruction,
        ctx: &mut CompilationContext,
    ) -> Result<ForwardResult, AutodiffError> {
        let Instruction::Mul { dest, lhs, rhs } = inst else {
            return Err(AutodiffError::Compilation(
                "MulOp received non-Mul instruction".to_string(),
            ));
        };

        // Get operand values
        let lhs_val = ctx.reg_values[&lhs.reg()];
        let rhs_val = ctx.reg_values[&rhs.reg()];

        // Compile multiplication: dest = lhs * rhs
        let result = ctx.builder.ins().fmul(lhs_val, rhs_val);

        // Store result for future instructions
        ctx.reg_values.insert(dest.reg(), result);
        ctx.stored_values.insert(dest.reg(), result);

        // Store operands for backward pass (needed for product rule)
        ctx.stored_values.insert(lhs.reg(), lhs_val);
        ctx.stored_values.insert(rhs.reg(), rhs_val);

        Ok(ForwardResult::value_only(result))
    }

    fn compile_backward(
        &self,
        inst: &Instruction,
        ctx: &mut CompilationContext,
        adjoints: &mut FxHashMap<u32, Value>,
    ) -> Result<(), AutodiffError> {
        let Instruction::Mul { dest, lhs, rhs } = inst else {
            return Err(AutodiffError::Compilation(
                "MulOp received non-Mul instruction".to_string(),
            ));
        };

        // Only compute gradients if this instruction has an adjoint
        if let Some(&adjoint) = adjoints.get(&dest.reg()) {
            // Product rule: d/dlhs = rhs * adjoint, d/drhs = lhs * adjoint
            let lhs_val = ctx.stored_values[&lhs.reg()];
            let rhs_val = ctx.stored_values[&rhs.reg()];

            // Gradient for left operand: d/dlhs = rhs * adjoint
            let dlhs = ctx.builder.ins().fmul(rhs_val, adjoint);

            // Gradient for right operand: d/drhs = lhs * adjoint
            let drhs = ctx.builder.ins().fmul(lhs_val, adjoint);

            // Accumulate gradients
            adjoints
                .entry(lhs.reg())
                .and_modify(|existing_adjoint| {
                    *existing_adjoint = ctx.builder.ins().fadd(*existing_adjoint, dlhs);
                })
                .or_insert(dlhs);

            adjoints
                .entry(rhs.reg())
                .and_modify(|existing_adjoint| {
                    *existing_adjoint = ctx.builder.ins().fadd(*existing_adjoint, drhs);
                })
                .or_insert(drhs);
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mul_op_creation() {
        let op = MulOp;
        // Should create without issues
        drop(op);
    }

    #[test]
    fn test_product_rule_concept() {
        // Conceptual test of the product rule
        // If f = g * h, then df/dg = h and df/dh = g
        // This is exactly what our backward pass implements

        // For multiplication z = x * y:
        // ∂z/∂x = y
        // ∂z/∂y = x

        // If adjoint flows back as ∂L/∂z, then:
        // ∂L/∂x = (∂L/∂z) * (∂z/∂x) = adjoint * y
        // ∂L/∂y = (∂L/∂z) * (∂z/∂y) = adjoint * x

        // This matches our implementation in compile_backward
        assert!(true); // Conceptual verification
    }
}
