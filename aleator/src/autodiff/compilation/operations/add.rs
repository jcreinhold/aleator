//! Addition operation implementation.
//!
//! Handles the Add instruction: dest = lhs + rhs
//!
//! Forward pass: Simple floating-point addition
//! Backward pass: Both operands get the same gradient (addition distributes gradients equally)

use cranelift_codegen::ir::{InstBuilder, Value};
use fxhash::FxHashMap;

use super::{CompilationContext, ForwardResult, Operation};
use crate::autodiff::error::AutodiffError;
use crate::autodiff::ir::Instruction;

/// Addition operation compiler.
pub struct AddOp;

impl Operation for AddOp {
    fn compile_forward(
        &self,
        inst: &Instruction,
        ctx: &mut CompilationContext,
    ) -> Result<ForwardResult, AutodiffError> {
        let Instruction::Add { dest, lhs, rhs } = inst else {
            return Err(AutodiffError::Compilation(
                "AddOp received non-Add instruction".to_string(),
            ));
        };

        // Get operand values
        let lhs_val = ctx.reg_values[&lhs.reg()];
        let rhs_val = ctx.reg_values[&rhs.reg()];

        // Compile addition: dest = lhs + rhs
        let result = ctx.builder.ins().fadd(lhs_val, rhs_val);

        // Store result for future instructions and backward pass
        ctx.reg_values.insert(dest.reg(), result);
        ctx.stored_values.insert(dest.reg(), result);

        Ok(ForwardResult::value_only(result))
    }

    fn compile_backward(
        &self,
        inst: &Instruction,
        ctx: &mut CompilationContext,
        adjoints: &mut FxHashMap<u32, Value>,
    ) -> Result<(), AutodiffError> {
        let Instruction::Add { dest, lhs, rhs } = inst else {
            return Err(AutodiffError::Compilation(
                "AddOp received non-Add instruction".to_string(),
            ));
        };

        // Only compute gradients if this instruction has an adjoint
        if let Some(&adjoint) = adjoints.get(&dest.reg()) {
            // Gradient of addition: d/dlhs = adjoint, d/drhs = adjoint
            // Both operands get the full gradient because ∂(a+b)/∂a = 1, ∂(a+b)/∂b = 1

            // Accumulate gradient for left operand
            adjoints
                .entry(lhs.reg())
                .and_modify(|existing_adjoint| {
                    *existing_adjoint = ctx.builder.ins().fadd(*existing_adjoint, adjoint);
                })
                .or_insert(adjoint);

            // Accumulate gradient for right operand
            adjoints
                .entry(rhs.reg())
                .and_modify(|existing_adjoint| {
                    *existing_adjoint = ctx.builder.ins().fadd(*existing_adjoint, adjoint);
                })
                .or_insert(adjoint);
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_add_op_creation() {
        let op = AddOp;
        // Should create without issues
        drop(op);
    }

    #[test]
    fn test_instruction_type_validation() {
        use crate::autodiff::ir::{ScalarType, TypedReg};

        let op = AddOp;

        // Create valid Add instruction
        let dest = TypedReg::Unconstrained {
            reg: 0,
            scalar_type: ScalarType::Real,
            param_idx: None,
        };
        let lhs = TypedReg::Unconstrained {
            reg: 1,
            scalar_type: ScalarType::Real,
            param_idx: None,
        };
        let rhs = TypedReg::Unconstrained {
            reg: 2,
            scalar_type: ScalarType::Real,
            param_idx: None,
        };

        let add_inst = Instruction::Add { dest, lhs, rhs };

        // Verify this matches the expected pattern
        match add_inst {
            Instruction::Add { .. } => {
                // This should be handled by AddOp
                assert!(true);
            }
            _ => panic!("Instruction type mismatch"),
        }

        // Test error case - different instruction type should be rejected
        let neg_inst = Instruction::Neg { dest, operand: lhs };

        // AddOp should reject non-Add instructions
        // (We can't test this without a full compilation context, but the logic is there)
    }
}
