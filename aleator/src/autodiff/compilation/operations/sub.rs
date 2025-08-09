//! Subtraction operation implementation.
//!
//! Handles the Sub instruction: dest = lhs - rhs
//! Forward: lhs - rhs, Backward: d/dlhs = adjoint, d/drhs = -adjoint

use super::{CompilationContext, ForwardResult, Operation};
use crate::autodiff::error::AutodiffError;
use crate::autodiff::ir::Instruction;
use cranelift_codegen::ir::{InstBuilder, Value};
use fxhash::FxHashMap;

pub struct SubOp;

impl Operation for SubOp {
    fn compile_forward(
        &self,
        inst: &Instruction,
        ctx: &mut CompilationContext,
    ) -> Result<ForwardResult, AutodiffError> {
        // TODO: Copy exact logic from original compile_forward Sub case
        todo!("Implement following the pattern from add.rs")
    }

    fn compile_backward(
        &self,
        inst: &Instruction,
        ctx: &mut CompilationContext,
        adjoints: &mut FxHashMap<u32, Value>,
    ) -> Result<(), AutodiffError> {
        // TODO: Copy exact logic from original compile_gradient Sub case
        todo!("Implement following the pattern from add.rs")
    }
}
