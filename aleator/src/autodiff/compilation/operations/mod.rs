//! Individual operation implementations.
//!
//! This module provides a clean interface where each mathematical operation
//! (add, mul, log, softplus, etc.) has its own implementation struct that
//! handles both forward and backward passes.
//!
//! Design rationale: Instead of grouping operations into categories with
//! large match statements, we create individual operation implementations.
//! This makes the code:
//! - Easier to understand (one file per operation)
//! - Easier to test (isolated operation logic)
//! - Easier to extend (just add a new operation file)
//! - More maintainable (changes to one operation don't affect others)

use cranelift_codegen::ir::{InstBuilder, Value};
use cranelift_frontend::FunctionBuilder;
use fxhash::FxHashMap;

use crate::autodiff::error::AutodiffError;
use crate::autodiff::ir::{Instruction, TypedReg};
use crate::autodiff::jit::platform::PlatformConfig;

// Individual operation modules
pub mod add;

// TODO: Implement these following the same pattern as add.rs
// pub mod sub;
// pub mod mul;
// pub mod div;
// pub mod neg;

// TODO: Add these as you implement them
// pub mod log;
// pub mod exp;
// pub mod sqrt;
// pub mod softplus;
// pub mod sigmoid;
// pub mod normal_log_pdf;
// etc.

/// Compilation context shared across all operations.
pub struct CompilationContext<'a> {
    /// Cranelift function builder for generating IR
    pub builder: &'a mut FunctionBuilder<'a>,

    /// Current register values during forward pass
    pub reg_values: &'a mut FxHashMap<u32, Value>,

    /// Stored intermediate values needed for backward pass
    pub stored_values: &'a mut FxHashMap<u32, Value>,

    /// Platform configuration for libcalls and optimization
    pub platform: &'a PlatformConfig,

    /// Pointer to parameters array (for parameter loading)
    pub params_ptr: Value,

    /// Pointer to gradient output array (for gradient accumulation)
    pub grad_ptr: Option<Value>,

    /// Number of parameters in the model
    pub num_params: usize,

    /// Gradient register mapping (for parameter gradient accumulation)
    pub gradient_regs: &'a [TypedReg],
}

/// Result of compiling a single instruction in forward pass.
#[derive(Debug)]
pub struct ForwardResult {
    /// The computed value for this instruction
    pub value: Value,

    /// Whether this instruction contributes to log probability accumulation
    pub contributes_to_log_prob: bool,
}

impl ForwardResult {
    /// Create a result that doesn't contribute to log probability.
    pub fn value_only(value: Value) -> Self {
        Self {
            value,
            contributes_to_log_prob: false,
        }
    }

    /// Create a result that contributes to log probability accumulation.
    pub fn with_log_prob(value: Value) -> Self {
        Self {
            value,
            contributes_to_log_prob: true,
        }
    }
}

/// Trait for individual operation implementations.
///
/// Each specific operation (add, mul, log, etc.) implements this trait
/// to provide both forward and backward pass compilation.
pub trait Operation {
    /// Compile the forward pass for this operation.
    fn compile_forward(&self, inst: &Instruction, ctx: &mut CompilationContext)
    -> Result<ForwardResult, AutodiffError>;

    /// Compile the backward pass for this operation.
    fn compile_backward(
        &self,
        inst: &Instruction,
        ctx: &mut CompilationContext,
        adjoints: &mut FxHashMap<u32, Value>,
    ) -> Result<(), AutodiffError>;
}

/// Operation registry for dispatching instructions to their implementations.
pub struct OperationRegistry {
    // We could use a HashMap here, but for now a simple match is cleaner
}

impl OperationRegistry {
    pub fn new() -> Self {
        Self {}
    }

    /// Compile an instruction's forward pass using the appropriate operation.
    pub fn compile_forward(
        &self,
        inst: &Instruction,
        ctx: &mut CompilationContext,
    ) -> Result<ForwardResult, AutodiffError> {
        match inst {
            Instruction::Add { .. } => add::AddOp.compile_forward(inst, ctx),

            // TODO: Uncomment as you implement each operation
            // Instruction::Sub { .. } => sub::SubOp.compile_forward(inst, ctx),
            // Instruction::Mul { .. } => mul::MulOp.compile_forward(inst, ctx),
            // Instruction::Div { .. } => div::DivOp.compile_forward(inst, ctx),
            // Instruction::Neg { .. } => neg::NegOp.compile_forward(inst, ctx),
            _ => Err(AutodiffError::Compilation(format!(
                "Operation not yet implemented: {:?}",
                inst
            ))),
        }
    }

    /// Compile an instruction's backward pass using the appropriate operation.
    pub fn compile_backward(
        &self,
        inst: &Instruction,
        ctx: &mut CompilationContext,
        adjoints: &mut FxHashMap<u32, Value>,
    ) -> Result<(), AutodiffError> {
        match inst {
            Instruction::Add { .. } => add::AddOp.compile_backward(inst, ctx, adjoints),

            // TODO: Uncomment as you implement each operation
            // Instruction::Sub { .. } => sub::SubOp.compile_backward(inst, ctx, adjoints),
            // Instruction::Mul { .. } => mul::MulOp.compile_backward(inst, ctx, adjoints),
            // Instruction::Div { .. } => div::DivOp.compile_backward(inst, ctx, adjoints),
            // Instruction::Neg { .. } => neg::NegOp.compile_backward(inst, ctx, adjoints),
            _ => Err(AutodiffError::Compilation(format!(
                "Operation not yet implemented: {:?}",
                inst
            ))),
        }
    }
}

impl Default for OperationRegistry {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_operation_registry_creation() {
        let registry = OperationRegistry::new();
        // Should create without issues
        drop(registry);
    }

    #[test]
    fn test_forward_result_creation() {
        use cranelift_codegen::ir::types;

        // We can't create actual Values without a builder, but we can test the enum
        let result = ForwardResult::value_only(unsafe { std::mem::transmute::<u32, Value>(0) });
        assert!(!result.contributes_to_log_prob);

        let result = ForwardResult::with_log_prob(unsafe { std::mem::transmute::<u32, Value>(0) });
        assert!(result.contributes_to_log_prob);
    }
}
