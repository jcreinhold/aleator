//! Backward pass (gradient) compilation for automatic differentiation.
//!
//! This module handles the reverse-mode automatic differentiation,
//! computing gradients through the computation graph. All gradient
//! propagation logic is contained here.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::cognitive_complexity)]
#![allow(clippy::indexing_slicing)]

use cranelift_codegen::Context;
use cranelift_codegen::ir::{AbiParam, InstBuilder, Signature, Value, types as ir_types};
use cranelift_codegen::isa::{CallConv, TargetIsa};
use cranelift_codegen::verifier::verify_function;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::JITModule;
use cranelift_module::{Linkage, Module};
use fxhash::FxHashMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use super::backward::{
    compile_arithmetic_gradient, compile_distribution_gradient, compile_function_gradient, compile_special_gradient,
    compile_sufficient_stats_gradient, compute_and_store_forward_values, is_arithmetic_gradient_instruction,
    is_distribution_gradient_instruction, is_function_gradient_instruction, is_special_gradient_instruction,
    is_sufficient_stats_gradient_instruction,
};
use super::types::COMPILATION_COUNTER;
use crate::autodiff::compilation::ir::IR;
use crate::autodiff::error::AutodiffError;

/// Compile the gradient computation function with reverse-mode autodiff.
///
/// This function generates machine code that:
/// 1. Performs the forward pass to compute all intermediate values
/// 2. Initializes gradient accumulators
/// 3. Performs backward pass using chain rule
/// 4. Accumulates gradients for each parameter
///
/// # Errors
///
/// Returns `AutodiffError::Compilation` if:
/// - Function declaration fails (name conflict or invalid signature)
/// - Cranelift verification fails (malformed IR)
/// - Code generation fails (unsupported instructions)
/// - Module finalization fails (linking errors)
///
/// The backward pass handles gradient computation for:
/// - Arithmetic operations (using chain rule)
/// - Unary functions (using derivative rules)
/// - Transform operations (with Jacobian adjustments)
/// - Distribution log PDFs (analytical gradients)
/// - Sufficient statistics (batch gradient computation)
///
/// # Gradient Computation Strategy
///
/// For each operation, we compute local gradients and apply the chain rule:
/// - Binary ops: ∂L/∂x = ∂L/∂y * ∂y/∂x
/// - Distributions: Use analytical gradient formulas
/// - Transforms: Include Jacobian determinant adjustments
pub fn compile_backward_pass(
    module: &mut JITModule,
    isa: &Arc<dyn TargetIsa>,
    ir: &IR,
    log_func: Option<cranelift_module::FuncId>,
    exp_func: Option<cranelift_module::FuncId>,
) -> Result<unsafe extern "C" fn(*const f64, *mut f64, *mut u8) -> f64, AutodiffError> {
    let pointer_type = isa.pointer_type();
    let float_type = ir_types::F64;

    // Create function signature: fn(params: *const f64, grad: *mut f64, memory: *mut u8) -> f64
    let mut sig = Signature::new(CallConv::SystemV);
    sig.params.push(AbiParam::new(pointer_type)); // params
    sig.params.push(AbiParam::new(pointer_type)); // gradients (output)
    sig.params.push(AbiParam::new(pointer_type)); // memory
    sig.returns.push(AbiParam::new(float_type)); // log_prob

    // Create the function
    // Use the same compilation ID for gradient function
    let comp_id = COMPILATION_COUNTER.load(Ordering::SeqCst).saturating_sub(1);
    let func_name = format!("gradient_{comp_id}");
    let func_id = module
        .declare_function(&func_name, Linkage::Local, &sig)
        .map_err(|e| AutodiffError::Compilation(e.to_string()))?;

    let mut ctx = Context::new();
    ctx.func.signature = sig.clone();

    // Build the function
    let mut func_ctx = FunctionBuilderContext::new();
    let mut builder = FunctionBuilder::new(&mut ctx.func, &mut func_ctx);

    let entry_block = builder.create_block();
    builder.append_block_params_for_function_params(entry_block);
    builder.switch_to_block(entry_block);
    builder.seal_block(entry_block);

    let params_ptr = builder.block_params(entry_block)[0];
    let grad_ptr = builder.block_params(entry_block)[1];
    let memory_ptr = builder.block_params(entry_block)[2];

    // Forward pass: compute values and store intermediates
    let mut reg_values = FxHashMap::default();
    let mut log_prob_accum = builder.ins().f64const(0.0);

    // Store intermediate values needed for backward pass
    let mut stored_values = FxHashMap::default();

    // Forward pass - compute and store all values
    for inst in &ir.instructions {
        compute_and_store_forward_values(
            inst,
            &mut builder,
            &mut reg_values,
            &mut stored_values,
            &mut log_prob_accum,
            params_ptr,
            memory_ptr,
            module,
            log_func,
            exp_func,
        );
    }

    // Initialize gradient accumulator with output gradient = 1.0
    let _one = builder.ins().f64const(1.0);
    let mut adjoints: FxHashMap<u32, Value> = FxHashMap::default();

    // Backward pass - compute gradients in reverse order
    for inst in ir.instructions.iter().rev() {
        // Handle arithmetic gradients
        if is_arithmetic_gradient_instruction(inst) {
            compile_arithmetic_gradient(inst, &mut builder, &mut adjoints, &stored_values);
            continue;
        }

        // Handle function gradients
        if is_function_gradient_instruction(inst) {
            compile_function_gradient(inst, &mut builder, &mut adjoints, &stored_values, module, exp_func);
            continue;
        }

        // Handle distribution gradients
        if is_distribution_gradient_instruction(inst) {
            compile_distribution_gradient(
                inst,
                &mut builder,
                &adjoints,
                &stored_values,
                grad_ptr,
                &ir.gradient_regs,
                module,
                log_func,
            );
            continue;
        }

        // Handle sufficient statistics gradients
        if is_sufficient_stats_gradient_instruction(inst) {
            compile_sufficient_stats_gradient(
                inst,
                &mut builder,
                &adjoints,
                &stored_values,
                grad_ptr,
                &ir.gradient_regs,
                module,
                log_func,
            );
            continue;
        }

        // Handle special operation gradients
        if is_special_gradient_instruction(inst) {
            compile_special_gradient(
                inst,
                &mut builder,
                &mut adjoints,
                &stored_values,
                grad_ptr,
                &ir.gradient_regs,
            );
        }

        // Handle remaining instructions inline (memory operations, etc.)
        // Memory operations (Load, Store, etc.) don't need gradient computation
        // as they are handled during forward value computation
    }

    // All gradient computations are now handled by specialized modules

    // Return log probability
    builder.ins().return_(&[log_prob_accum]);
    builder.finalize();

    // Verify the function
    verify_function(&ctx.func, &**isa).map_err(|e| AutodiffError::Compilation(format!("Verification failed: {e}")))?;

    // Compile the function
    let mut control_plane = cranelift_codegen::control::ControlPlane::default();
    ctx.compile(&**isa, &mut control_plane)
        .map_err(|e| AutodiffError::Compilation(format!("Compilation failed: {e:?}")))?;

    module
        .define_function(func_id, &mut ctx)
        .map_err(|e| AutodiffError::Compilation(e.to_string()))?;

    module
        .finalize_definitions()
        .map_err(|e| AutodiffError::Compilation(e.to_string()))?;

    let code_ptr = module.get_finalized_function(func_id);

    Ok(unsafe {
        std::mem::transmute::<*const u8, unsafe extern "C" fn(*const f64, *mut f64, *mut u8) -> f64>(code_ptr)
    })
}
