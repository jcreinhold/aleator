//! Forward pass compilation for gradient functions.
//!
//! This module orchestrates the compilation of IR instructions to machine code
//! for computing forward values. It dispatches to specialized modules for
//! different instruction categories to maintain modularity and readability.

#![allow(clippy::arithmetic_side_effects)]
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

use super::forward::{
    compile_arithmetic_instruction, compile_distribution_instruction, compile_function_instruction,
    compile_memory_instruction, compile_special_instruction, compile_sufficient_stats_instruction,
    is_arithmetic_instruction, is_distribution_instruction, is_function_instruction, is_memory_instruction,
    is_special_instruction, is_sufficient_stats_instruction,
};
use super::types::COMPILATION_COUNTER;
use crate::autodiff::compilation::ir::IR;
use crate::autodiff::error::AutodiffError;

/// Compile the forward evaluation function.
///
/// This function takes the IR and generates machine code that:
/// 1. Loads parameters from the input array
/// 2. Executes all forward computations
/// 3. Stores intermediate values for gradient computation
/// 4. Returns the final log probability
///
/// The forward pass handles all value computations including:
/// - Arithmetic operations (add, sub, mul, div)
/// - Unary functions (exp, log, sqrt, neg)
/// - Transform operations (sigmoid, logit, softplus)
/// - Distribution log PDFs (normal, gamma, beta, uniform, bernoulli)
/// - Sufficient statistics for batch observations
pub fn compile_forward_pass(
    module: &mut JITModule,
    isa: &Arc<dyn TargetIsa>,
    ir: &IR,
    log_func: Option<cranelift_module::FuncId>,
    exp_func: Option<cranelift_module::FuncId>,
) -> Result<unsafe extern "C" fn(*const f64, *mut f64, *mut u8) -> f64, AutodiffError> {
    let pointer_type = isa.pointer_type();
    let float_type = ir_types::F64;

    // Create function signature: fn(params: *const f64, outputs: *mut f64, memory: *mut u8) -> f64
    let mut sig = Signature::new(CallConv::SystemV);
    sig.params.push(AbiParam::new(pointer_type)); // params
    sig.params.push(AbiParam::new(pointer_type)); // outputs (unused in forward)
    sig.params.push(AbiParam::new(pointer_type)); // memory
    sig.returns.push(AbiParam::new(float_type)); // log_prob

    // Create the function with unique name
    let comp_id = COMPILATION_COUNTER.fetch_add(1, Ordering::SeqCst);
    let func_name = format!("forward_{comp_id}");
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
    let _outputs_ptr = builder.block_params(entry_block)[1];
    let memory_ptr = builder.block_params(entry_block)[2];

    // Map registers to Cranelift values (using u32 register index as key)
    let mut reg_values: FxHashMap<u32, Value> = FxHashMap::default();
    let mut log_prob_accum = builder.ins().f64const(0.0);

    // Generate code for each instruction by dispatching to specialized modules
    for inst in &ir.instructions {
        if is_memory_instruction(inst) {
            compile_memory_instruction(inst, &mut builder, &mut reg_values, params_ptr, memory_ptr);
        } else if is_arithmetic_instruction(inst) {
            compile_arithmetic_instruction(inst, &mut builder, &mut reg_values);
        } else if is_function_instruction(inst) {
            compile_function_instruction(inst, &mut builder, &mut reg_values, module, log_func, exp_func);
        } else if is_distribution_instruction(inst) {
            log_prob_accum =
                compile_distribution_instruction(inst, &mut builder, &mut reg_values, log_prob_accum, module, log_func);
        } else if is_sufficient_stats_instruction(inst) {
            log_prob_accum = compile_sufficient_stats_instruction(
                inst,
                &mut builder,
                &mut reg_values,
                log_prob_accum,
                module,
                log_func,
            );
        } else if is_special_instruction(inst) {
            compile_special_instruction(inst, &mut builder, &mut reg_values, module, log_func, exp_func);
        } else {
            // Unknown instruction type
            tracing::warn!("Unknown instruction type encountered: {:?}", inst);
        }
    }

    // Return accumulated log probability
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
