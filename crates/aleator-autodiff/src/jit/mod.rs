//! Backend code generation for automatic differentiation.
//!
//! This module contains all backend-specific code generation logic,
//! currently focused on Cranelift JIT compilation.
//!
//! # Safety
//!
//! All unsafe code is contained within this module and never exposed
//! through the public API. The module follows the "deep module" principle:
//! a simple, safe interface that hides all complex unsafe implementation.

// Allow certain clippy warnings that are safe in this context
#![allow(
    clippy::arithmetic_side_effects,  // Mathematical operations are core to autodiff
    clippy::indexing_slicing,  // Array access is bounds-checked by construction
)]

// Internal modules - all private to hide unsafe implementation
mod ir_compiler;
mod native_bridge;
mod owned;
mod safe_ffi;
mod safety_helpers;

// Only export safe types to rest of crate
pub(crate) use owned::OwnedJitFunction;

use crate::api::ComputationResult;
use crate::compilation::CompilationGraph;
use crate::infrastructure::errors::AutodiffError;

/// Compile a computation graph into an owned JIT function.
///
/// This creates a fresh JIT compiler for each compilation to ensure
/// complete memory isolation. The returned function owns its memory
/// and will clean it up when dropped.
///
/// # Performance
///
/// Compilation takes ~1ms for typical models. This is acceptable because
/// each thread only compiles once per unique model.
///
/// # Safety
///
/// This function is completely safe to call. All unsafe JIT operations
/// are encapsulated within the module.
pub(crate) fn compile_graph(graph: &CompilationGraph) -> Result<OwnedJitFunction, AutodiffError> {
    tracing::debug!(
        graph_hash = graph.content_hash(),
        "Compiling computation graph to JIT function"
    );

    // Create a fresh Cranelift compiler for this compilation
    // This ensures complete isolation - no shared state between compilations
    use crate::infrastructure::config::CompilerConfig;
    let config = CompilerConfig::fast();
    let mut cranelift_compiler = ir_compiler::IrCraneliftCompiler::new(&config);

    // Compile the graph directly (using reverse mode by default)
    let compiled_gradient = cranelift_compiler.compile(graph.ir_graph());

    // Get the JIT function and parameter count
    let jit_function = compiled_gradient.into_jit_function();
    let param_count = graph.ir_graph().num_parameters;

    // We need to extract the module from the compiler
    // Since GraphCompiledGradient doesn't store it, we'll get it from the compiler
    let module = cranelift_compiler.into_module();

    Ok(OwnedJitFunction::new(jit_function, module, param_count))
}

/// Execute a JIT function with parameters.
///
/// This is a convenience function that delegates to the `OwnedJitFunction`'s
/// execute method. It's here to provide a clean module interface.
///
/// # Safety
///
/// This function is completely safe to call. All unsafe operations
/// are handled internally by `OwnedJitFunction`.
pub(crate) fn execute_function(
    function: &OwnedJitFunction,
    params: &[f64],
) -> Result<ComputationResult, AutodiffError> {
    function.execute(params)
}

/// Compile a computation graph with forward-mode automatic differentiation.
///
/// This is useful for computing Jacobians when there are few inputs and many outputs.
///
/// # Safety
///
/// This function is completely safe to call. All unsafe JIT operations
/// are encapsulated within the module.
#[allow(dead_code)] // Forward-mode infrastructure ready but not yet integrated into public API
pub(crate) fn compile_graph_forward(graph: &CompilationGraph) -> Result<OwnedJitFunction, AutodiffError> {
    tracing::debug!(
        graph_hash = graph.content_hash(),
        "Compiling computation graph to JIT function with forward-mode AD"
    );

    // Create a fresh Cranelift compiler for this compilation
    use crate::infrastructure::config::CompilerConfig;
    let config = CompilerConfig::fast();
    let mut cranelift_compiler = ir_compiler::IrCraneliftCompiler::new(&config);

    // Compile the graph with forward mode
    let compiled_gradient = cranelift_compiler.compile_forward(graph.ir_graph());

    // Get the JIT function and parameter count
    let jit_function = compiled_gradient.into_jit_function();
    let param_count = graph.ir_graph().num_parameters;

    // Extract the module from the compiler
    let module = cranelift_compiler.into_module();

    Ok(OwnedJitFunction::new(jit_function, module, param_count))
}
