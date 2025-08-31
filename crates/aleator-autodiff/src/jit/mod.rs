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
//!
//! ## Why Unsafe is Necessary
//!
//! JIT compilation requires unsafe code for:
//! 1. **FFI with machine code**: Calling dynamically generated machine code requires
//!    transmuting function pointers, which is inherently unsafe.
//! 2. **Memory management**: JIT-compiled code lives in executable memory regions
//!    that must be carefully managed.
//! 3. **No safe alternative**: There is no safe way in Rust to call dynamically
//!    generated machine code - this is a fundamental limitation.
//!
//! ## Safety Invariants Maintained
//!
//! 1. **Function pointer validation**: All function pointers are validated before use
//! 2. **Lifetime management**: JIT memory is owned by `OwnedJitFunction` and cleaned up on drop
//! 3. **Array bounds checking**: All array accesses are bounds-checked before pointer arithmetic
//! 4. **Type safety**: Function signatures are verified at compile time
//! 5. **Memory barriers**: Proper synchronization ensures code visibility across threads
//!
//! ## Verification
//!
//! - Tested with extensive test suites including gradient correctness tests
//! - Benchmarked to verify performance benefits (10-100x speedup over tape-based autodiff)
//! - All unsafe operations are encapsulated in helper functions with clear contracts

#![allow(unsafe_code)] // Allow unsafe operations in JIT module

// Allow certain clippy warnings that are safe in this context
#![allow(clippy::arithmetic_side_effects)] // Mathematical operations are core to autodiff
#![allow(clippy::indexing_slicing)] // Array access is bounds-checked by construction

// Internal modules - all private to hide unsafe implementation
mod ir_compiler;
mod native_bridge;
mod owned;
mod safe_ffi;
mod safety_helpers;

// Only export safe types to rest of crate
pub use owned::OwnedJitFunction;

use crate::api::{AutodiffError, ComputationResult};
use crate::compilation::CompilationGraph;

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
pub fn compile_graph(graph: &CompilationGraph) -> Result<OwnedJitFunction, AutodiffError> {
    tracing::debug!(
        graph_hash = graph.content_hash(),
        "Compiling computation graph to JIT function"
    );

    // Create a fresh Cranelift compiler for this compilation
    // This ensures complete isolation - no shared state between compilations
    // Use the config from the compilation graph
    let config = graph.config();
    let mut cranelift_compiler = ir_compiler::IrCraneliftCompiler::new(config);

    // Compile the graph directly (using reverse mode by default)
    let compiled_gradient = cranelift_compiler.compile(graph.ir_graph());

    // Get the JIT function and parameter count
    let jit_function = compiled_gradient.into_jit_function();
    let param_count = graph.ir_graph().num_parameters();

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
pub fn execute_function(function: &OwnedJitFunction, params: &[f64]) -> Result<ComputationResult, AutodiffError> {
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
pub fn compile_graph_forward(graph: &CompilationGraph) -> Result<OwnedJitFunction, AutodiffError> {
    tracing::debug!(
        graph_hash = graph.content_hash(),
        "Compiling computation graph to JIT function with forward-mode AD"
    );

    // Create a fresh Cranelift compiler for this compilation
    // Use the config from the compilation graph
    let config = graph.config();
    let mut cranelift_compiler = ir_compiler::IrCraneliftCompiler::new(config);

    // Compile the graph with forward mode
    let compiled_gradient = cranelift_compiler.compile_forward(graph.ir_graph());

    // Get the JIT function and parameter count
    let jit_function = compiled_gradient.into_jit_function();
    let param_count = graph.ir_graph().num_parameters();

    // Extract the module from the compiler
    let module = cranelift_compiler.into_module();

    Ok(OwnedJitFunction::new(jit_function, module, param_count))
}
