//! Backend code generation for automatic differentiation.
//!
//! This module contains all backend-specific code generation logic,
//! currently focused on Cranelift JIT compilation.

// Allow certain clippy warnings that are safe in this context
#![allow(
    clippy::arithmetic_side_effects,  // Mathematical operations are core to autodiff
    clippy::indexing_slicing,  // Array access is bounds-checked by construction
    // All unsafe blocks now have comprehensive safety documentation
)]

pub mod compiler;
pub mod distributions;
pub mod ir_compiler;
pub mod math;
pub mod native;
pub mod native_bridge;
pub mod native_math;
pub mod safe_ffi;
pub mod safety_helpers;

// Re-export main backend types
pub use compiler::{CompiledFunction, JitCompiler};
pub use ir_compiler::{DifferentiationMode, GraphCompiledGradient, IrCraneliftCompiler};
