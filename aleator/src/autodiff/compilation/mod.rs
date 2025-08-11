//! JIT compilation infrastructure for automatic differentiation.
//!
//! This module handles the trace-compile-execute pipeline, converting
//! probabilistic programs into optimized machine code for efficient
//! gradient computation.

pub mod compiler;
pub mod ir;
pub mod trace;

// Re-export the main Compiler type for convenience
pub use compiler::Compiler;
