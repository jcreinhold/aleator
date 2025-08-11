//! JIT compilation infrastructure for automatic differentiation.
//!
//! This module handles the trace-compile-execute pipeline, converting
//! probabilistic programs into optimized machine code for efficient
//! gradient computation.

pub mod compiler;
pub mod external_functions;
pub mod ir;
pub mod memory_layout;
pub mod trace;
