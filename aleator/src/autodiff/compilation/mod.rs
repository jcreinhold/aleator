//! JIT compilation infrastructure for automatic differentiation.
//!
//! This module handles the trace-compile-execute pipeline, converting
//! probabilistic programs into optimized machine code for efficient
//! gradient computation.

pub mod compiler;
pub mod ir;
pub mod operations;
pub mod platform;
pub mod trace;
