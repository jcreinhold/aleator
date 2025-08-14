//! Backend code generation for automatic differentiation.
//!
//! This module contains all backend-specific code generation logic,
//! currently focused on Cranelift JIT compilation.

pub mod batch_distributions;
pub mod distributions;
pub mod graph_compiler;
pub mod math;

// Re-export main backend types
pub use graph_compiler::{CraneliftGraphCompiler, GraphCompiledGradient};

// Compatibility aliases
pub type CraneliftCompiledGradient = GraphCompiledGradient;
pub type CraneliftCompiler = CraneliftGraphCompiler;
