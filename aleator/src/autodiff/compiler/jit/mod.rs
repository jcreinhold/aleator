//! Backend code generation for automatic differentiation.
//!
//! This module contains all backend-specific code generation logic,
//! currently focused on Cranelift JIT compilation.

pub mod distributions;
pub mod graph_compiler;
pub mod math;
pub mod native_bridge;
pub mod stack_slot_pool;

// Re-export main backend types
pub use graph_compiler::{CraneliftGraphCompiler, GraphCompiledGradient};
pub use stack_slot_pool::StackSlotPool;
