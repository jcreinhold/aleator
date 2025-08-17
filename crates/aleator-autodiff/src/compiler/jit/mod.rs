//! Backend code generation for automatic differentiation.
//!
//! This module contains all backend-specific code generation logic,
//! currently focused on Cranelift JIT compilation.

// Allow certain clippy warnings that are safe in this context
#![allow(
    clippy::arithmetic_side_effects,  // Mathematical operations are core to autodiff
    clippy::indexing_slicing,  // Array access is bounds-checked by construction
    clippy::undocumented_unsafe_blocks,  // JIT compilation requires unsafe by nature
)]

pub mod distributions;
pub mod graph_compiler;
pub mod math;
pub mod native_bridge;
pub mod stack_slot_pool;

// Re-export main backend types
pub use graph_compiler::{CraneliftGraphCompiler, GraphCompiledGradient};
pub use stack_slot_pool::StackSlotPool;
