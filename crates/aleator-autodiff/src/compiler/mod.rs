//! Complete compilation pipeline for automatic differentiation.
//!
//! This module transforms probabilistic programs into optimized machine code
//! through a multi-stage compilation process: graph building, optimization,
//! and JIT compilation to native code.
//!
//! # Architecture
//!
//! The compiler is organized into vertical slices, where each slice represents
//! a complete differentiation strategy from model to gradients. This makes
//! the architecture "screamingly obvious" - you can understand any differentiation
//! method by looking at its slice in isolation.

pub mod config;
pub mod graphs;
pub mod jit;
pub mod native;
pub mod shared;
pub mod slices;

// Re-export main compilation interfaces
pub use config::{CompilerConfig, OptLevel, OptimizationConfig, SafetyConfig};
pub use graphs::{CompiledGradient, Compiler, ComputationGraph, GraphBuilder, GraphError};
pub use graphs::{Constraint, Node, NodeId, OpType, SufficientStats};
pub use jit::{CraneliftGraphCompiler as CraneliftCompiler, GraphCompiledGradient as CraneliftCompiledGradient};

// Re-export vertical slice architecture
pub use slices::{DifferentiationSlice, ModelComplexity, SliceSelector};
pub use slices::tape_based::{TapeBasedSlice, TapeConfig};
pub use slices::reverse_mode::{ReverseModeSlice, ReverseModeConfig};
