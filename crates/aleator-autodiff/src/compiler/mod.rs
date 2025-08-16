//! Complete compilation pipeline for automatic differentiation.
//!
//! This module transforms probabilistic programs into optimized machine code
//! through a multi-stage compilation process: graph building, optimization,
//! and JIT compilation to native code.

pub mod config;
pub mod graphs;
pub mod jit;
pub mod native;

// Re-export main compilation interfaces
pub use config::{CompilerConfig, OptLevel, OptimizationConfig, SafetyConfig};
pub use graphs::{CompiledGradient, Compiler, ComputationGraph, GraphBuilder, GraphError};
pub use graphs::{Constraint, Node, NodeId, OpType, SufficientStats};
pub use jit::{CraneliftGraphCompiler as CraneliftCompiler, GraphCompiledGradient as CraneliftCompiledGradient};
