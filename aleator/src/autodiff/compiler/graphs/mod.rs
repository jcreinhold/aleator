//! Graph building and representation for automatic differentiation.
//!
//! This module provides the computation graph infrastructure, including
//! nodes, graphs, and builders for constructing computation graphs from
//! probabilistic programs.

pub mod builder;
pub mod debug;
pub mod errors;
pub mod graph;
pub mod nodes;
pub mod sufficient_stats;

// Re-export commonly used types
pub use builder::{CompiledGradient, Compiler};
pub use errors::{CompilationError, DirectAutodiffError, DirectResult, MathematicalError, RuntimeError, TraceError};
pub use graph::{ComputationGraph, GraphBuilder, GraphError, ModelComplexity};
pub use nodes::{Constraint, Distribution, Node, NodeId, OpType};
pub use sufficient_stats::SufficientStats;
