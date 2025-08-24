//! Pure compilation logic for automatic differentiation.
//!
//! This module handles the compilation of computation graphs into optimized
//! forms, without any execution logic.

pub mod graph;
pub mod optimizer;
pub mod trace;

pub use graph::{CompilationGraph, OptimizationMetadata};
pub use optimizer::GraphOptimizer;
