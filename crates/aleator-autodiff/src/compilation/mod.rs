//! Pure compilation logic for automatic differentiation.
//!
//! This module handles the compilation of computation graphs into optimized
//! forms, without any execution logic.

pub mod graph;
pub mod optimization;
pub mod optimizer;
pub mod role_analyzer;

pub use graph::CompilationGraph;
pub use optimizer::GraphOptimizer;
