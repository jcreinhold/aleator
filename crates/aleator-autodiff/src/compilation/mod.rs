//! Pure compilation logic for automatic differentiation.
//!
//! This module handles the compilation of computation graphs into optimized
//! forms, without any execution logic. All data structures here are immutable
//! and safe to cache.

pub mod cache;
pub mod graph;
pub mod optimizer;
pub mod trace;

pub use cache::{CacheConfig, CacheStatistics, SmartCompilationCache as SmartCache};
pub use graph::{CompilationGraph, ComplexityScore, OptimizationMetadata};
pub use optimizer::{GraphOptimizer, OptimizationStats, OptimizerConfig};
pub use trace::{GraphTracer, OptimizationStats as TraceStats};
