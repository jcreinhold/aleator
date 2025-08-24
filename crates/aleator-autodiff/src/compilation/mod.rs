//! Pure compilation logic for automatic differentiation.
//!
//! This module handles the compilation of computation graphs into optimized
//! forms, without any execution logic. All data structures here are immutable
//! and safe to cache.

pub(crate) mod cache;
pub(crate) mod graph;
pub(crate) mod optimizer;
pub(crate) mod trace;

pub(crate) use cache::{CacheConfig, CompilationCache};
pub(crate) use graph::{CompilationGraph, OptimizationMetadata};
pub(crate) use optimizer::{GraphOptimizer, OptimizerConfig};
pub(crate) use trace::GraphTracer;
