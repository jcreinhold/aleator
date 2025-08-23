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

pub mod algorithms;
pub mod cache;
pub mod config;
pub mod execution;
pub mod graph;
// jit moved to top-level jit/ module
pub mod native;
pub mod pipeline;
// runtime module removed - dangerous memory pools eliminated
pub mod service;
pub mod shared;
pub mod signature;
pub mod tracing_config;
pub mod validation;

// Re-export main compilation interfaces
pub use config::{CompilerConfig, OptLevel, OptimizationConfig, SafetyConfig};
pub use crate::jit::{DifferentiationMode, GraphCompiledGradient, IrCraneliftCompiler};
pub use shared::SufficientStats;
pub use shared::ir::{Constraint, Graph, NodeId, OpType};

// Legacy re-exports - most functionality moved to new architecture
pub use cache::{EvictionPolicy, WeightedLruCache};
pub use pipeline::{CompilationPipeline, PipelineConfig, PipelineStatistics, RetryConfig};
pub use service::{CompiledModel, SafeCompilationService, ServiceError};
pub use tracing_config::{TracingLevel, init_test_tracing, init_tracing};

// Re-export from new architecture locations
pub use crate::compilation::{CacheConfig, CacheStatistics, CompilationGraph, GraphOptimizer, GraphTracer, OptimizationStats, OptimizerConfig, SmartCache as SmartCompilationCache};
pub use crate::compilation::graph::{ComplexityScore, OptimizationMetadata};
pub use crate::execution::{ExecutionError, GradientExecutor, IsolatedExecutionContext, MemoryGuard, ParameterValidator, ValidationError};
pub use crate::execution::validator::{NaNPolicy, RangeConstraints, SafetyLevel};
pub use crate::jit::{CompiledFunction, JitCompiler};
pub use crate::api::reverse_mode::{ReverseModeAlgorithm, ReverseModeConfig};
pub use crate::api::reverse_mode::ReverseModeAlgorithm as ReverseMode; // Alias for compatibility
