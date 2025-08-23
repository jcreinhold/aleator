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
pub mod jit;
pub mod native;
pub mod pipeline;
pub mod runtime;
pub mod service;
pub mod shared;
pub mod signature;
pub mod tracing_config;
pub mod validation;

// Re-export main compilation interfaces
pub use config::{CompilerConfig, OptLevel, OptimizationConfig, SafetyConfig};
pub use jit::{DifferentiationMode, GraphCompiledGradient, IrCraneliftCompiler};
pub use shared::SufficientStats;
pub use shared::ir::{Constraint, Graph, NodeId, OpType};

// Re-export safe architecture components
pub use cache::{CacheConfig, CacheStatistics, EvictionPolicy, SmartCompilationCache, WeightedLruCache};
pub use execution::{ExecutionError, IsolatedExecutionContext, MemoryGuard};
pub use graph::{CompilationGraph, ComplexityScore, OptimizationMetadata};
pub use pipeline::{CompilationPipeline, PipelineConfig, PipelineStatistics, RetryConfig};
pub use service::{CompiledModel, SafeCompilationService, ServiceError};
pub use tracing_config::{TracingLevel, init_test_tracing, init_tracing};
pub use validation::{NaNPolicy, ParameterValidator, RangeConstraints, SafetyLevel, ValidationError};

// Re-export vertical slice architecture
pub use algorithms::forward_mode::{ForwardModeAlgorithm, ForwardModeConfig};
pub use algorithms::reverse_mode::{CompiledFunction, ReverseModeAlgorithm, ReverseModeConfig};
pub use algorithms::tape_based::{TapeBasedAlgorithm, TapeConfig};
pub use algorithms::{AlgorithmSelector, DifferentiationAlgorithm, ModelComplexity};
