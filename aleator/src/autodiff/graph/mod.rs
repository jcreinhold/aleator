//! Computation graph-based automatic differentiation with native code compilation.
//!
//! This module implements a high-performance autodiff system that builds computation
//! graphs from probabilistic programs and compiles them to optimized machine code using Cranelift.
//!
//! ## Key Features
//!
//! - **Zero-overhead abstractions**: Direct compilation from trace to machine code
//! - **Safety-first design**: Optional mathematical safety checks and error handling
//! - **Batch optimization**: Efficient processing of multiple observations via sufficient statistics
//! - **Transform support**: Automatic differentiation through parameter transforms (exp, sigmoid)
//! - **Distribution coverage**: Support for Normal, Gamma, Beta, Bernoulli, Uniform, and Categorical distributions
//! - **Memory optimization**: Cache-friendly memory layouts and aligned data structures
//!
//! ## Architecture
//!
//! The graph compiler follows a clean pipeline:
//! 1. **Graph Construction**: Programs are recorded into a computation graph
//! 2. **Compilation**: The graph is compiled to Cranelift IR with gradient computations
//! 3. **Machine Code**: Cranelift optimizes and generates native machine code
//! 4. **Execution**: Fast gradient and log-probability evaluation
//!
//! ## Example Usage
//!
//! ```rust
//! use aleator::autodiff::graph::{DirectCompiler, DirectTrace, SafetyConfig};
//! use aleator_core::auto;
//!
//! // Create a trace for a simple Bayesian model
//! let mut trace = DirectTrace::new();
//! let mu_idx = trace.sample(auto(), "Normal", vec![0.0, 1.0], None);
//! trace.observe(auto(), "Normal", vec![mu_idx], 2.5);
//!
//! // Compile with safety checks enabled
//! let safety_config = SafetyConfig::default();
//! let mut compiler = DirectCompiler::with_safety_config(safety_config);
//! let compiled = compiler.compile(&trace);
//!
//! // Fast gradient computation
//! let params = vec![1.0];
//! let (log_prob, gradients) = compiled.compute(&params);
//! ```
//!
//! ## Safety and Performance
//!
//! The module provides configurable safety levels:
//! - `SafetyConfig::default()`: Full safety checks (recommended for development)
//! - `SafetyConfig::minimal_safety()`: Essential checks only
//! - `SafetyConfig::unsafe_fast()`: Maximum performance, minimal checks
//!
//! Safety checks include domain validation, overflow detection, and NaN propagation handling.

// Core graph infrastructure
pub mod graph;
pub mod graph_compiler;
pub mod lazy_program_converter;
pub mod node;
pub mod nuts_graph_adapter;
pub mod python_bridge;
pub mod recording;

// Core compilation infrastructure
pub mod compiler;
pub mod config;
pub mod context;
pub mod errors;
pub mod trace;

// Mathematical operations and safety
pub mod math;
pub mod safe_math;

// Distribution implementations
pub mod batch_distributions;
pub mod distributions;
pub mod sufficient_stats;

// Performance and configuration
pub mod optimizations;
pub mod program_recorder;

// High-level API exports
pub use compiler::{CompiledGradient, DirectCompiler};
pub use trace::DirectTrace;

// Graph infrastructure exports
pub use graph::{ComputationGraph, GraphBuilder, GraphError};
pub use graph_compiler::{GraphCompiledGradient, GraphCompiler};
pub use lazy_program_converter::LazyProgramConverter;
pub use node::{Constraint, Distribution, Node, NodeId, OpType};
pub use nuts_graph_adapter::{GraphNUTSAdapter, create_nuts_adapter_from_lazy_program};
pub use python_bridge::{LazyProgramToGraph, PythonOperation};
pub use recording::{RecordingContext, Value};

// Configuration and safety
pub use config::ErrorHandling as ConfigErrorHandling;
pub use config::{CompilerConfig, ConfigBuilder, MathematicalPrecision, MemoryStrategy};
pub use optimizations::OptimizationConfig;
pub use safe_math::SafetyConfig;

// Error handling
pub use errors::{CompilationError, DirectAutodiffError, DirectResult, MathematicalError, RuntimeError, TraceError};

// Batch processing
pub use sufficient_stats::SufficientStats;

// Context adapters for integration
pub use context::{DirectCompilerEngine, DirectContextAdapter};

// Program recording utilities
pub use program_recorder::{TracingContext, record_program_to_trace, record_program_with_dimension};
