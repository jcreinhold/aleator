//! High-performance automatic differentiation with JIT compilation.
//!
//! This module provides a streamlined autodiff system that compiles probabilistic
//! programs directly to optimized machine code using Cranelift JIT.
//!
//! ## Key Features
//!
//! - **JIT Compilation**: Direct compilation to native machine code for maximum performance
//! - **High Accuracy**: Mathematical operations accurate to 10-12 decimal places
//! - **Batch Processing**: Efficient handling of multiple observations via sufficient statistics
//! - **Transform Support**: Automatic differentiation through parameter transforms (exp, sigmoid)
//! - **Rich Distributions**: Normal, Gamma, Beta, Bernoulli, Uniform, and Categorical
//! - **Optimized Memory**: Cache-aligned layouts for efficient computation
//!
//! ## Architecture
//!
//! The compiler uses a straightforward pipeline:
//! 1. **Trace Recording**: Operations are recorded into a linearized trace
//! 2. **JIT Compilation**: The trace is compiled to optimized machine code
//! 3. **Execution**: Fast evaluation of log-probabilities and gradients
//!
//! ## Example Usage
//!
//! ```rust,no_run
//! use aleator::autodiff::graph::{GraphBuilder, Compiler, Constraint};
//!
//! // Build a computation graph for a Bayesian model
//! let mut builder = GraphBuilder::new();
//! let mu = builder.parameter_simple(0, Constraint::Unconstrained);
//! // Add operations using the graph builder
//! // Note: observe_normal is not directly available, would need to be added manually
//! let graph = builder.build().unwrap();
//!
//! // Compile to machine code
//! let mut compiler = Compiler::new();
//! let compiled = compiler.compile(&graph).unwrap();
//!
//! // Compute gradients
//! let params = vec![1.0];
//! let (log_prob, gradients) = compiled.compute(&params);
//! ```
//!
//! ## Configuration
//!
//! The compiler supports different optimization levels:
//! - `CompilerConfig::fast()`: Maximum performance (default)
//! - `CompilerConfig::safe()`: Includes safety checks for debugging
//! - `CompilerConfig::balanced()`: Good performance with safety checks

// Core graph infrastructure
pub mod compiler;
pub mod compiler_config;
pub mod errors;
#[allow(clippy::module_inception)] // Graph module contains the main graph implementation
pub mod graph;
pub mod node;
pub mod sufficient_stats;

// Organized subdirectories
pub mod backend;
pub mod integration;

// High-level API exports
pub use backend::{CraneliftGraphCompiler as CraneliftCompiler, GraphCompiledGradient as CraneliftCompiledGradient};

// Graph infrastructure exports
pub use compiler::{CompiledGradient, Compiler};
pub use graph::{ComputationGraph, GraphBuilder, GraphError};
pub use node::{Constraint, Distribution, Node, NodeId, OpType};

// Integration exports for NUTS and Python bindings
pub use integration::{LazyProgramConverter, NUTSAdapter, create_nuts_adapter_from_lazy_program};
pub use integration::{LazyProgramToGraph, PythonOperation};
pub use integration::{
    TracingContext, record_program_to_graph, record_program_to_trace, record_program_with_dimension,
};

// Configuration exports
pub use compiler_config::{CompilerConfig, OptLevel};
// Re-export backward compatibility aliases from compiler_config
pub use compiler_config::{OptimizationConfig, SafetyConfig};

// Error handling and utilities
pub use errors::{CompilationError, DirectAutodiffError, DirectResult, MathematicalError, RuntimeError, TraceError};
pub use sufficient_stats::SufficientStats;
