//! JIT compilation infrastructure for automatic differentiation.
//!
//! This module handles the trace-compile-execute pipeline, converting
//! probabilistic programs into optimized machine code for efficient
//! gradient computation.

pub mod trace;

// Graph-based compilation infrastructure
pub mod compiled_gradient;
pub mod cranelift_translator;
pub mod distributions;
pub mod engine; // Refactored autodiff_engine as directory module
pub mod external_functions; // C ABI wrappers for gradient_math functions
pub mod graph;
pub mod graph_builder;
pub mod graph_evaluator;
pub mod graph_optimizer;
pub mod integration_bridge;
pub mod memory_layout;
pub mod trace_to_graph;
