//! JIT compilation infrastructure for automatic differentiation.
//!
//! This module handles the trace-compile-execute pipeline, converting
//! probabilistic programs into optimized machine code for efficient
//! gradient computation.

pub mod compiler;
pub mod ir;
pub mod trace;

// New graph-based compilation infrastructure
pub mod compiled_gradient;
pub mod cranelift_translator;
pub mod engine; // Refactored autodiff_engine as directory module
pub mod graph;
pub mod graph_builder;
pub mod graph_evaluator;
pub mod graph_optimizer;
pub mod integration_bridge;
pub mod memory_layout;
pub mod trace_to_graph;
