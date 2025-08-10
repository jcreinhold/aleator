//! JIT compilation infrastructure for automatic differentiation.
//!
//! This module handles the trace-compile-execute pipeline, converting
//! probabilistic programs into optimized machine code for efficient
//! gradient computation.

pub mod compiler;
pub mod ir;
pub mod trace;

// New graph-based compilation infrastructure
pub mod autodiff_engine;
pub mod graph;
pub mod graph_builder;
pub mod graph_evaluator;
pub mod trace_to_graph;
