//! Immutable compilation graphs for safe caching.
//!
//! This module provides the `CompilationGraph` data structure that contains
//! all the expensive compilation work (optimization, IR generation) in a
//! pure, immutable form that can be safely cached and shared.
//!
//! # Design Philosophy
//!
//! Following "Simple Made Easy" principles:
//! - **Simple**: Pure data structure with no side effects
//! - **Not Complected**: Compilation work separate from execution contexts
//! - **Deep Module**: Complex optimization hidden behind simple data structure

pub mod compilation_graph;

pub use compilation_graph::{CompilationGraph, ComplexityScore, OptimizationMetadata};
