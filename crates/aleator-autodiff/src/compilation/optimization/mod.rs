//! Graph optimization framework.
//!
//! This module provides a composable optimization system that transforms
//! computation graphs to enable efficient inference.
//!
//! # Architecture
//!
//! The system uses a pass-based architecture where each optimization is a
//! pure function that transforms graphs while preserving semantics.
//!
//! # Organization
//!
//! All optimization passes are self-contained in `passes/` subdirectory.
//! Each complex optimization has its own module directory with all related
//! logic co-located. The path IS the documentation:
//! - `passes/marginalization/` - I marginalize discrete variables
//! - `passes/conjugate_collapse/` - I collapse conjugate prior-posterior pairs
//! - `passes/sufficient_statistics/` - I compress IID observations

// Optimization passes (self-contained modules)
pub mod passes;

// Graph optimizer framework
pub mod graph_optimizer;

// Re-export main types for convenience
// pub use passes::algebraic_simplification::cse::CommonSubexpressionEliminator;
