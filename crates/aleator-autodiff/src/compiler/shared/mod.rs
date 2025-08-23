//! Shared infrastructure for all differentiation slices.
//!
//! This module contains components that are used across multiple
//! differentiation strategies, promoting code reuse while maintaining
//! the independence of each slice.

pub mod codegen;
pub mod ir;
pub mod math;
// safety_helpers moved to jit/safety_helpers.rs
pub mod sufficient_stats;

// Re-export commonly used types
pub use ir::{Graph, Node, NodeId, OpType};
// MathFunction and SpecialFunction removed - use JIT math implementations
pub use sufficient_stats::SufficientStats;
