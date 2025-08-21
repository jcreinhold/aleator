//! Shared infrastructure for all differentiation slices.
//!
//! This module contains components that are used across multiple
//! differentiation strategies, promoting code reuse while maintaining
//! the independence of each slice.

pub mod codegen;
pub mod ir;
pub mod math;
pub mod safety_helpers;
pub mod sufficient_stats;

// Re-export commonly used types
pub use ir::{Graph, Node, NodeId, OpType};
pub use math::{MathFunction, SpecialFunction};
pub use sufficient_stats::SufficientStats;
