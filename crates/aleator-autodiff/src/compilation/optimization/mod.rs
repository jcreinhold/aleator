//! Graph optimization framework.
//!
//! This module provides a composable optimization system that transforms
//! computation graphs to enable efficient inference.
//!
//! # Architecture
//!
//! The system uses a pass-based architecture where each optimization is a
//! pure function that transforms graphs while preserving semantics.

// Legacy modules (to be migrated or removed)
pub mod conjugacy_db;
pub mod cse;
pub mod discrete_analysis;
pub mod marginalization;

// New optimization passes
pub mod passes;

// New graph optimizer framework
pub mod graph_optimizer;

// Integration tests
#[cfg(test)]
mod marginalization_integration_tests;

pub use cse::CommonSubexpressionEliminator;
