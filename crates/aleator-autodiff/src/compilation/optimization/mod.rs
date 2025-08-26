//! Graph optimization passes.
//!
//! This module contains various optimization passes that can be applied
//! to computation graphs to improve performance.

pub mod conjugacy_db;
pub mod cse;
pub mod discrete_analysis;
pub mod marginalization;

// Integration tests are kept as unit tests to maintain deep module principle
#[cfg(test)]
mod marginalization_integration_tests;

pub use cse::CommonSubexpressionEliminator;
