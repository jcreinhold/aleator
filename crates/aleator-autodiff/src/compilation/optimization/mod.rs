//! Graph optimization passes.
//!
//! This module contains various optimization passes that can be applied
//! to computation graphs to improve performance.

pub mod cse;

pub use cse::CommonSubexpressionEliminator;
