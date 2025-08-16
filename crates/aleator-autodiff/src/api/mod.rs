//! User-facing API for automatic differentiation.
//!
//! This module provides everything users need to write probabilistic models
//! with automatic differentiation support. It includes distributions, values,
//! and execution context.

pub mod context;
pub mod distributions;
pub mod values;

// Re-export commonly used items
pub use context::{ExecutionMode, GradientContext, GradientEngine};
pub use distributions::*;
pub use values::Value;
