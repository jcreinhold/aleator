//! Infrastructure and utilities for automatic differentiation.
//!
//! This module provides supporting infrastructure including error handling,
//! debugging utilities, configuration, and shared data structures.

pub mod cache;
pub mod config;
pub mod debug;
pub mod errors;
pub mod ir;
pub mod math;
pub mod signature;
pub mod stats;
pub mod tracing;

// Re-export commonly used types
pub use debug::{ErrorContext, MathErrorKind};
pub use errors::{AutodiffError, AutodiffResult};
