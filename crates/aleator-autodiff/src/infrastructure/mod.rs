//! Infrastructure and utilities for automatic differentiation.
//!
//! This module provides supporting infrastructure including error handling,
//! debugging utilities, and other cross-cutting concerns.

pub mod debug;
pub mod errors;

// Re-export commonly used types
pub use debug::{ErrorContext, MathErrorKind};
pub use errors::{AutodiffError, AutodiffResult};
