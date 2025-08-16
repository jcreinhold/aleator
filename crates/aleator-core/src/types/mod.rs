//! Shared foundational types for aleator.
//!
//! This module contains only the absolute minimum shared types that multiple
//! capabilities need. It intentionally does NOT contain algorithm-specific
//! types like `InferenceError` or `InferenceResult` - those belong in the
//! algorithm modules themselves.

pub mod error;
pub mod traits;

pub use error::ContextError;
pub use traits::{Context, Program};
