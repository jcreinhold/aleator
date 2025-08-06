//! Parameter space transformations for constrained distributions.
//!
//! Handles automatic transformations between constrained and unconstrained
//! parameter spaces, including Jacobian adjustments for correct gradients.

pub mod context;
pub mod implementations;

// Re-export main types
pub use context::TransformContextExt;
pub use implementations::{ConstrainedParameter, TransformType};
