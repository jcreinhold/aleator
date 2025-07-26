//! Tensor and gradient support for Aleator.
//!
//! This crate provides advanced functionality for users who need:
//! - Automatic differentiation
//! - Tensor operations
//! - Gradient-based inference (HMC, NUTS)
//!
//! For most probabilistic programming tasks, aleator-core's
//! scalar API will be 10-100x faster.
//!
//! # Performance Warning
//!
//! Tensor abstractions add significant overhead for scalar operations:
//! - Scalar wrapping: ~100ns
//! - Virtual dispatch: ~50ns
//! - Box allocation: ~150ns
//! - Total overhead: ~320ns per operation
//!
//! Only use this crate when you actually need gradients or tensor operations.

pub mod address;
pub mod backend;
pub mod context;
pub mod distributions;
pub mod inference;
pub mod sampling;
pub mod ziggurat_tables;

// Compatibility exports
pub use backend::{BurnBackend, ComputeBackend, TensorOps};
pub use context::{Context, MCMCContext};
pub use inference::{HMC, HMCConfig};

// Helper for migration
pub fn warn_if_scalar_only() {
    eprintln!(
        "Warning: You're using tensor backend for scalar operations. \
         Consider using aleator_core::Context for 100x speedup."
    );
}
