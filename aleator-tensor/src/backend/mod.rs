//! Tensor computation backend abstractions.
//!
//! This module provides the backend infrastructure for gradient-based
//! inference algorithms like HMC. For scalar-only probabilistic
//! programming, use aleator-core directly.

pub mod burn;
pub mod compute;
pub mod float_type;
pub mod into_scalar;
pub mod tensor_ops;

pub use burn::{BurnBackend, GradientBackend};
pub use compute::ComputeBackend;
pub use float_type::AleatorFloat;
pub use into_scalar::IntoScalar;
pub use tensor_ops::TensorOps;

/// Warning helper for migration
pub fn warn_if_scalar_only() {
    eprintln!(
        "Warning: You're using tensor backend for scalar operations. \
         Consider using aleator_core::Context for 100x speedup."
    );
}
