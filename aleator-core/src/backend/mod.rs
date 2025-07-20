//! Computation backend abstractions for Aleator.
//!
//! This module provides a trait-based abstraction over numerical computation,
//! enabling future integration with automatic differentiation libraries while
//! keeping the current implementation simple and dependency-free.
//!
//! # Design Philosophy
//!
//! The backend abstraction serves two purposes:
//! 1. **Zero-cost abstraction** for simple f64 computations (current)
//! 2. **Future extensibility** for autodiff backends like Burn (planned)
//!
//! # Example
//!
//! ```ignore
//! use aleator_core::backend::{ComputeBackend, TensorOps, NativeBackend};
//!
//! fn gaussian_log_pdf<B: ComputeBackend>(
//!     backend: &B,
//!     x: &B::Tensor,
//!     mean: &B::Tensor,
//!     std: &B::Tensor,
//! ) -> B::Tensor {
//!     let diff = backend.sub(x, mean);
//!     let z = backend.div(&diff, std);
//!     let neg_half = backend.scalar(-0.5);
//!     let z_squared = backend.mul(&z, &z);
//!     let neg_half_z_squared = backend.mul(&neg_half, &z_squared);
//!     
//!     let log_std = backend.log(std);
//!     let log_2pi = backend.scalar((2.0 * std::f64::consts::PI).ln());
//!     let half = backend.scalar(0.5);
//!     let log_norm = backend.add(&log_std, &backend.mul(&half, &log_2pi));
//!     
//!     backend.sub(&neg_half_z_squared, &log_norm)
//! }
//! ```

#![allow(clippy::indexing_slicing)] // Tensor indexing is bounds-checked elsewhere

// Module structure
pub mod native;
pub mod simple_tensor;
// Temporarily disable tensor module until migration is complete
// pub mod tensor;

#[cfg(feature = "burn-backend")]
pub mod burn;

pub mod compute;
pub mod scalar;
pub mod tensor_ops;

// Re-exports for the new unified backend system
pub use compute::ComputeBackend;
pub use scalar::{IntoTensor, Scalar};
pub use tensor_ops::TensorOps;
// Temporarily disable TensorBackend until migration is complete
// pub use tensor::TensorBackend;
pub use native::NativeBackend;

#[cfg(feature = "burn-backend")]
pub use burn::BurnBackend;

// Tests for backend functionality are in their respective modules

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_backend_traits() {
        // Test that our new traits are accessible
        fn _assert_compute_backend<T: ComputeBackend>() {}
        fn _assert_tensor_ops<T: TensorOps>() {}

        // These should compile without warnings
        _assert_compute_backend::<NativeBackend<f64>>();
        _assert_tensor_ops::<NativeBackend<f64>>();
    }
}
