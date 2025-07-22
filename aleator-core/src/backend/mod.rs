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
//! ```rust
//! use aleator_core::backend::{ComputeBackend, TensorOps, NativeBackend, IntoScalar};
//! use aleator_core::backend::float_type::AleatorFloat;
//!
//! fn gaussian_log_pdf<B: ComputeBackend>(
//!     backend: &B,
//!     x: &B::Tensor,
//!     mean: &B::Tensor,
//!     std: &B::Tensor,
//! ) -> B::Tensor
//! where
//!     f64: IntoScalar<B>,
//! {
//!     let diff = backend.sub(x, mean);
//!     let z = backend.div(&diff, std);
//!     let neg_half = backend.scalar((-0.5).into_scalar());
//!     let z_squared = backend.mul(&z, &z);
//!     let neg_half_z_squared = backend.mul(&neg_half, &z_squared);
//!
//!     let log_std = backend.log(std);
//!     let log_2pi = backend.scalar(((2.0 * std::f64::consts::PI).ln()).into_scalar());
//!     let half = backend.scalar((0.5).into_scalar());
//!     let log_norm = backend.add(&log_std, &backend.mul(&half, &log_2pi));
//!
//!     backend.sub(&neg_half_z_squared, &log_norm)
//! }
//!
//! // Example usage
//! let backend = NativeBackend::<f64>::new();
//! let x = backend.scalar(1.0);
//! let mean = backend.scalar(0.0);
//! let std = backend.scalar(1.0);
//! let log_pdf = gaussian_log_pdf(&backend, &x, &mean, &std);
//! // Standard normal at x=1: log(1/√(2π)) - 0.5 ≈ -1.4189
//! assert!((log_pdf.as_scalar() - (-1.4189385332046727)).abs() < 1e-10);
//! ```

#![allow(clippy::indexing_slicing)] // Tensor indexing is bounds-checked elsewhere

// Module structure
pub mod compute;
pub mod float_type;
pub mod into_scalar;
pub mod native;
pub mod scalar;
pub mod tensor_ops;

#[cfg(feature = "burn-backend")]
pub mod burn;

// Re-exports for the unified backend system
pub use compute::ComputeBackend;
pub use into_scalar::IntoScalar;
pub use native::NativeBackend;
pub use scalar::{IntoTensor, Scalar};
pub use tensor_ops::TensorOps;

#[cfg(feature = "burn-backend")]
pub use burn::BurnBackend;

// Tests for backend functionality are in their respective modules

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_backend_traits() {
        use crate::backend::native::SimpleTensor;

        // Test that our new traits are accessible
        fn assert_compute_backend<T: ComputeBackend>() {}
        fn assert_tensor_ops<T: TensorOps>() {}

        // These should compile without warnings
        assert_compute_backend::<NativeBackend<f64>>();
        assert_tensor_ops::<SimpleTensor<f64>>();
    }
}
