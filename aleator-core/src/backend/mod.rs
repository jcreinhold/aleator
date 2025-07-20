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
//! ```
//! use aleator_core::backend::{ComputationBackend, NativeBackend};
//!
//! fn gaussian_log_pdf<B: ComputationBackend>(
//!     x: B::Scalar,
//!     mean: B::Scalar,
//!     std: B::Scalar,
//! ) -> B::Scalar {
//!     let z = B::div(&B::sub(&x, &mean), &std);
//!     let neg_half_z_squared = B::mul(&B::from_f64(-0.5), &B::mul(&z, &z));
//!     B::sub(
//!         &neg_half_z_squared,
//!         &B::add(
//!             &B::log(&std),
//!             &B::from_f64((2.0 * std::f64::consts::PI).sqrt().ln()),
//!         ),
//!     )
//! }
//! ```

#![allow(clippy::indexing_slicing)] // Tensor indexing is bounds-checked elsewhere

// Module structure
pub mod native;
pub mod native_old;
pub mod simple_tensor;
pub mod tensor;
pub mod traits;

#[cfg(feature = "burn-backend")]
pub mod burn;

pub mod adapters;
pub mod compute;
pub mod scalar;
pub mod tensor_ops;

// Re-exports
pub use native_old::NativeBackend; // Old implementation for compatibility
pub use tensor::TensorBackend;
pub use traits::ComputationBackend;

pub use compute::ComputeBackend;
pub use scalar::{IntoTensor, Scalar};
pub use tensor_ops::TensorOps;

// During migration, both old and new coexist
pub use adapters::{NewToOldAdapter, OldToNewAdapter};

// Type aliases for common backend configurations
/// Type alias for f64-based simple backend (default)
pub type NativeBackend64 = NativeBackend<f64>;

/// Type alias for f32-based simple backend (memory-efficient)
pub type NativeBackend32 = NativeBackend<f32>;

// Re-export the default f64 backend as NativeBackend for compatibility
// This is already done above, so NativeBackend without type parameter defaults to f64

#[cfg(feature = "burn-backend")]
pub use burn::BurnBackend;

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_simple_backend_edge_cases() {
        type SB = NativeBackend<f64>;
        let zero = SB::from_f64(0.0);
        let one = SB::from_f64(1.0);
        let inf = SB::from_f64(f64::INFINITY);
        let neg_inf = SB::from_f64(f64::NEG_INFINITY);
        let nan = SB::from_f64(f64::NAN);

        // Division by zero
        assert!(SB::to_f64(&SB::div(&one, &zero)).is_infinite());
        assert!(SB::to_f64(&SB::div(&one, &zero)) > 0.0);

        // Log of zero
        assert!(SB::to_f64(&SB::log(&zero)).is_infinite());
        assert!(SB::to_f64(&SB::log(&zero)) < 0.0);

        // Sqrt of negative
        let neg_one = SB::from_f64(-1.0);
        assert!(SB::is_nan(&SB::sqrt(&neg_one)));

        // Special value checks
        assert!(SB::is_finite(&one));
        assert!(!SB::is_finite(&inf));
        assert!(!SB::is_finite(&neg_inf));
        assert!(!SB::is_finite(&nan));
        assert!(SB::is_nan(&nan));
        assert!(!SB::is_nan(&one));

        // Min/max with NaN
        assert!(SB::is_nan(&SB::max(&nan, &one)));
        assert!(SB::is_nan(&SB::min(&nan, &one)));
    }

    #[test]
    fn test_simple_backend_special_functions() {
        type SB = NativeBackend<f64>;
        let small = SB::from_f64(1e-10);

        // log1p should be more accurate than log(1 + x) for small x
        let log1p_result = SB::to_f64(&SB::log1p(&small));
        let naive_result = SB::to_f64(&SB::log(&SB::add(&SB::from_f64(1.0), &small)));

        // Both should be close to the true value
        assert_relative_eq!(log1p_result, 1e-10, epsilon = 1e-15);
        assert_relative_eq!(naive_result, 1e-10, epsilon = 1e-10);

        // expm1 should be more accurate than exp(x) - 1 for small x
        let expm1_result = SB::to_f64(&SB::expm1(&small));
        assert_relative_eq!(expm1_result, 1e-10, epsilon = 1e-15);
    }

    #[test]
    fn test_simple_backend_fma() {
        type SB = NativeBackend<f64>;
        let a = SB::from_f64(2.0);
        let b = SB::from_f64(3.0);
        let c = SB::from_f64(4.0);

        assert_relative_eq!(SB::to_f64(&SB::fma(&a, &b, &c)), 10.0, epsilon = f64::EPSILON);
    }

    #[test]
    fn test_power_edge_cases() {
        type SB = NativeBackend<f64>;
        let zero = SB::from_f64(0.0);
        let one = SB::from_f64(1.0);
        let two = SB::from_f64(2.0);

        // 0^0 = 1 (following IEEE 754)
        assert_relative_eq!(SB::to_f64(&SB::pow(&zero, &zero)), 1.0, epsilon = f64::EPSILON);

        // x^0 = 1
        assert_relative_eq!(SB::to_f64(&SB::pow(&two, &zero)), 1.0, epsilon = f64::EPSILON);

        // 0^y = 0 for positive y
        assert_relative_eq!(SB::to_f64(&SB::pow(&zero, &two)), 0.0, epsilon = f64::EPSILON);

        // 1^x = 1 for any x
        assert_relative_eq!(SB::to_f64(&SB::pow(&one, &two)), 1.0, epsilon = f64::EPSILON);
    }

    // === Tensor Operation Tests ===

    #[test]
    fn test_scalars_to_tensor_conversion() {
        type SB = NativeBackend<f64>;
        let scalars = vec![1.0, 2.0, 3.0, 4.0];
        let tensor = SB::scalars_to_tensor(&scalars);
        assert_eq!(tensor.data, vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(tensor.shape, vec![4]);

        let back_to_scalars = SB::tensor_to_scalars(&tensor);
        assert_eq!(scalars, back_to_scalars);
    }

    #[test]
    fn test_broadcast_scalar() {
        type SB = NativeBackend<f64>;
        let scalar = 2.5;
        let tensor = SB::broadcast_scalar(&scalar, 4);
        let data = SB::tensor_to_scalars(&tensor);
        assert_eq!(data, vec![2.5, 2.5, 2.5, 2.5]);
        assert_eq!(SB::tensor_len(&tensor), 4);
    }

    #[test]
    fn test_tensor_arithmetic() {
        type SB = NativeBackend<f64>;
        let a = SB::scalars_to_tensor(&[1.0, 2.0, 3.0]);
        let b = SB::scalars_to_tensor(&[4.0, 5.0, 6.0]);

        // Addition
        let sum = SB::tensor_add(&a, &b);
        let sum_data = SB::tensor_to_scalars(&sum);
        assert_eq!(sum_data, vec![5.0, 7.0, 9.0]);

        // Multiplication
        let product = SB::tensor_mul(&a, &b);
        let product_data = SB::tensor_to_scalars(&product);
        assert_eq!(product_data, vec![4.0, 10.0, 18.0]);
    }

    #[test]
    fn test_tensor_scalar_operations() {
        type SB = NativeBackend<f64>;
        let tensor = SB::scalars_to_tensor(&[1.0, 2.0, 3.0]);
        let scalar = 2.0;

        // Scalar multiplication
        let scaled = SB::tensor_mul_scalar(&tensor, &scalar);
        let scaled_data = SB::tensor_to_scalars(&scaled);
        assert_eq!(scaled_data, vec![2.0, 4.0, 6.0]);

        // Scalar addition
        let shifted = SB::tensor_add_scalar(&tensor, &scalar);
        let shifted_data = SB::tensor_to_scalars(&shifted);
        assert_eq!(shifted_data, vec![3.0, 4.0, 5.0]);
    }

    #[test]
    fn test_tensor_reductions() {
        type SB = NativeBackend<f64>;
        let tensor = SB::scalars_to_tensor(&[1.0, 2.0, 3.0, 4.0]);
        let sum = SB::tensor_sum(&tensor);
        assert_relative_eq!(sum, 10.0, epsilon = f64::EPSILON);

        assert_eq!(SB::tensor_len(&tensor), 4);
    }

    #[test]
    fn test_tensor_transcendental() {
        type SB = NativeBackend<f64>;
        let tensor = SB::scalars_to_tensor(&[0.0, 1.0, 2.0]);

        // Exponential
        let exp_tensor = SB::tensor_exp(&tensor);
        let exp_data = SB::tensor_to_scalars(&exp_tensor);
        assert_relative_eq!(exp_data[0], 1.0, epsilon = 1e-10);
        assert_relative_eq!(exp_data[1], std::f64::consts::E, epsilon = 1e-10);
        assert_relative_eq!(exp_data[2], std::f64::consts::E.powi(2), epsilon = 1e-10);

        // Logarithm
        let log_input = SB::scalars_to_tensor(&[1.0, std::f64::consts::E, std::f64::consts::E.powi(2)]);
        let log_tensor = SB::tensor_log(&log_input);
        let log_data = SB::tensor_to_scalars(&log_tensor);
        assert_relative_eq!(log_data[0], 0.0, epsilon = 1e-10);
        assert_relative_eq!(log_data[1], 1.0, epsilon = 1e-10);
        assert_relative_eq!(log_data[2], 2.0, epsilon = 1e-10);
    }

    #[test]
    fn test_tensor_empty_and_single_element() {
        type SB = NativeBackend<f64>;
        // Empty tensor
        let empty = SB::scalars_to_tensor(&[]);
        assert_eq!(SB::tensor_len(&empty), 0);
        assert_relative_eq!(SB::tensor_sum(&empty), 0.0, epsilon = f64::EPSILON);

        // Single element
        let single = SB::scalars_to_tensor(&[42.0]);
        assert_eq!(SB::tensor_len(&single), 1);
        assert_relative_eq!(SB::tensor_sum(&single), 42.0, epsilon = f64::EPSILON);

        let doubled = SB::tensor_mul_scalar(&single, &2.0);
        let doubled_data = SB::tensor_to_scalars(&doubled);
        assert_relative_eq!(doubled_data[0], 84.0, epsilon = f64::EPSILON);
    }

    #[test]
    #[should_panic(expected = "Tensor shapes must match for addition")]
    fn test_tensor_dimension_mismatch_add() {
        type SB = NativeBackend<f64>;
        let a = SB::scalars_to_tensor(&[1.0, 2.0]);
        let b = SB::scalars_to_tensor(&[1.0, 2.0, 3.0]);
        SB::tensor_add(&a, &b);
    }

    #[test]
    #[should_panic(expected = "Tensor shapes must match for multiplication")]
    fn test_tensor_dimension_mismatch_mul() {
        type SB = NativeBackend<f64>;
        let a = SB::scalars_to_tensor(&[1.0, 2.0]);
        let b = SB::scalars_to_tensor(&[1.0, 2.0, 3.0]);
        SB::tensor_mul(&a, &b);
    }
}
