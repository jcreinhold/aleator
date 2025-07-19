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
//! use aleator_core::backend::{ComputationBackend, SimpleBackend};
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
#[cfg(test)]
mod proptest;
pub mod simple;
pub mod simple_tensor;
pub mod tensor;
pub mod traits;

#[cfg(feature = "burn-backend")]
pub mod burn;

// Re-exports
pub use simple::SimpleBackend;
pub use tensor::TensorBackend;
pub use traits::ComputationBackend;

#[cfg(feature = "burn-backend")]
pub use burn::BurnBackend;

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_simple_backend_edge_cases() {
        let zero = SimpleBackend::from_f64(0.0);
        let one = SimpleBackend::from_f64(1.0);
        let inf = SimpleBackend::from_f64(f64::INFINITY);
        let neg_inf = SimpleBackend::from_f64(f64::NEG_INFINITY);
        let nan = SimpleBackend::from_f64(f64::NAN);

        // Division by zero
        assert!(SimpleBackend::to_f64(&SimpleBackend::div(&one, &zero)).is_infinite());
        assert!(SimpleBackend::to_f64(&SimpleBackend::div(&one, &zero)) > 0.0);

        // Log of zero
        assert!(SimpleBackend::to_f64(&SimpleBackend::log(&zero)).is_infinite());
        assert!(SimpleBackend::to_f64(&SimpleBackend::log(&zero)) < 0.0);

        // Sqrt of negative
        let neg_one = SimpleBackend::from_f64(-1.0);
        assert!(SimpleBackend::is_nan(&SimpleBackend::sqrt(&neg_one)));

        // Special value checks
        assert!(SimpleBackend::is_finite(&one));
        assert!(!SimpleBackend::is_finite(&inf));
        assert!(!SimpleBackend::is_finite(&neg_inf));
        assert!(!SimpleBackend::is_finite(&nan));
        assert!(SimpleBackend::is_nan(&nan));
        assert!(!SimpleBackend::is_nan(&one));

        // Min/max with NaN
        assert!(SimpleBackend::is_nan(&SimpleBackend::max(&nan, &one)));
        assert!(SimpleBackend::is_nan(&SimpleBackend::min(&nan, &one)));
    }

    #[test]
    fn test_simple_backend_special_functions() {
        let small = SimpleBackend::from_f64(1e-10);

        // log1p should be more accurate than log(1 + x) for small x
        let log1p_result = SimpleBackend::to_f64(&SimpleBackend::log1p(&small));
        let naive_result = SimpleBackend::to_f64(&SimpleBackend::log(&SimpleBackend::add(
            &SimpleBackend::from_f64(1.0),
            &small,
        )));

        // Both should be close to the true value
        assert_relative_eq!(log1p_result, 1e-10, epsilon = 1e-15);
        assert_relative_eq!(naive_result, 1e-10, epsilon = 1e-10);

        // expm1 should be more accurate than exp(x) - 1 for small x
        let expm1_result = SimpleBackend::to_f64(&SimpleBackend::expm1(&small));
        assert_relative_eq!(expm1_result, 1e-10, epsilon = 1e-15);
    }

    #[test]
    fn test_simple_backend_fma() {
        let a = SimpleBackend::from_f64(2.0);
        let b = SimpleBackend::from_f64(3.0);
        let c = SimpleBackend::from_f64(4.0);

        assert_relative_eq!(
            SimpleBackend::to_f64(&SimpleBackend::fma(&a, &b, &c)),
            10.0,
            epsilon = f64::EPSILON
        );
    }

    #[test]
    fn test_power_edge_cases() {
        let zero = SimpleBackend::from_f64(0.0);
        let one = SimpleBackend::from_f64(1.0);
        let two = SimpleBackend::from_f64(2.0);

        // 0^0 = 1 (following IEEE 754)
        assert_relative_eq!(
            SimpleBackend::to_f64(&SimpleBackend::pow(&zero, &zero)),
            1.0,
            epsilon = f64::EPSILON
        );

        // x^0 = 1
        assert_relative_eq!(
            SimpleBackend::to_f64(&SimpleBackend::pow(&two, &zero)),
            1.0,
            epsilon = f64::EPSILON
        );

        // 0^y = 0 for positive y
        assert_relative_eq!(
            SimpleBackend::to_f64(&SimpleBackend::pow(&zero, &two)),
            0.0,
            epsilon = f64::EPSILON
        );

        // 1^x = 1 for any x
        assert_relative_eq!(
            SimpleBackend::to_f64(&SimpleBackend::pow(&one, &two)),
            1.0,
            epsilon = f64::EPSILON
        );
    }

    // === Tensor Operation Tests ===

    #[test]
    fn test_scalars_to_tensor_conversion() {
        let scalars = vec![1.0, 2.0, 3.0, 4.0];
        let tensor = SimpleBackend::scalars_to_tensor(&scalars);
        assert_eq!(tensor.data, vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(tensor.shape, vec![4]);

        let back_to_scalars = SimpleBackend::tensor_to_scalars(&tensor);
        assert_eq!(scalars, back_to_scalars);
    }

    #[test]
    fn test_broadcast_scalar() {
        let scalar = 2.5;
        let tensor = SimpleBackend::broadcast_scalar(&scalar, 4);
        let data = SimpleBackend::tensor_to_scalars(&tensor);
        assert_eq!(data, vec![2.5, 2.5, 2.5, 2.5]);
        assert_eq!(SimpleBackend::tensor_len(&tensor), 4);
    }

    #[test]
    fn test_tensor_arithmetic() {
        let a = SimpleBackend::scalars_to_tensor(&[1.0, 2.0, 3.0]);
        let b = SimpleBackend::scalars_to_tensor(&[4.0, 5.0, 6.0]);

        // Addition
        let sum = SimpleBackend::tensor_add(&a, &b);
        let sum_data = SimpleBackend::tensor_to_scalars(&sum);
        assert_eq!(sum_data, vec![5.0, 7.0, 9.0]);

        // Multiplication
        let product = SimpleBackend::tensor_mul(&a, &b);
        let product_data = SimpleBackend::tensor_to_scalars(&product);
        assert_eq!(product_data, vec![4.0, 10.0, 18.0]);
    }

    #[test]
    fn test_tensor_scalar_operations() {
        let tensor = SimpleBackend::scalars_to_tensor(&[1.0, 2.0, 3.0]);
        let scalar = 2.0;

        // Scalar multiplication
        let scaled = SimpleBackend::tensor_mul_scalar(&tensor, &scalar);
        let scaled_data = SimpleBackend::tensor_to_scalars(&scaled);
        assert_eq!(scaled_data, vec![2.0, 4.0, 6.0]);

        // Scalar addition
        let shifted = SimpleBackend::tensor_add_scalar(&tensor, &scalar);
        let shifted_data = SimpleBackend::tensor_to_scalars(&shifted);
        assert_eq!(shifted_data, vec![3.0, 4.0, 5.0]);
    }

    #[test]
    fn test_tensor_reductions() {
        let tensor = SimpleBackend::scalars_to_tensor(&[1.0, 2.0, 3.0, 4.0]);
        let sum = SimpleBackend::tensor_sum(&tensor);
        assert_relative_eq!(sum, 10.0, epsilon = f64::EPSILON);

        assert_eq!(SimpleBackend::tensor_len(&tensor), 4);
    }

    #[test]
    fn test_tensor_transcendental() {
        let tensor = SimpleBackend::scalars_to_tensor(&[0.0, 1.0, 2.0]);

        // Exponential
        let exp_tensor = SimpleBackend::tensor_exp(&tensor);
        let exp_data = SimpleBackend::tensor_to_scalars(&exp_tensor);
        assert_relative_eq!(exp_data[0], 1.0, epsilon = 1e-10);
        assert_relative_eq!(exp_data[1], std::f64::consts::E, epsilon = 1e-10);
        assert_relative_eq!(exp_data[2], std::f64::consts::E.powi(2), epsilon = 1e-10);

        // Logarithm
        let log_input = SimpleBackend::scalars_to_tensor(&[1.0, std::f64::consts::E, std::f64::consts::E.powi(2)]);
        let log_tensor = SimpleBackend::tensor_log(&log_input);
        let log_data = SimpleBackend::tensor_to_scalars(&log_tensor);
        assert_relative_eq!(log_data[0], 0.0, epsilon = 1e-10);
        assert_relative_eq!(log_data[1], 1.0, epsilon = 1e-10);
        assert_relative_eq!(log_data[2], 2.0, epsilon = 1e-10);
    }

    #[test]
    fn test_tensor_empty_and_single_element() {
        // Empty tensor
        let empty = SimpleBackend::scalars_to_tensor(&[]);
        assert_eq!(SimpleBackend::tensor_len(&empty), 0);
        assert_relative_eq!(SimpleBackend::tensor_sum(&empty), 0.0, epsilon = f64::EPSILON);

        // Single element
        let single = SimpleBackend::scalars_to_tensor(&[42.0]);
        assert_eq!(SimpleBackend::tensor_len(&single), 1);
        assert_relative_eq!(SimpleBackend::tensor_sum(&single), 42.0, epsilon = f64::EPSILON);

        let doubled = SimpleBackend::tensor_mul_scalar(&single, &2.0);
        let doubled_data = SimpleBackend::tensor_to_scalars(&doubled);
        assert_relative_eq!(doubled_data[0], 84.0, epsilon = f64::EPSILON);
    }

    #[test]
    #[should_panic(expected = "Tensor shapes must match for addition")]
    fn test_tensor_dimension_mismatch_add() {
        let a = SimpleBackend::scalars_to_tensor(&[1.0, 2.0]);
        let b = SimpleBackend::scalars_to_tensor(&[1.0, 2.0, 3.0]);
        SimpleBackend::tensor_add(&a, &b);
    }

    #[test]
    #[should_panic(expected = "Tensor shapes must match for multiplication")]
    fn test_tensor_dimension_mismatch_mul() {
        let a = SimpleBackend::scalars_to_tensor(&[1.0, 2.0]);
        let b = SimpleBackend::scalars_to_tensor(&[1.0, 2.0, 3.0]);
        SimpleBackend::tensor_mul(&a, &b);
    }
}
