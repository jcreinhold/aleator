//! Tests for the Burn backend implementation

use super::*;
use crate::backend::ComputationBackend;
use approx::assert_relative_eq;

#[cfg(feature = "burn-backend")]
mod burn_scalar_tests {
    use super::*;
    use burn_ndarray::NdArray;

    type TestBackend = BurnBackend<NdArray>;

    #[test]
    fn test_burnscalar_creation() {
        let scalar = TestBackend::from_f64(42.0);
        assert_relative_eq!(TestBackend::to_f64(&scalar), 42.0);
    }

    #[test]
    fn test_burnscalar_partial_eq() {
        let a = TestBackend::from_f64(2.0);
        let b = TestBackend::from_f64(2.0);
        let c = TestBackend::from_f64(3.0);

        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn test_burnscalar_partial_ord() {
        let a = TestBackend::from_f64(2.0);
        let b = TestBackend::from_f64(3.0);

        assert!(a < b);
        assert!(b > a);
    }

    #[test]
    fn test_burnscalar_debug() {
        let scalar = TestBackend::from_f64(42.0);
        let debug_str = format!("{scalar:?}");
        assert!(debug_str.contains("BurnScalar"));
    }
}

#[cfg(feature = "burn-backend")]
mod burn_backend_tests {
    use super::*;
    use crate::backend::ComputationBackend;
    use burn_ndarray::NdArray;

    type TestBackend = BurnBackend<NdArray>;

    #[test]
    fn test_basic_arithmetic() {
        let a = TestBackend::from_f64(2.0);
        let b = TestBackend::from_f64(3.0);

        let sum = TestBackend::add(&a, &b);
        assert_relative_eq!(TestBackend::to_f64(&sum), 5.0);

        let diff = TestBackend::sub(&a, &b);
        assert_relative_eq!(TestBackend::to_f64(&diff), -1.0);

        let product = TestBackend::mul(&a, &b);
        assert_relative_eq!(TestBackend::to_f64(&product), 6.0);

        let quotient = TestBackend::div(&a, &b);
        assert_relative_eq!(TestBackend::to_f64(&quotient), 2.0 / 3.0, epsilon = 1e-6);
    }

    #[test]
    fn test_transcendental_functions() {
        let x = TestBackend::from_f64(1.0);

        let exp_x = TestBackend::exp(&x);
        assert_relative_eq!(TestBackend::to_f64(&exp_x), std::f64::consts::E, epsilon = 1e-6);

        let log_e = TestBackend::log(&exp_x);
        assert_relative_eq!(TestBackend::to_f64(&log_e), 1.0, epsilon = 1e-6);

        let sqrt_4 = TestBackend::sqrt(&TestBackend::from_f64(4.0));
        assert_relative_eq!(TestBackend::to_f64(&sqrt_4), 2.0, epsilon = 1e-6);
    }

    #[test]
    #[allow(clippy::indexing_slicing)]
    fn test_tensor_operations() {
        let scalars = vec![
            TestBackend::from_f64(1.0),
            TestBackend::from_f64(2.0),
            TestBackend::from_f64(3.0),
        ];

        let tensor = TestBackend::scalars_to_tensor(&scalars);
        assert_eq!(TestBackend::tensor_len(&tensor), 3);

        let back_to_scalars = TestBackend::tensor_to_scalars(&tensor);
        assert_eq!(back_to_scalars.len(), 3);

        assert_relative_eq!(TestBackend::to_f64(&back_to_scalars[0]), 1.0);
        assert_relative_eq!(TestBackend::to_f64(&back_to_scalars[1]), 2.0);
        assert_relative_eq!(TestBackend::to_f64(&back_to_scalars[2]), 3.0);
    }

    #[test]
    #[allow(clippy::indexing_slicing)]
    fn test_tensor_arithmetic() {
        let a = TestBackend::scalars_to_tensor(&[
            TestBackend::from_f64(1.0),
            TestBackend::from_f64(2.0),
            TestBackend::from_f64(3.0),
        ]);
        let b = TestBackend::scalars_to_tensor(&[
            TestBackend::from_f64(4.0),
            TestBackend::from_f64(5.0),
            TestBackend::from_f64(6.0),
        ]);

        let sum = TestBackend::tensor_add(&a, &b);
        let result = TestBackend::tensor_to_scalars(&sum);

        assert_relative_eq!(TestBackend::to_f64(&result[0]), 5.0);
        assert_relative_eq!(TestBackend::to_f64(&result[1]), 7.0);
        assert_relative_eq!(TestBackend::to_f64(&result[2]), 9.0);
    }

    #[test]
    fn test_broadcast_and_scalar_ops() {
        let scalar = TestBackend::from_f64(2.0);
        let tensor = TestBackend::broadcast_scalar(&scalar, 3);

        let result = TestBackend::tensor_to_scalars(&tensor);
        assert_eq!(result.len(), 3);

        for scalar_val in result {
            assert_relative_eq!(TestBackend::to_f64(&scalar_val), 2.0);
        }

        // Test tensor-scalar operations
        let doubled = TestBackend::tensor_mul_scalar(&tensor, &TestBackend::from_f64(2.0));
        let doubled_result = TestBackend::tensor_to_scalars(&doubled);

        for scalar_val in doubled_result {
            assert_relative_eq!(TestBackend::to_f64(&scalar_val), 4.0);
        }
    }
}

#[cfg(feature = "burn-backend")]
mod gradient_tests {
    use super::*;
    use crate::backend::ComputationBackend;
    use burn_autodiff::Autodiff;
    use burn_ndarray::NdArray;

    type TestBackend = BurnBackend<Autodiff<NdArray>>;

    #[test]
    fn test_gradient_computation() {
        // Test f(x) = x^2, f'(x) = 2x
        let x = TestBackend::requires_grad(3.0);
        let y = TestBackend::mul(&x, &x);

        let gradients = TestBackend::backward(y);
        let grad_x = TestBackend::grad(&gradients, &x).expect("Gradient should exist");

        assert_relative_eq!(TestBackend::to_f64(&grad_x), 6.0, epsilon = 1e-6);
    }

    #[test]
    fn test_chain_rule() {
        // Test f(x) = exp(x^2), f'(x) = 2x * exp(x^2)
        let x = TestBackend::requires_grad(1.0);
        let x_squared = TestBackend::mul(&x, &x);
        let y = TestBackend::exp(&x_squared);

        let gradients = TestBackend::backward(y);
        let grad_x = TestBackend::grad(&gradients, &x).expect("Gradient should exist");

        let expected = 2.0 * 1.0 * (1.0_f64).exp(); // 2x * exp(x^2) at x=1
        assert_relative_eq!(TestBackend::to_f64(&grad_x), expected, epsilon = 1e-6);
    }
}
