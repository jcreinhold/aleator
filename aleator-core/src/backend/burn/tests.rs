//! Tests for the Burn backend implementation

use super::*;
use crate::backend::{ComputeBackend, TensorOps};
use approx::assert_relative_eq;

#[cfg(feature = "burn-backend")]
mod burn_backend_tests {
    use super::*;
    use burn_ndarray::NdArray;

    type TestBackend = BurnBackend<NdArray>;

    #[test]
    fn test_scalar_creation() {
        let backend = TestBackend::new();
        let scalar = backend.scalar(42.0);
        assert_relative_eq!(scalar.as_scalar(), 42.0);
    }

    #[test]
    fn test_basic_arithmetic() {
        let backend = TestBackend::new();
        let a = backend.scalar(2.0);
        let b = backend.scalar(3.0);

        let sum = backend.add(&a, &b);
        assert_relative_eq!(sum.as_scalar(), 5.0);

        let diff = backend.sub(&a, &b);
        assert_relative_eq!(diff.as_scalar(), -1.0);

        let product = backend.mul(&a, &b);
        assert_relative_eq!(product.as_scalar(), 6.0);

        let quotient = backend.div(&a, &b);
        assert_relative_eq!(quotient.as_scalar(), 2.0 / 3.0, epsilon = 1e-6);
    }

    #[test]
    fn test_transcendental_functions() {
        let backend = TestBackend::new();
        let x = backend.scalar(1.0);

        let exp_x = backend.exp(&x);
        assert_relative_eq!(exp_x.as_scalar(), std::f64::consts::E, epsilon = 1e-6);

        let log_e = backend.log(&exp_x);
        assert_relative_eq!(log_e.as_scalar(), 1.0, epsilon = 1e-6);

        let sqrt_4 = backend.sqrt(&backend.scalar(4.0));
        assert_relative_eq!(sqrt_4.as_scalar(), 2.0, epsilon = 1e-6);
    }

    #[test]
    fn test_comparison_operations() {
        let backend = TestBackend::new();
        let a = backend.scalar(2.0);
        let b = backend.scalar(3.0);

        let lt = backend.lt(&a, &b);
        assert_relative_eq!(lt.as_scalar(), 1.0); // true

        let gt = backend.gt(&b, &a);
        assert_relative_eq!(gt.as_scalar(), 1.0); // true

        let eq = backend.eq(&a, &a);
        assert_relative_eq!(eq.as_scalar(), 1.0); // true
    }

    #[test]
    fn test_vector_operations() {
        let backend = TestBackend::new();

        let data = vec![1.0, 2.0, 3.0];
        let tensor = backend.create_from_slice(&data, &[3]);

        assert_eq!(tensor.shape(), &[3]);
        assert_eq!(tensor.numel(), 3);

        let vec_data = tensor.to_vec();
        assert_eq!(vec_data.len(), 3);
        assert_relative_eq!(vec_data[0], 1.0);
        assert_relative_eq!(vec_data[1], 2.0);
        assert_relative_eq!(vec_data[2], 3.0);
    }

    #[test]
    fn test_reduction_operations() {
        let backend = TestBackend::new();

        let data = vec![1.0, 2.0, 3.0, 4.0];
        let tensor = backend.create_from_slice(&data, &[4]);

        let sum = backend.sum(&tensor, None);
        assert!(sum.is_scalar());
        assert_relative_eq!(sum.as_scalar(), 10.0);

        let mean = backend.mean(&tensor, None);
        assert!(mean.is_scalar());
        assert_relative_eq!(mean.as_scalar(), 2.5);

        let max = backend.max(&tensor, None);
        assert_relative_eq!(max.as_scalar(), 4.0);

        let min = backend.min(&tensor, None);
        assert_relative_eq!(min.as_scalar(), 1.0);
    }

    #[test]
    fn test_shape_operations() {
        let backend = TestBackend::new();

        let data = vec![1.0, 2.0, 3.0, 4.0];
        let tensor = backend.create_from_slice(&data, &[2, 2]);

        let reshaped = backend.reshape(&tensor, &[4]);
        assert_eq!(reshaped.shape(), &[4]);
        assert_eq!(reshaped.to_vec(), data);

        let scalar = backend.scalar(5.0);
        let broadcasted = backend.broadcast(&scalar, &[3, 2]);
        assert_eq!(broadcasted.shape(), &[3, 2]);
        assert_eq!(broadcasted.numel(), 6);
    }
}

#[cfg(feature = "burn-backend")]
mod gradient_tests {
    use super::*;
    use burn_autodiff::Autodiff;
    use burn_ndarray::NdArray;

    type TestBackend = BurnBackend<Autodiff<NdArray>>;

    #[test]
    fn test_gradient_computation() {
        let backend = TestBackend::new();

        // Test f(x) = x^2, f'(x) = 2x
        let x = backend.scalar(3.0);
        let x = backend.requires_grad(x);
        let y = backend.mul(&x, &x);

        let gradients = backend.backward(y);
        let grad_x = backend.grad(&gradients, &x).expect("Gradient should exist");

        assert_relative_eq!(grad_x.as_scalar(), 6.0, epsilon = 1e-6);
    }

    #[test]
    fn test_chain_rule() {
        let backend = TestBackend::new();

        // Test f(x) = exp(x^2), f'(x) = 2x * exp(x^2)
        let x = backend.scalar(1.0);
        let x = backend.requires_grad(x);
        let x_squared = backend.mul(&x, &x);
        let y = backend.exp(&x_squared);

        let gradients = backend.backward(y);
        let grad_x = backend.grad(&gradients, &x).expect("Gradient should exist");

        let expected = 2.0 * 1.0 * (1.0_f64).exp(); // 2x * exp(x^2) at x=1
        assert_relative_eq!(grad_x.as_scalar(), expected, epsilon = 1e-6);
    }

    #[test]
    fn test_multi_variable_gradient() {
        let backend = TestBackend::new();

        // Test f(x,y) = x*y + x^2, df/dx = y + 2x, df/dy = x
        let x = backend.scalar(3.0);
        let y = backend.scalar(4.0);
        let x = backend.requires_grad(x);
        let y = backend.requires_grad(y);

        let xy = backend.mul(&x, &y);
        let x_squared = backend.mul(&x, &x);
        let f = backend.add(&xy, &x_squared);

        let gradients = backend.backward(f);

        let grad_x = backend.grad(&gradients, &x).expect("Gradient should exist");
        let grad_y = backend.grad(&gradients, &y).expect("Gradient should exist");

        // df/dx = y + 2x = 4 + 6 = 10
        assert_relative_eq!(grad_x.as_scalar(), 10.0, epsilon = 1e-6);

        // df/dy = x = 3
        assert_relative_eq!(grad_y.as_scalar(), 3.0, epsilon = 1e-6);
    }
}
