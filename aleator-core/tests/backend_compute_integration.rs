//! Integration tests for the `ComputeBackend` trait

#![allow(clippy::many_single_char_names)]

use aleator_core::backend::{ComputeBackend, NativeBackend, TensorOps};
use approx::assert_relative_eq;

#[test]
fn test_backend_scalar_operations_integration() {
    let backend = NativeBackend::<f64>::new();

    // Test scalar creation and retrieval
    let scalar = backend.scalar(42.0);
    assert!(scalar.is_scalar());
    assert_relative_eq!(scalar.as_scalar(), 42.0);

    // Test arithmetic operations
    let a = backend.scalar(10.0);
    let b = backend.scalar(3.0);

    let sum = backend.add(&a, &b);
    assert_relative_eq!(sum.as_scalar(), 13.0);

    let diff = backend.sub(&a, &b);
    assert_relative_eq!(diff.as_scalar(), 7.0);

    let prod = backend.mul(&a, &b);
    assert_relative_eq!(prod.as_scalar(), 30.0);

    let quot = backend.div(&a, &b);
    assert!((quot.as_scalar() - 10.0 / 3.0).abs() < 1e-10);
}

#[test]
fn test_backend_tensor_creation_integration() {
    let backend = NativeBackend::<f64>::new();

    // Test vector creation
    let data = vec![1.0, 2.0, 3.0, 4.0];
    let tensor = backend.create_from_slice(&data, &[4]);

    assert_eq!(tensor.shape(), &[4]);
    assert_eq!(tensor.numel(), 4);
    assert_eq!(tensor.to_vec(), data);

    // Test matrix creation
    let matrix = backend.create_from_slice(&data, &[2, 2]);
    assert_eq!(matrix.shape(), &[2, 2]);
    assert_eq!(matrix.numel(), 4);
}

#[test]
fn test_backend_mathematical_functions_integration() {
    let backend = NativeBackend::<f64>::new();

    // Test exp and log
    let x = backend.scalar(2.0);
    let exp_x = backend.exp(&x);
    let log_exp_x = backend.log(&exp_x);

    assert!((exp_x.as_scalar() - 2.0_f64.exp()).abs() < 1e-10);
    assert!((log_exp_x.as_scalar() - 2.0).abs() < 1e-10);

    // Test sqrt
    let four = backend.scalar(4.0);
    let sqrt_four = backend.sqrt(&four);
    assert_relative_eq!(sqrt_four.as_scalar(), 2.0);

    // Test pow
    let base = backend.scalar(2.0);
    let exp = backend.scalar(3.0);
    let result = backend.pow(&base, &exp);
    assert_relative_eq!(result.as_scalar(), 8.0);
}

#[test]
fn test_backend_comparison_operations_integration() {
    let backend = NativeBackend::<f64>::new();

    let a = backend.scalar(5.0);
    let b = backend.scalar(3.0);

    // Test greater than
    let gt = backend.gt(&a, &b);
    assert_relative_eq!(gt.as_scalar(), 1.0); // true

    let gt_rev = backend.gt(&b, &a);
    assert_relative_eq!(gt_rev.as_scalar(), 0.0); // false

    // Test less than
    let lt = backend.lt(&b, &a);
    assert_relative_eq!(lt.as_scalar(), 1.0); // true

    // Test equality
    let eq = backend.eq(&a, &a);
    assert_relative_eq!(eq.as_scalar(), 1.0); // true

    let neq = backend.eq(&a, &b);
    assert_relative_eq!(neq.as_scalar(), 0.0); // false
}

#[test]
fn test_backend_reduction_operations_integration() {
    let backend = NativeBackend::<f64>::new();

    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let tensor = backend.create_from_slice(&data, &[5]);

    // Test sum
    let sum = backend.sum(&tensor, None);
    assert!(sum.is_scalar());
    assert_relative_eq!(sum.as_scalar(), 15.0);

    // Test mean
    let mean = backend.mean(&tensor, None);
    assert!(mean.is_scalar());
    assert_relative_eq!(mean.as_scalar(), 3.0);

    // Test max
    let max = backend.max(&tensor, None);
    assert_relative_eq!(max.as_scalar(), 5.0);

    // Test min
    let min = backend.min(&tensor, None);
    assert_relative_eq!(min.as_scalar(), 1.0);
}

#[test]
fn test_backend_shape_operations_integration() {
    let backend = NativeBackend::<f64>::new();

    // Test reshape
    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let tensor = backend.create_from_slice(&data, &[2, 3]);

    let reshaped = backend.reshape(&tensor, &[3, 2]);
    assert_eq!(reshaped.shape(), &[3, 2]);
    assert_eq!(reshaped.to_vec(), data);

    let flattened = backend.reshape(&tensor, &[6]);
    assert_eq!(flattened.shape(), &[6]);

    // Test broadcast
    let scalar = backend.scalar(7.0);
    let broadcasted = backend.broadcast(&scalar, &[2, 3]);
    assert_eq!(broadcasted.shape(), &[2, 3]);
    assert!(broadcasted.to_vec().iter().all(|&x| (x - 7.0).abs() < f64::EPSILON));

    // Test squeeze
    let with_ones = backend.create_from_slice(&[1.0, 2.0, 3.0], &[1, 3, 1]);
    let squeezed = backend.squeeze(&with_ones, None);
    assert_eq!(squeezed.shape(), &[3]);

    // Test unsqueeze
    let vec = backend.create_from_slice(&[1.0, 2.0, 3.0], &[3]);
    let unsqueezed = backend.unsqueeze(&vec, 0);
    assert_eq!(unsqueezed.shape(), &[1, 3]);
}

#[test]
fn test_backend_linear_algebra_integration() {
    let backend = NativeBackend::<f64>::new();

    // Test matrix multiplication
    let a = backend.create_from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let b = backend.create_from_slice(&[5.0, 6.0, 7.0, 8.0], &[2, 2]);

    let result = backend.matmul(&a, &b);
    assert_eq!(result.shape(), &[2, 2]);

    // Expected: [[1*5 + 2*7, 1*6 + 2*8], [3*5 + 4*7, 3*6 + 4*8]]
    //         = [[19, 22], [43, 50]]
    let expected = vec![19.0, 22.0, 43.0, 50.0];
    assert_eq!(result.to_vec(), expected);

    // Test transpose
    let transposed = backend.transpose(&a);
    assert_eq!(transposed.shape(), &[2, 2]);
    assert_eq!(transposed.to_vec(), vec![1.0, 3.0, 2.0, 4.0]);
}

#[test]
fn test_backend_edge_cases_integration() {
    let backend = NativeBackend::<f64>::new();

    // Test operations with zero
    let zero = backend.scalar(0.0);
    let one = backend.scalar(1.0);

    let sum = backend.add(&zero, &one);
    assert_relative_eq!(sum.as_scalar(), 1.0);

    let prod = backend.mul(&zero, &one);
    assert_relative_eq!(prod.as_scalar(), 0.0);

    // Test negative numbers
    let neg = backend.scalar(-5.0);
    let pos = backend.scalar(3.0);

    let sum_neg = backend.add(&neg, &pos);
    assert_relative_eq!(sum_neg.as_scalar(), -2.0);

    let abs_neg = backend.abs(&neg);
    assert_relative_eq!(abs_neg.as_scalar(), 5.0);

    // Test very small numbers
    let tiny = backend.scalar(1e-100);
    let tiny_squared = backend.mul(&tiny, &tiny);
    assert!(tiny_squared.as_scalar() > 0.0);
    assert!(tiny_squared.as_scalar() < 1e-99);
}

#[test]
fn test_backend_chained_operations_integration() {
    let backend = NativeBackend::<f64>::new();

    // Test complex expression: (a + b) * c - d / e
    let a = backend.scalar(2.0);
    let b = backend.scalar(3.0);
    let c = backend.scalar(4.0);
    let d = backend.scalar(10.0);
    let e = backend.scalar(2.0);

    let sum = backend.add(&a, &b); // 5
    let prod = backend.mul(&sum, &c); // 20
    let quot = backend.div(&d, &e); // 5
    let result = backend.sub(&prod, &quot); // 15

    assert_relative_eq!(result.as_scalar(), 15.0);
}

#[test]
fn test_backend_nan_inf_handling() {
    let backend = NativeBackend::<f64>::new();

    // Test infinity
    let inf = backend.scalar(f64::INFINITY);
    assert!(!backend.is_finite(&inf));

    // Test NaN detection
    let zero = backend.scalar(0.0);
    let nan_result = backend.div(&zero, &zero);
    assert!(backend.has_nan(&nan_result));

    // Test finite values
    let finite = backend.scalar(42.0);
    assert!(backend.is_finite(&finite));
    assert!(!backend.has_nan(&finite));
}
