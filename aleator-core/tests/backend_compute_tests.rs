//! Integration tests for the `ComputeBackend` trait implementation

use aleator_core::backend::{ComputeBackend, NativeBackend, TensorOps};
use approx::assert_relative_eq;

#[test]
fn test_scalar_operations() {
    let backend = NativeBackend::<f64>::new();

    let a = backend.scalar(2.0);
    let b = backend.scalar(3.0);

    let sum = backend.add(&a, &b);
    assert_relative_eq!(sum.as_scalar(), 5.0);

    let diff = backend.sub(&a, &b);
    assert_relative_eq!(diff.as_scalar(), -1.0);

    let prod = backend.mul(&a, &b);
    assert_relative_eq!(prod.as_scalar(), 6.0);

    let quot = backend.div(&b, &a);
    assert_relative_eq!(quot.as_scalar(), 1.5);
}

#[test]
fn test_tensor_operations() {
    let backend = NativeBackend::<f64>::new();

    let a = backend.create_from_slice(&[1.0, 2.0, 3.0], &[3]);
    let b = backend.create_from_slice(&[4.0, 5.0, 6.0], &[3]);

    let sum = backend.add(&a, &b);
    let expected = vec![5.0, 7.0, 9.0];
    assert_eq!(sum.to_vec(), expected);

    let prod = backend.mul(&a, &b);
    let expected = vec![4.0, 10.0, 18.0];
    assert_eq!(prod.to_vec(), expected);
}

#[test]
fn test_mathematical_functions() {
    let backend = NativeBackend::<f64>::new();

    let x = backend.scalar(2.0);

    let exp_x = backend.exp(&x);
    assert!((exp_x.as_scalar() - 2.0_f64.exp()).abs() < 1e-10);

    let log_x = backend.log(&x);
    assert!((log_x.as_scalar() - 2.0_f64.ln()).abs() < 1e-10);

    let sqrt_x = backend.sqrt(&x);
    assert!((sqrt_x.as_scalar() - 2.0_f64.sqrt()).abs() < 1e-10);
}

#[test]
fn test_comparison_operations() {
    let backend = NativeBackend::<f64>::new();

    let a = backend.scalar(2.0);
    let b = backend.scalar(3.0);

    let gt = backend.gt(&b, &a);
    assert_relative_eq!(gt.as_scalar(), 1.0); // true

    let lt = backend.lt(&a, &b);
    assert_relative_eq!(lt.as_scalar(), 1.0); // true

    let eq = backend.eq(&a, &a);
    assert_relative_eq!(eq.as_scalar(), 1.0); // true
}

#[test]
fn test_reduction_operations() {
    let backend = NativeBackend::<f64>::new();

    let data = vec![1.0, 2.0, 3.0, 4.0];
    let tensor = backend.create_from_slice(&data, &[4]);

    let sum = backend.sum(&tensor, None);
    assert_relative_eq!(sum.as_scalar(), 10.0);

    let mean = backend.mean(&tensor, None);
    assert_relative_eq!(mean.as_scalar(), 2.5);

    let max = backend.max(&tensor, None);
    assert_relative_eq!(max.as_scalar(), 4.0);

    let min = backend.min(&tensor, None);
    assert_relative_eq!(min.as_scalar(), 1.0);
}

#[test]
fn test_shape_operations() {
    let backend = NativeBackend::<f64>::new();

    let data = vec![1.0, 2.0, 3.0, 4.0];
    let tensor = backend.create_from_slice(&data, &[2, 2]);

    assert_eq!(tensor.shape(), &[2, 2]);

    let reshaped = backend.reshape(&tensor, &[4]);
    assert_eq!(reshaped.shape(), &[4]);
    assert_eq!(reshaped.to_vec(), data);

    let reshaped_back = backend.reshape(&reshaped, &[2, 2]);
    assert_eq!(reshaped_back.shape(), &[2, 2]);
}

#[test]
fn test_broadcast_operations() {
    let backend = NativeBackend::<f64>::new();

    let scalar = backend.scalar(5.0);
    let broadcasted = backend.broadcast(&scalar, &[3, 2]);

    assert_eq!(broadcasted.shape(), &[3, 2]);
    assert_eq!(broadcasted.numel(), 6);

    // All elements should be 5.0
    let values = broadcasted.to_vec();
    assert!(values.iter().all(|&v| (v - 5.0).abs() <= 1e-10));
}

#[test]
fn test_linear_algebra_operations() {
    let backend = NativeBackend::<f64>::new();

    // 2x3 matrix
    let a = backend.create_from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    // 3x2 matrix
    let b = backend.create_from_slice(&[7.0, 8.0, 9.0, 10.0, 11.0, 12.0], &[3, 2]);

    let result = backend.matmul(&a, &b);
    assert_eq!(result.shape(), &[2, 2]);

    // Expected result of matrix multiplication
    let expected = vec![58.0, 64.0, 139.0, 154.0];
    assert_eq!(result.to_vec(), expected);
}

#[test]
fn test_transpose() {
    let backend = NativeBackend::<f64>::new();

    let matrix = backend.create_from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    let transposed = backend.transpose(&matrix);

    assert_eq!(transposed.shape(), &[3, 2]);
    let expected = vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0];
    assert_eq!(transposed.to_vec(), expected);
}
