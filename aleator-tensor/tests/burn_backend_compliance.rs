//! Comprehensive tests for BurnBackend compliance and behavior
//!
//! These tests validate that BurnBackend implementations behave
//! correctly and consistently with the ComputeBackend trait.

use aleator_tensor::backend::{BurnBackend, ComputeBackend, TensorOps};
use approx::assert_relative_eq;
use burn::backend::NdArray;

/// Test suite that validates any `ComputeBackend` implementation with f64 scalars
fn test_compute_backend_compliance<B: ComputeBackend<Scalar = f64>>(backend: &B, name: &str) {
    println!("Testing ComputeBackend compliance for: {name}");

    test_scalar_operations(backend);
    test_tensor_operations(backend);
    test_broadcasting(backend);
    test_mathematical_functions(backend);
    test_comparison_operations(backend);
    test_reduction_operations(backend);
    test_shape_operations(backend);
    test_linear_algebra(backend);
    test_edge_cases(backend);
    test_numerical_stability(backend);

    println!("✓ All compliance tests passed for: {name}");
}

fn test_scalar_operations<B: ComputeBackend<Scalar = f64>>(backend: &B) {
    // Test 0D tensor (scalar) operations
    let a = backend.scalar(2.0);
    let b = backend.scalar(3.0);

    assert!(a.is_scalar());
    assert!(b.is_scalar());
    assert_eq!(a.shape(), &[] as &[usize]);
    assert_eq!(b.shape(), &[] as &[usize]);

    // Basic arithmetic
    let sum = backend.add(&a, &b);
    assert!(sum.is_scalar());
    assert_relative_eq!(sum.as_scalar(), 5.0, epsilon = 1e-10);

    let diff = backend.sub(&a, &b);
    assert_relative_eq!(diff.as_scalar(), -1.0, epsilon = 1e-10);

    let prod = backend.mul(&a, &b);
    assert_relative_eq!(prod.as_scalar(), 6.0, epsilon = 1e-10);

    let quot = backend.div(&a, &b);
    assert_relative_eq!(quot.as_scalar(), 2.0 / 3.0, epsilon = 1e-10);

    let neg = backend.neg(&a);
    assert_relative_eq!(neg.as_scalar(), -2.0, epsilon = 1e-10);
}

fn test_tensor_operations<B: ComputeBackend<Scalar = f64>>(backend: &B) {
    // Test vector operations
    let data_a = vec![1.0, 2.0, 3.0];
    let data_b = vec![4.0, 5.0, 6.0];
    let shape = vec![3];

    let a = backend.create_from_slice(&data_a, &shape);
    let b = backend.create_from_slice(&data_b, &shape);

    assert!(!a.is_scalar());
    assert_eq!(a.shape(), &[3]);

    // Element-wise operations
    let sum = backend.add(&a, &b);
    let sum_data = sum.to_vec();
    assert_eq!(sum_data.len(), 3);
    assert_relative_eq!(sum_data[0], 5.0, epsilon = 1e-10);
    assert_relative_eq!(sum_data[1], 7.0, epsilon = 1e-10);
    assert_relative_eq!(sum_data[2], 9.0, epsilon = 1e-10);

    // Matrix operations
    let mat_data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mat_shape = vec![2, 3];
    let mat = backend.create_from_slice(&mat_data, &mat_shape);

    assert_eq!(mat.shape(), &[2, 3]);
    assert_eq!(mat.numel(), 6);
}

fn test_broadcasting<B: ComputeBackend<Scalar = f64>>(backend: &B) {
    // Scalar broadcast to vector
    let scalar = backend.scalar(2.0);
    let vector_data = vec![1.0, 2.0, 3.0];
    let vector = backend.create_from_slice(&vector_data, &[3]);

    let broadcasted = backend.add(&scalar, &vector);
    let result = broadcasted.to_vec();
    assert_relative_eq!(result[0], 3.0, epsilon = 1e-10);
    assert_relative_eq!(result[1], 4.0, epsilon = 1e-10);
    assert_relative_eq!(result[2], 5.0, epsilon = 1e-10);
}

fn test_mathematical_functions<B: ComputeBackend<Scalar = f64>>(backend: &B) {
    let x = backend.scalar(2.0);

    // exp(2) ≈ 7.389
    let exp_x = backend.exp(&x);
    assert_relative_eq!(exp_x.as_scalar(), 2_f64.exp(), epsilon = 1e-10);

    // ln(2) ≈ 0.693
    let log_x = backend.log(&x);
    assert_relative_eq!(log_x.as_scalar(), 2_f64.ln(), epsilon = 1e-10);

    // sqrt(2) ≈ 1.414
    let sqrt_x = backend.sqrt(&x);
    assert_relative_eq!(sqrt_x.as_scalar(), 2_f64.sqrt(), epsilon = 1e-10);

    // 2^3 = 8
    let three = backend.scalar(3.0);
    let pow_x = backend.pow(&x, &three);
    assert_relative_eq!(pow_x.as_scalar(), 8.0, epsilon = 1e-10);

    // |−2| = 2
    let neg_x = backend.scalar(-2.0);
    let abs_x = backend.abs(&neg_x);
    assert_relative_eq!(abs_x.as_scalar(), 2.0, epsilon = 1e-10);
}

fn test_comparison_operations<B: ComputeBackend<Scalar = f64>>(backend: &B) {
    let a = backend.scalar(2.0);
    let b = backend.scalar(3.0);

    let gt = backend.gt(&a, &b);
    assert_relative_eq!(gt.as_scalar(), 0.0, epsilon = 1e-10); // false

    let lt = backend.lt(&a, &b);
    assert_relative_eq!(lt.as_scalar(), 1.0, epsilon = 1e-10); // true

    let eq = backend.eq(&a, &a);
    assert_relative_eq!(eq.as_scalar(), 1.0, epsilon = 1e-10); // true
}

fn test_reduction_operations<B: ComputeBackend<Scalar = f64>>(backend: &B) {
    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let tensor = backend.create_from_slice(&data, &[2, 3]);

    // Sum all elements
    let sum_all = backend.sum(&tensor, None);
    assert!(sum_all.is_scalar());
    assert_relative_eq!(sum_all.as_scalar(), 21.0, epsilon = 1e-10);

    // Mean of all elements
    let mean_all = backend.mean(&tensor, None);
    assert!(mean_all.is_scalar());
    assert_relative_eq!(mean_all.as_scalar(), 3.5, epsilon = 1e-10);

    // Max element
    let max_all = backend.max(&tensor, None);
    assert!(max_all.is_scalar());
    assert_relative_eq!(max_all.as_scalar(), 6.0, epsilon = 1e-10);

    // Min element
    let min_all = backend.min(&tensor, None);
    assert!(min_all.is_scalar());
    assert_relative_eq!(min_all.as_scalar(), 1.0, epsilon = 1e-10);
}

fn test_shape_operations<B: ComputeBackend<Scalar = f64>>(backend: &B) {
    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let tensor = backend.create_from_slice(&data, &[2, 3]);

    // Reshape to [3, 2]
    let reshaped = backend.reshape(&tensor, &[3, 2]);
    assert_eq!(reshaped.shape(), &[3, 2]);
    assert_eq!(reshaped.numel(), 6);

    // Reshape to vector
    let vector = backend.reshape(&tensor, &[6]);
    assert_eq!(vector.shape(), &[6]);

    // Reshape to scalar should fail for multi-element tensors
    // (This is backend-dependent behavior)
}

fn test_linear_algebra<B: ComputeBackend<Scalar = f64>>(backend: &B) {
    // Matrix multiplication: [2×3] × [3×2] = [2×2]
    let a_data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let a = backend.create_from_slice(&a_data, &[2, 3]);

    let b_data = vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
    let b = backend.create_from_slice(&b_data, &[3, 2]);

    let c = backend.matmul(&a, &b);
    assert_eq!(c.shape(), &[2, 2]);

    let c_data = c.to_vec();
    // First row: 1*7 + 2*9 + 3*11 = 58, 1*8 + 2*10 + 3*12 = 64
    assert_relative_eq!(c_data[0], 58.0, epsilon = 1e-10);
    assert_relative_eq!(c_data[1], 64.0, epsilon = 1e-10);
    // Second row: 4*7 + 5*9 + 6*11 = 139, 4*8 + 5*10 + 6*12 = 154
    assert_relative_eq!(c_data[2], 139.0, epsilon = 1e-10);
    assert_relative_eq!(c_data[3], 154.0, epsilon = 1e-10);
}

fn test_edge_cases<B: ComputeBackend<Scalar = f64>>(backend: &B) {
    // Empty tensors - depends on backend support
    // Most backends don't support true empty tensors

    // Single element tensors
    let single = backend.create_from_slice(&[42.0], &[1]);
    assert!(!single.is_scalar()); // Shape [1] is not scalar
    assert_eq!(single.shape(), &[1]);
    assert_eq!(single.numel(), 1);

    // High-dimensional tensors
    let data = vec![1.0; 24];
    let tensor_4d = backend.create_from_slice(&data, &[2, 3, 2, 2]);
    assert_eq!(tensor_4d.shape(), &[2, 3, 2, 2]);
    assert_eq!(tensor_4d.numel(), 24);
}

fn test_numerical_stability<B: ComputeBackend<Scalar = f64>>(backend: &B) {
    // Very small numbers
    let tiny = backend.scalar(1e-30);
    let tiny_squared = backend.mul(&tiny, &tiny);
    assert!(tiny_squared.as_scalar() > 0.0); // Should not underflow to zero

    // log1p for small values
    let small = backend.scalar(1e-15);
    let log1p_small = backend.log1p(&small);
    assert_relative_eq!(log1p_small.as_scalar(), 1e-15, epsilon = 1e-14);

    // expm1 for small values
    let expm1_small = backend.expm1(&small);
    assert_relative_eq!(expm1_small.as_scalar(), 1e-15, epsilon = 1e-14);
}

#[test]
fn test_burn_backend_compliance() {
    // Use NdArray<f64> for the burn backend to match our test requirements
    let backend = BurnBackend::<NdArray<f64>>::new();
    test_compute_backend_compliance(&backend, "BurnBackend<NdArray<f64>>");
}

#[test]
fn test_performance_warning() {
    // Test that using tensor backend for scalar operations shows warning
    aleator_tensor::warn_if_scalar_only();
    // This test just ensures the warning function exists and runs
}
