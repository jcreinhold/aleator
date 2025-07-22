//! Comprehensive tests for `ComputeBackend` trait compliance and behavior
//!
//! These tests validate that all `ComputeBackend` implementations behave
//! correctly and consistently with the unified tensor architecture.

use aleator_core::backend::{ComputeBackend, NativeBackend, TensorOps};
use approx::assert_relative_eq;

#[cfg(feature = "burn-backend")]
use aleator_core::backend::BurnBackend;
#[cfg(feature = "burn-backend")]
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

    let quot = backend.div(&b, &a);
    assert_relative_eq!(quot.as_scalar(), 1.5, epsilon = 1e-10);

    let neg = backend.neg(&a);
    assert_relative_eq!(neg.as_scalar(), -2.0, epsilon = 1e-10);
}

fn test_tensor_operations<B: ComputeBackend<Scalar = f64>>(backend: &B) {
    // Test multi-dimensional tensor operations
    let a = backend.create_from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let b = backend.create_from_slice(&[5.0, 6.0, 7.0, 8.0], &[2, 2]);

    assert_eq!(a.shape(), &[2, 2]);
    assert_eq!(a.numel(), 4);
    assert!(!a.is_scalar());

    // Element-wise operations
    let sum = backend.add(&a, &b);
    assert_eq!(sum.shape(), &[2, 2]);
    assert_eq!(sum.to_vec(), vec![6.0, 8.0, 10.0, 12.0]);

    let diff = backend.sub(&a, &b);
    assert_eq!(diff.to_vec(), vec![-4.0, -4.0, -4.0, -4.0]);

    let prod = backend.mul(&a, &b);
    assert_eq!(prod.to_vec(), vec![5.0, 12.0, 21.0, 32.0]);
}

fn test_broadcasting<B: ComputeBackend<Scalar = f64>>(backend: &B) {
    // Scalar + Vector broadcasting
    let scalar = backend.scalar(10.0);
    let vector = backend.create_from_slice(&[1.0, 2.0, 3.0], &[3]);

    println!("Scalar: {} (shape: {:?})", scalar.as_scalar(), scalar.shape());
    println!("Vector: {:?} (shape: {:?})", vector.to_vec(), vector.shape());

    let result = backend.add(&scalar, &vector);
    assert_eq!(result.shape(), &[3]);
    assert_eq!(result.to_vec(), vec![11.0, 12.0, 13.0]);

    // Reverse order should work the same
    let result2 = backend.add(&vector, &scalar);
    assert_eq!(result2.to_vec(), result.to_vec());

    // Scalar + Matrix broadcasting
    let matrix = backend.create_from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let result = backend.mul(&scalar, &matrix);
    assert_eq!(result.shape(), &[2, 2]);
    assert_eq!(result.to_vec(), vec![10.0, 20.0, 30.0, 40.0]);
}

fn test_mathematical_functions<B: ComputeBackend<Scalar = f64>>(backend: &B) {
    let x = backend.scalar(2.0);

    // Test exp
    let exp_x = backend.exp(&x);
    assert_relative_eq!(exp_x.as_scalar(), 2.0_f64.exp(), epsilon = 1e-6, max_relative = 1e-6);

    // Test log
    let log_x = backend.log(&x);
    assert_relative_eq!(log_x.as_scalar(), 2.0_f64.ln(), epsilon = 1e-6, max_relative = 1e-6);

    // Test sqrt
    let sqrt_x = backend.sqrt(&x);
    assert_relative_eq!(sqrt_x.as_scalar(), 2.0_f64.sqrt(), epsilon = 1e-6, max_relative = 1e-6);

    // Test pow
    let three = backend.scalar(3.0);
    let pow_x = backend.pow(&x, &three);
    assert_relative_eq!(pow_x.as_scalar(), 8.0, epsilon = 1e-6, max_relative = 1e-6);

    // Test abs
    let neg_x = backend.scalar(-2.0);
    let abs_x = backend.abs(&neg_x);
    assert_relative_eq!(abs_x.as_scalar(), 2.0, epsilon = 1e-6, max_relative = 1e-6);

    // Test trig functions
    let half_pi = backend.scalar(std::f64::consts::FRAC_PI_2);
    let sin_x = backend.sin(&half_pi);
    assert_relative_eq!(sin_x.as_scalar(), 1.0, epsilon = 1e-6, max_relative = 1e-6);

    let cos_x = backend.cos(&half_pi);
    assert_relative_eq!(cos_x.as_scalar(), 0.0, epsilon = 1e-6, max_relative = 1e-6);
}

fn test_comparison_operations<B: ComputeBackend<Scalar = f64>>(backend: &B) {
    let a = backend.scalar(2.0);
    let b = backend.scalar(3.0);

    let gt = backend.gt(&b, &a);
    assert_relative_eq!(gt.as_scalar(), 1.0, epsilon = 1e-10);

    let lt = backend.lt(&a, &b);
    assert_relative_eq!(lt.as_scalar(), 1.0, epsilon = 1e-10);

    let eq = backend.eq(&a, &a);
    assert_relative_eq!(eq.as_scalar(), 1.0, epsilon = 1e-10);

    // Test on tensors
    let vec_a = backend.create_from_slice(&[1.0, 3.0, 2.0], &[3]);
    let vec_b = backend.create_from_slice(&[2.0, 2.0, 2.0], &[3]);

    let gt_vec = backend.gt(&vec_a, &vec_b);
    assert_eq!(gt_vec.to_vec(), vec![0.0, 1.0, 0.0]);
}

fn test_reduction_operations<B: ComputeBackend<Scalar = f64>>(backend: &B) {
    let matrix = backend.create_from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);

    // Sum all elements
    let total = backend.sum(&matrix, None);
    assert!(total.is_scalar());
    assert_relative_eq!(total.as_scalar(), 21.0, epsilon = 1e-10);

    // Mean of all elements
    let mean = backend.mean(&matrix, None);
    assert_relative_eq!(mean.as_scalar(), 3.5, epsilon = 1e-10);

    // Max of all elements
    let max = backend.max(&matrix, None);
    assert_relative_eq!(max.as_scalar(), 6.0, epsilon = 1e-10);

    // Min of all elements
    let min = backend.min(&matrix, None);
    assert_relative_eq!(min.as_scalar(), 1.0, epsilon = 1e-10);
}

fn test_shape_operations<B: ComputeBackend<Scalar = f64>>(backend: &B) {
    let tensor = backend.create_from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);

    // Reshape
    let reshaped = backend.reshape(&tensor, &[4]);
    assert_eq!(reshaped.shape(), &[4]);
    assert_eq!(reshaped.to_vec(), vec![1.0, 2.0, 3.0, 4.0]);

    // Reshape to scalar
    let single = backend.create_from_slice(&[42.0], &[1]);
    let scalar = backend.reshape(&single, &[]);
    assert!(scalar.is_scalar());
    assert_relative_eq!(scalar.as_scalar(), 42.0, epsilon = 1e-10);

    // Squeeze/Unsqueeze
    let vector = backend.create_from_slice(&[1.0, 2.0, 3.0], &[3]);
    let unsqueezed = backend.unsqueeze(&vector, 0);
    assert_eq!(unsqueezed.shape(), &[1, 3]);

    let squeezed = backend.squeeze(&unsqueezed, Some(0));
    assert_eq!(squeezed.shape(), &[3]);
}

fn test_linear_algebra<B: ComputeBackend<Scalar = f64>>(backend: &B) {
    // Matrix multiplication
    let a = backend.create_from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let b = backend.create_from_slice(&[5.0, 6.0, 7.0, 8.0], &[2, 2]);

    let c = backend.matmul(&a, &b);
    assert_eq!(c.shape(), &[2, 2]);
    // [1 2] × [5 6] = [19 22]
    // [3 4]   [7 8]   [43 50]
    assert_eq!(c.to_vec(), vec![19.0, 22.0, 43.0, 50.0]);

    // Transpose
    let transposed = backend.transpose(&a);
    assert_eq!(transposed.shape(), &[2, 2]);
    assert_eq!(transposed.to_vec(), vec![1.0, 3.0, 2.0, 4.0]);
}

fn test_edge_cases<B: ComputeBackend<Scalar = f64>>(backend: &B) {
    // Test with very small/large numbers
    let tiny = backend.scalar(1e-100);
    let huge = backend.scalar(1e20);

    assert!(backend.is_finite(&tiny));
    assert!(backend.is_finite(&huge));
    assert!(!backend.has_nan(&tiny));
    assert!(!backend.has_nan(&huge));

    // Test zero values
    let zero = backend.scalar(0.0);
    assert!(backend.is_finite(&zero));
    assert!(!backend.has_nan(&zero));
    assert_relative_eq!(zero.as_scalar(), 0.0, epsilon = 1e-15);
}

fn test_numerical_stability<B: ComputeBackend<Scalar = f64>>(backend: &B) {
    // Test operations that might cause numerical instability

    // Very small numbers
    let small = backend.scalar(1e-10);
    let sqrt_small = backend.sqrt(&small);
    assert!(sqrt_small.as_scalar().is_finite());
    assert!(sqrt_small.as_scalar() > 0.0);

    // Log of numbers close to 1 (using log1p equivalent)
    let near_one = backend.scalar(1.0 + 1e-15);
    let log_near_one = backend.log(&near_one);
    assert!(log_near_one.as_scalar().is_finite());

    // Division by small numbers
    let one = backend.scalar(1.0);
    let div_by_small = backend.div(&one, &small);
    assert!(div_by_small.as_scalar().is_finite());
    assert!(div_by_small.as_scalar() > 0.0);
}

#[test]
fn test_native_backend_compliance() {
    let backend = NativeBackend::<f64>::new();
    test_compute_backend_compliance(&backend, "NativeBackend<f64>");
}

#[cfg(feature = "burn-backend")]
#[test]
fn test_burn_backend_compliance() {
    // Use NdArray<f64> for the burn backend to match our test requirements
    let backend = BurnBackend::<NdArray<f64>>::new();
    test_compute_backend_compliance(&backend, "BurnBackend<NdArray<f64>>");
}

#[test]
fn test_backend_consistency() {
    // Test that different backends give same results for same operations
    #[cfg(feature = "burn-backend")]
    {
        let native = NativeBackend::<f64>::new();
        let burn = BurnBackend::<NdArray<f64>>::new();

        // Same operations on both backends
        let data = vec![1.0, 2.0, 3.0, 4.0];

        let native_tensor = native.create_from_slice(&data, &[2, 2]);
        let burn_tensor = burn.create_from_slice(&data, &[2, 2]);

        let native_sum = native.sum(&native_tensor, None);
        let burn_sum = burn.sum(&burn_tensor, None);

        assert_relative_eq!(native_sum.as_scalar(), burn_sum.as_scalar(), epsilon = 1e-5);
    }
}

#[test]
fn test_tensor_ops_trait() {
    let backend = NativeBackend::<f64>::new();

    // Test TensorOps directly
    let scalar = backend.scalar(5.0);
    assert!(scalar.is_scalar());
    assert_relative_eq!(scalar.as_scalar(), 5.0);
    assert_eq!(scalar.shape(), &[] as &[usize]);
    assert_eq!(scalar.numel(), 1);

    let vector = backend.create_from_slice(&[1.0, 2.0, 3.0], &[3]);
    assert!(!vector.is_scalar());
    assert_eq!(vector.shape(), &[3]);
    assert_eq!(vector.numel(), 3);
    assert_eq!(vector.to_vec(), vec![1.0, 2.0, 3.0]);
}

#[test]
fn test_0d_tensor_consistency() {
    let backend = NativeBackend::<f64>::new();

    // Create scalar via backend.scalar()
    let scalar1 = backend.scalar(42.0);

    // Create scalar via from_slice with empty shape
    let scalar2 = backend.create_from_slice(&[42.0], &[]);

    // Both should be equivalent
    assert!(scalar1.is_scalar());
    assert!(scalar2.is_scalar());
    assert_eq!(scalar1.shape(), scalar2.shape());
    assert_relative_eq!(scalar1.as_scalar(), scalar2.as_scalar());

    // Operations should work identically
    let sum1 = backend.add(&scalar1, &scalar1);
    let sum2 = backend.add(&scalar2, &scalar2);
    assert_relative_eq!(sum1.as_scalar(), sum2.as_scalar());
}

#[test]
fn test_broadcasting_edge_cases() {
    let backend = NativeBackend::<f64>::new();

    // Scalar with empty tensor (edge case)
    let scalar = backend.scalar(5.0);
    let empty_shaped = backend.create_from_slice(&[1.0], &[1]);

    let result = backend.add(&scalar, &empty_shaped);
    assert_eq!(result.shape(), &[1]);
    assert_eq!(result.to_vec(), vec![6.0]);

    // Test broadcasting with 1-dimensional tensors
    let a = backend.create_from_slice(&[1.0], &[1]);
    let b = backend.create_from_slice(&[2.0, 3.0], &[2]);

    let result = backend.add(&a, &b);
    assert_eq!(result.shape(), &[2]);
    assert_eq!(result.to_vec(), vec![3.0, 4.0]);
}
