//! Tests for the new ComputeBackend trait

use aleator_core::backend::{ComputeBackend, NativeBackend64 as NativeBackend, OldToNewAdapter, TensorOps};

#[test]
fn test_scalar_operations_via_adapter() {
    // Test that old backends work through adapter
    let old_backend = NativeBackend::default();
    let backend = OldToNewAdapter::new(old_backend);

    let a = backend.scalar(2.0);
    let b = backend.scalar(3.0);

    let sum = backend.add(&a, &b);
    assert_eq!(sum.as_scalar(), 5.0);

    let prod = backend.mul(&a, &b);
    assert_eq!(prod.as_scalar(), 6.0);

    let quot = backend.div(&b, &a);
    assert_eq!(quot.as_scalar(), 1.5);
}

#[test]
fn test_tensor_operations_via_adapter() {
    let old_backend = NativeBackend::default();
    let backend = OldToNewAdapter::new(old_backend);

    let a = backend.create_from_slice(&[1.0, 2.0, 3.0], &[3]);
    let b = backend.create_from_slice(&[4.0, 5.0, 6.0], &[3]);

    let sum = backend.add(&a, &b);
    assert_eq!(sum.to_vec(), vec![5.0, 7.0, 9.0]);
}

#[test]
fn test_broadcasting_scalar_tensor() {
    let old_backend = NativeBackend::default();
    let backend = OldToNewAdapter::new(old_backend);

    let scalar = backend.scalar(10.0);
    let vector = backend.create_from_slice(&[1.0, 2.0, 3.0], &[3]);

    // The adapter should handle broadcasting by expanding the scalar
    let broadcasted_scalar = backend.broadcast(&scalar, &[3]);
    let sum = backend.add(&broadcasted_scalar, &vector);
    assert_eq!(sum.to_vec(), vec![11.0, 12.0, 13.0]);
}

#[test]
fn test_mathematical_functions() {
    let old_backend = NativeBackend::default();
    let backend = OldToNewAdapter::new(old_backend);

    // Test on scalars
    let x = backend.scalar(2.0);
    let exp_x = backend.exp(&x);
    assert!((exp_x.as_scalar() - 2.0_f64.exp()).abs() < 1e-10);

    let log_x = backend.log(&x);
    assert!((log_x.as_scalar() - 2.0_f64.ln()).abs() < 1e-10);

    // Test on tensors
    let tensor = backend.create_from_slice(&[1.0, 2.0, 4.0], &[3]);
    let log_tensor = backend.log(&tensor);
    let expected = vec![0.0, 2.0_f64.ln(), 4.0_f64.ln()];

    for (actual, expected) in log_tensor.to_vec().iter().zip(&expected) {
        assert!((actual - expected).abs() < 1e-10);
    }
}

#[test]
fn test_adapter_preserves_behavior() {
    let old_backend = NativeBackend::default();
    let new_backend = OldToNewAdapter::new(old_backend.clone());

    // Test same computation both ways
    let x = 2.0;
    let y = 3.0;

    // Old way
    use aleator_core::backend::ComputationBackend;
    let old_result = <NativeBackend as ComputationBackend>::to_f64(&<NativeBackend as ComputationBackend>::add(
        &<NativeBackend as ComputationBackend>::from_f64(x),
        &<NativeBackend as ComputationBackend>::from_f64(y),
    ));

    // New way via adapter
    let new_x = new_backend.scalar(x);
    let new_y = new_backend.scalar(y);
    let new_result = new_backend.add(&new_x, &new_y).as_scalar();

    assert_eq!(old_result, new_result);
}

#[test]
fn test_comparison_operations() {
    let backend = OldToNewAdapter::new(NativeBackend::default());

    let a = backend.scalar(5.0);
    let b = backend.scalar(3.0);

    let gt_result = backend.gt(&a, &b);
    assert_eq!(gt_result.as_scalar(), 1.0);

    let lt_result = backend.lt(&a, &b);
    assert_eq!(lt_result.as_scalar(), 0.0);

    let eq_result = backend.eq(&a, &a);
    assert_eq!(eq_result.as_scalar(), 1.0);
}

#[test]
fn test_reduction_operations() {
    let backend = OldToNewAdapter::new(NativeBackend::default());

    let tensor = backend.create_from_slice(&[1.0, 2.0, 3.0, 4.0], &[4]);

    let sum = backend.sum(&tensor, None);
    assert_eq!(sum.as_scalar(), 10.0);

    let mean = backend.mean(&tensor, None);
    assert_eq!(mean.as_scalar(), 2.5);

    let max = backend.max(&tensor, None);
    assert_eq!(max.as_scalar(), 4.0);

    let min = backend.min(&tensor, None);
    assert_eq!(min.as_scalar(), 1.0);
}

#[test]
fn test_shape_operations() {
    let backend = OldToNewAdapter::new(NativeBackend::default());

    // Test reshape
    let tensor = backend.create_from_slice(&[1.0, 2.0, 3.0, 4.0], &[4]);
    let reshaped = backend.reshape(&tensor, &[2, 2]);
    assert_eq!(reshaped.shape(), &[2, 2]);
    assert_eq!(reshaped.to_vec(), vec![1.0, 2.0, 3.0, 4.0]);

    // Test squeeze
    let tensor_with_ones = backend.create_from_slice(&[1.0, 2.0], &[1, 2, 1]);
    let squeezed = backend.squeeze(&tensor_with_ones, None);
    assert_eq!(squeezed.shape(), &[2]);

    // Test unsqueeze
    let tensor = backend.create_from_slice(&[1.0, 2.0], &[2]);
    let unsqueezed = backend.unsqueeze(&tensor, 0);
    assert_eq!(unsqueezed.shape(), &[1, 2]);
}

#[test]
fn test_convenience_methods() {
    let backend = OldToNewAdapter::new(NativeBackend::default());

    let a = backend.scalar(2.0);
    let b = backend.scalar(3.0);
    let c = backend.scalar(4.0);

    // Test fma: (a * b) + c = 6 + 4 = 10
    let fma_result = backend.fma(&a, &b, &c);
    assert_eq!(fma_result.as_scalar(), 10.0);

    // Test log1p: ln(1 + 2) = ln(3)
    let log1p_result = backend.log1p(&a);
    assert!((log1p_result.as_scalar() - 3.0_f64.ln()).abs() < 1e-10);

    // Test expm1: e^2 - 1
    let expm1_result = backend.expm1(&a);
    assert!((expm1_result.as_scalar() - (2.0_f64.exp() - 1.0)).abs() < 1e-10);
}

#[test]
fn test_mixed_usage() {
    let native = NativeBackend::default();

    // Use old API
    use aleator_core::backend::ComputationBackend;
    let old_x = <NativeBackend as ComputationBackend>::from_f64(5.0);

    // Use new API via adapter
    let adapted = OldToNewAdapter::new(native.clone());
    let _new_y = adapted.scalar(3.0);

    // Can still use old backend directly
    let old_sum =
        <NativeBackend as ComputationBackend>::add(&old_x, &<NativeBackend as ComputationBackend>::from_f64(3.0));

    // Results should match
    assert_eq!(<NativeBackend as ComputationBackend>::to_f64(&old_sum), 8.0);
}

#[test]
fn test_finite_and_nan_checks() {
    let backend = OldToNewAdapter::new(NativeBackend::default());

    let finite_tensor = backend.create_from_slice(&[1.0, 2.0, 3.0], &[3]);
    assert!(backend.is_finite(&finite_tensor));
    assert!(!backend.has_nan(&finite_tensor));

    let inf_tensor = backend.create_from_slice(&[1.0, f64::INFINITY, 3.0], &[3]);
    assert!(!backend.is_finite(&inf_tensor));
    assert!(!backend.has_nan(&inf_tensor));

    let nan_tensor = backend.create_from_slice(&[1.0, f64::NAN, 3.0], &[3]);
    assert!(!backend.is_finite(&nan_tensor));
    assert!(backend.has_nan(&nan_tensor));
}

#[test]
fn test_negation() {
    let backend = OldToNewAdapter::new(NativeBackend::default());

    // Test scalar negation
    let scalar = backend.scalar(5.0);
    let neg_scalar = backend.neg(&scalar);
    assert_eq!(neg_scalar.as_scalar(), -5.0);

    // Test tensor negation
    let tensor = backend.create_from_slice(&[1.0, -2.0, 3.0], &[3]);
    let neg_tensor = backend.neg(&tensor);
    assert_eq!(neg_tensor.to_vec(), vec![-1.0, 2.0, -3.0]);
}

#[test]
fn test_power_operation() {
    let backend = OldToNewAdapter::new(NativeBackend::default());

    let base = backend.scalar(2.0);
    let exp = backend.scalar(3.0);
    let result = backend.pow(&base, &exp);
    assert_eq!(result.as_scalar(), 8.0);

    // Test on tensors
    let base_tensor = backend.create_from_slice(&[2.0, 3.0, 4.0], &[3]);
    let exp_tensor = backend.create_from_slice(&[2.0, 2.0, 2.0], &[3]);
    let result_tensor = backend.pow(&base_tensor, &exp_tensor);
    assert_eq!(result_tensor.to_vec(), vec![4.0, 9.0, 16.0]);
}

#[test]
fn test_abs_sqrt_trig() {
    let backend = OldToNewAdapter::new(NativeBackend::default());

    // Test abs
    let x = backend.scalar(-5.0);
    let abs_x = backend.abs(&x);
    assert_eq!(abs_x.as_scalar(), 5.0);

    // Test sqrt
    let y = backend.scalar(16.0);
    let sqrt_y = backend.sqrt(&y);
    assert_eq!(sqrt_y.as_scalar(), 4.0);

    // Test sin/cos
    let angle = backend.scalar(0.0);
    let sin_angle = backend.sin(&angle);
    let cos_angle = backend.cos(&angle);
    assert_eq!(sin_angle.as_scalar(), 0.0);
    assert_eq!(cos_angle.as_scalar(), 1.0);
}
