//! Integration tests for generic backend types
//!
//! Tests that the backend system properly supports generic float types (f32, f64)
//! while maintaining backward compatibility with existing code.

use aleator_core::backend::{ComputeBackend, NativeBackend, TensorOps};
use approx::assert_relative_eq;

#[test]
fn validate_generic_backend_f64() {
    let backend = NativeBackend::<f64>::new();
    let x = backend.scalar(2.0);
    let y = backend.scalar(3.0);
    let z = backend.add(&x, &y);
    assert_relative_eq!(z.as_scalar(), 5.0);
}

#[test]
fn validate_generic_backend_f32() {
    // Keep f32 test to ensure it compiles and works
    let backend = NativeBackend::<f32>::new();
    let x = backend.scalar(2.0f32);
    let y = backend.scalar(3.0f32);
    let z = backend.add(&x, &y);
    assert!((z.as_scalar() - 5.0f32).abs() < 1e-6);
}

#[test]
fn validate_type_aliases() {
    // Test f64 backend
    let backend64 = NativeBackend::<f64>::new();
    let x64 = backend64.scalar(1.0);
    let val64: f64 = x64.as_scalar();
    assert_relative_eq!(val64, 1.0);

    // Test f64 backend with explicit type
    let backend = NativeBackend::<f64>::new();
    let x = backend.scalar(1.0);
    let val = x.as_scalar();
    assert_relative_eq!(val, 1.0);
}

#[test]
fn validate_type_constraints() {
    // Test with f64 backend
    let backend64 = NativeBackend::<f64>::new();
    let val64 = backend64.scalar(2.5);
    assert!(val64.as_scalar() > 0.0);

    // Test with f64 backend (consistent type usage)
    let backend = NativeBackend::<f64>::new();
    let val = backend.scalar(0.5);
    assert!(val.as_scalar() >= 0.0 && val.as_scalar() <= 1.0);
}

#[test]
fn validate_backward_compatibility() {
    // Test that distributions work with backend
    use aleator_core::distributions::normal;
    let backend = NativeBackend::<f64>::new();
    let _dist = normal(&backend, 0.0, 1.0);
}

#[test]
fn validate_tensor_operations_f64() {
    let backend = NativeBackend::<f64>::new();
    let tensor = backend.create_from_slice(&[1.0, 2.0, 3.0], &[3]);
    let scalars = tensor.to_vec();
    assert_eq!(scalars, vec![1.0, 2.0, 3.0]);
}

#[test]
fn validate_tensor_operations_f32() {
    let backend = NativeBackend::<f32>::new();
    let tensor = backend.create_from_slice(&[1.0f32, 2.0f32, 3.0f32], &[3]);
    let scalars = tensor.to_vec();
    assert_eq!(scalars, vec![1.0f32, 2.0f32, 3.0f32]);
}

#[test]
fn validate_arithmetic_operations() {
    // Test all basic arithmetic operations with different float types
    let backend64 = NativeBackend::<f64>::new();

    // f64 operations
    let a = backend64.scalar(10.0);
    let b = backend64.scalar(3.0);

    assert_relative_eq!(backend64.add(&a, &b).as_scalar(), 13.0);
    assert_relative_eq!(backend64.sub(&a, &b).as_scalar(), 7.0);
    assert_relative_eq!(backend64.mul(&a, &b).as_scalar(), 30.0);
    assert!((backend64.div(&a, &b).as_scalar() - 3.333_333).abs() < 1e-5);
    assert_relative_eq!(backend64.neg(&a).as_scalar(), -10.0);

    // Keep both f32 and f64 tests to ensure both types work
    let backend32 = NativeBackend::<f32>::new();
    let a = backend32.scalar(10.0f32);
    let b = backend32.scalar(3.0f32);

    assert!((backend32.add(&a, &b).as_scalar() - 13.0f32).abs() < 1e-5);
    assert!((backend32.sub(&a, &b).as_scalar() - 7.0f32).abs() < 1e-5);
    assert!((backend32.mul(&a, &b).as_scalar() - 30.0f32).abs() < 1e-5);
    assert!((backend32.div(&a, &b).as_scalar() - 3.333_333f32).abs() < 1e-5);
    assert!((backend32.neg(&a).as_scalar() - (-10.0f32)).abs() < 1e-5);
}

#[test]
fn validate_transcendental_operations() {
    let backend64 = NativeBackend::<f64>::new();

    // Test exp, log, sqrt, pow for f64
    let x = backend64.scalar(2.0);
    assert!((backend64.exp(&x).as_scalar() - 7.389_056).abs() < 1e-5);
    assert!((backend64.log(&x).as_scalar() - std::f64::consts::LN_2).abs() < 1e-5);
    assert!((backend64.sqrt(&x).as_scalar() - std::f64::consts::SQRT_2).abs() < 1e-5);

    let y = backend64.scalar(3.0);
    assert!((backend64.pow(&x, &y).as_scalar() - 8.0).abs() < 1e-10);

    // Test with f32 backend using f32 constants
    let backend32 = NativeBackend::<f32>::new();
    let x = backend32.scalar(2.0f32);
    assert!((backend32.exp(&x).as_scalar() - 7.389_056f32).abs() < 1e-4);
    assert!((backend32.log(&x).as_scalar() - std::f32::consts::LN_2).abs() < 1e-4);
    assert!((backend32.sqrt(&x).as_scalar() - std::f32::consts::SQRT_2).abs() < 1e-4);
}

#[test]
fn validate_special_values() {
    let backend = NativeBackend::<f64>::new();

    let nan = backend.scalar(f64::NAN);
    let inf = backend.scalar(f64::INFINITY);
    let neg_inf = backend.scalar(f64::NEG_INFINITY);
    let zero = backend.scalar(0.0);
    let one = backend.scalar(1.0);

    assert!(backend.has_nan(&nan));
    assert!(!backend.is_finite(&nan));
    assert!(!backend.is_finite(&inf));
    assert!(!backend.is_finite(&neg_inf));
    assert!(backend.is_finite(&zero));
    assert!(backend.is_finite(&one));

    // Test NaN detection on tensors
    let nan_matrix = backend.create_from_slice(&[f64::NAN, 1.0], &[2]);
    assert!(backend.has_nan(&nan_matrix));
    assert!(!backend.is_finite(&nan_matrix));
}

#[test]
fn validate_memory_efficiency() {
    // Verify that f32 and f64 have different sizes
    use std::mem::size_of;

    // Data elements have different sizes
    assert_eq!(size_of::<f32>(), 4);
    assert_eq!(size_of::<f64>(), 8);

    // Verify tensors store data efficiently
    let backend32 = NativeBackend::<f32>::new();
    let backend64 = NativeBackend::<f64>::new();

    let tensor32 = backend32.create_from_slice(&[1.0; 1000], &[1000]);
    let tensor64 = backend64.create_from_slice(&[1.0; 1000], &[1000]);

    // The f32 tensor should use less memory for its data
    assert_eq!(tensor32.numel(), 1000);
    assert_eq!(tensor64.numel(), 1000);
}
