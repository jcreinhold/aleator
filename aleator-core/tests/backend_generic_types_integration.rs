//! Integration tests for generic backend types
//!
//! Tests that the backend system properly supports generic float types (f32, f64)
//! while maintaining backward compatibility with existing code.

use aleator_core::backend::{ComputationBackend, SimpleBackend, SimpleBackend32, SimpleBackend64};
use aleator_core::types::{PositiveReal, Probability};

#[test]
fn validate_generic_backend_f64() {
    type Backend = SimpleBackend<f64>;
    let x = Backend::from_f64(2.0);
    let y = Backend::from_f64(3.0);
    let z = Backend::add(&x, &y);
    assert_eq!(Backend::to_f64(&z), 5.0);
}

#[test]
fn validate_generic_backend_f32() {
    type Backend = SimpleBackend<f32>;
    let x = Backend::from_f64(2.0);
    let y = Backend::from_f64(3.0);
    let z = Backend::add(&x, &y);
    assert!((Backend::to_f64(&z) - 5.0).abs() < 1e-6);
}

#[test]
fn validate_type_aliases() {
    // SimpleBackend64 should be f64
    let x64 = SimpleBackend64::from_f64(1.0);
    let _: f64 = x64; // This should compile

    // SimpleBackend32 should be f32
    let x32 = SimpleBackend32::from_f64(1.0);
    let _: f32 = x32; // This should compile
}

#[test]
fn validate_type_constraints() {
    // Should compile with explicit backend
    let _pr = PositiveReal::<SimpleBackend>::from_f64(2.5).unwrap();
    let _prob = Probability::<SimpleBackend>::from_f64(0.5).unwrap();

    // Should also work with specific float types
    let _pr32 = PositiveReal::<SimpleBackend32>::from_f64(2.5).unwrap();
    let _prob32 = Probability::<SimpleBackend32>::from_f64(0.5).unwrap();
}

#[test]
fn validate_backward_compatibility() {
    // Existing code should still work
    use aleator_core::distributions::normal;
    let _dist = normal(0.0, 1.0);
}

#[test]
fn validate_tensor_operations_f64() {
    type Backend = SimpleBackend64;
    let tensor = Backend::scalars_to_tensor(&[1.0, 2.0, 3.0]);
    let scalars = Backend::tensor_to_scalars(&tensor);
    assert_eq!(scalars, vec![1.0, 2.0, 3.0]);
}

#[test]
fn validate_tensor_operations_f32() {
    type Backend = SimpleBackend32;
    let tensor = Backend::scalars_to_tensor(&[1.0f32, 2.0f32, 3.0f32]);
    let scalars = Backend::tensor_to_scalars(&tensor);
    assert_eq!(scalars, vec![1.0f32, 2.0f32, 3.0f32]);
}

#[test]
fn validate_arithmetic_operations() {
    // Test all basic arithmetic operations with different float types
    type B64 = SimpleBackend64;
    type B32 = SimpleBackend32;

    // f64 operations
    let a = B64::from_f64(10.0);
    let b = B64::from_f64(3.0);

    assert_eq!(B64::to_f64(&B64::add(&a, &b)), 13.0);
    assert_eq!(B64::to_f64(&B64::sub(&a, &b)), 7.0);
    assert_eq!(B64::to_f64(&B64::mul(&a, &b)), 30.0);
    assert!((B64::to_f64(&B64::div(&a, &b)) - 3.333333).abs() < 1e-5);
    assert_eq!(B64::to_f64(&B64::neg(&a)), -10.0);

    // f32 operations
    let a = B32::from_f64(10.0);
    let b = B32::from_f64(3.0);

    assert!((B32::to_f64(&B32::add(&a, &b)) - 13.0).abs() < 1e-5);
    assert!((B32::to_f64(&B32::sub(&a, &b)) - 7.0).abs() < 1e-5);
    assert!((B32::to_f64(&B32::mul(&a, &b)) - 30.0).abs() < 1e-5);
    assert!((B32::to_f64(&B32::div(&a, &b)) - 3.333333).abs() < 1e-5);
    assert!((B32::to_f64(&B32::neg(&a)) - (-10.0)).abs() < 1e-5);
}

#[test]
fn validate_transcendental_operations() {
    type B64 = SimpleBackend64;
    type B32 = SimpleBackend32;

    // Test exp, log, sqrt, pow, sin, cos
    let x = B64::from_f64(2.0);
    assert!((B64::to_f64(&B64::exp(&x)) - 7.389056).abs() < 1e-5);
    assert!((B64::to_f64(&B64::log(&x)) - 0.693147).abs() < 1e-5);
    assert!((B64::to_f64(&B64::sqrt(&x)) - 1.414213).abs() < 1e-5);

    let y = B64::from_f64(3.0);
    assert!((B64::to_f64(&B64::pow(&x, &y)) - 8.0).abs() < 1e-10);

    // Same for f32
    let x = B32::from_f64(2.0);
    assert!((B32::to_f64(&B32::exp(&x)) - 7.389056).abs() < 1e-4);
    assert!((B32::to_f64(&B32::log(&x)) - 0.693147).abs() < 1e-4);
    assert!((B32::to_f64(&B32::sqrt(&x)) - 1.414213).abs() < 1e-4);
}

#[test]
fn validate_special_values() {
    type B64 = SimpleBackend64;

    let nan = B64::from_f64(f64::NAN);
    let inf = B64::from_f64(f64::INFINITY);
    let neg_inf = B64::from_f64(f64::NEG_INFINITY);
    let zero = B64::from_f64(0.0);
    let one = B64::from_f64(1.0);

    assert!(B64::is_nan(&nan));
    assert!(!B64::is_finite(&nan));
    assert!(!B64::is_finite(&inf));
    assert!(!B64::is_finite(&neg_inf));
    assert!(B64::is_finite(&zero));
    assert!(B64::is_finite(&one));

    // max/min with NaN should propagate NaN
    assert!(B64::is_nan(&B64::max(&nan, &one)));
    assert!(B64::is_nan(&B64::min(&nan, &one)));
}

#[test]
fn validate_memory_efficiency() {
    // Verify that SimpleTensor<f32> uses less memory than SimpleTensor<f64>
    use aleator_core::backend::simple_tensor::SimpleTensor;
    use std::mem::size_of;

    let size_f32 = size_of::<SimpleTensor<f32>>();
    let size_f64 = size_of::<SimpleTensor<f64>>();

    // The structures should be the same size (both contain a Vec and shape)
    assert_eq!(size_f32, size_f64);

    // But the data elements are different sizes
    assert_eq!(size_of::<f32>(), 4);
    assert_eq!(size_of::<f64>(), 8);
}
