//! Integration tests for HMC parameter transformations.
//!
//! Tests the public API of parameter transforms used in Hamiltonian Monte Carlo
//! to handle constrained parameter spaces.

use aleator::inference::mcmc::hmc::{IdentityTransform, ParameterTransform};
use aleator_core::backend::{ComputationBackend, NativeBackend};

// Helper to avoid verbose type annotations
type Transform = IdentityTransform;
type Backend = NativeBackend;

#[test]
fn identity_transform_is_bijective() {
    let transform = IdentityTransform;
    let values = vec![-10.0, -1.0, 0.0, 1.0, 10.0, std::f64::consts::PI, std::f64::consts::E];

    for &value in &values {
        let v = NativeBackend::from_f64(value);

        // Forward then inverse should return original
        let transformed = <Transform as ParameterTransform<Backend>>::transform(&transform, v);
        let recovered = <Transform as ParameterTransform<Backend>>::inverse_transform(&transform, transformed);
        assert!(
            (NativeBackend::to_f64(&recovered) - value).abs() < f64::EPSILON,
            "Failed bijection for value {value}"
        );

        // Inverse then forward should also return original
        let inverse_transformed = <Transform as ParameterTransform<Backend>>::inverse_transform(&transform, v);
        let recovered2 = <Transform as ParameterTransform<Backend>>::transform(&transform, inverse_transformed);
        assert!(
            (NativeBackend::to_f64(&recovered2) - value).abs() < f64::EPSILON,
            "Failed inverse bijection for value {value}"
        );
    }
}

#[test]
fn identity_transform_jacobian_is_zero() {
    let transform = IdentityTransform;
    let test_points = vec![-100.0, -1.0, 0.0, 1.0, 100.0];

    for &point in &test_points {
        let v = NativeBackend::from_f64(point);
        let log_jacobian = <Transform as ParameterTransform<Backend>>::log_abs_det_jacobian(&transform, v);

        assert!(
            NativeBackend::to_f64(&log_jacobian).abs() < f64::EPSILON,
            "Identity transform should have zero log Jacobian at {point}"
        );
    }
}

#[test]
fn identity_transform_accepts_all_values() {
    let transform = IdentityTransform;
    let edge_cases = vec![
        f64::NEG_INFINITY,
        f64::MIN,
        -1e308,
        0.0,
        f64::MIN_POSITIVE,
        1e308,
        f64::MAX,
        f64::INFINITY,
    ];

    for &value in &edge_cases {
        let v = NativeBackend::from_f64(value);
        assert!(
            <Transform as ParameterTransform<Backend>>::is_valid_constrained(&transform, v),
            "Identity transform should accept all values, including {value}"
        );
    }
}

#[test]
fn transform_trait_is_object_safe() {
    // Verify the trait can be used as a trait object
    let transform: Box<dyn ParameterTransform<NativeBackend>> = Box::new(IdentityTransform);

    let value = NativeBackend::from_f64(42.0);
    let transformed = transform.transform(value);
    let recovered = transform.inverse_transform(transformed);

    assert!((NativeBackend::to_f64(&recovered) - 42.0).abs() < f64::EPSILON);
}
