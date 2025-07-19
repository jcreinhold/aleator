//! Safety tests for HMC parameter transformations.
//!
//! Tests edge cases and error conditions to ensure robust handling
//! of extreme inputs and numerical stability.

use aleator::inference::mcmc::hmc::{IdentityTransform, ParameterTransform};
use aleator_core::backend::{ComputationBackend, SimpleBackend};

// Helper to avoid verbose type annotations
type Transform = IdentityTransform;
type Backend = SimpleBackend;

#[test]
fn identity_transform_handles_nan() {
    let transform = IdentityTransform;
    let nan = SimpleBackend::from_f64(f64::NAN);

    // Transform should pass through NaN unchanged
    let transformed = <Transform as ParameterTransform<Backend>>::transform(&transform, nan);
    assert!(SimpleBackend::to_f64(&transformed).is_nan());

    let inverse_transformed = <Transform as ParameterTransform<Backend>>::inverse_transform(&transform, nan);
    assert!(SimpleBackend::to_f64(&inverse_transformed).is_nan());

    // Jacobian of NaN should be 0 (since log(1) = 0, regardless of input)
    let log_jacobian = <Transform as ParameterTransform<Backend>>::log_abs_det_jacobian(&transform, nan);
    assert!(SimpleBackend::to_f64(&log_jacobian).abs() < f64::EPSILON);

    // NaN should still be considered "valid" for identity transform
    assert!(<Transform as ParameterTransform<Backend>>::is_valid_constrained(
        &transform, nan
    ));
}

#[test]
fn identity_transform_handles_infinities() {
    let transform = IdentityTransform;

    // Test positive infinity
    let pos_inf = SimpleBackend::from_f64(f64::INFINITY);
    let transformed_pos = <Transform as ParameterTransform<Backend>>::transform(&transform, pos_inf);
    assert!(
        SimpleBackend::to_f64(&transformed_pos).is_infinite()
            && SimpleBackend::to_f64(&transformed_pos).is_sign_positive()
    );
    assert!(<Transform as ParameterTransform<Backend>>::is_valid_constrained(
        &transform, pos_inf
    ));

    // Test negative infinity
    let neg_inf = SimpleBackend::from_f64(f64::NEG_INFINITY);
    let transformed_neg = <Transform as ParameterTransform<Backend>>::transform(&transform, neg_inf);
    assert!(
        SimpleBackend::to_f64(&transformed_neg).is_infinite()
            && SimpleBackend::to_f64(&transformed_neg).is_sign_negative()
    );
    assert!(<Transform as ParameterTransform<Backend>>::is_valid_constrained(
        &transform, neg_inf
    ));

    // Jacobian should still be zero for infinities
    assert!(
        SimpleBackend::to_f64(&<Transform as ParameterTransform<Backend>>::log_abs_det_jacobian(
            &transform, pos_inf
        ))
        .abs()
            < f64::EPSILON
    );
    assert!(
        SimpleBackend::to_f64(&<Transform as ParameterTransform<Backend>>::log_abs_det_jacobian(
            &transform, neg_inf
        ))
        .abs()
            < f64::EPSILON
    );
}

#[test]
fn identity_transform_handles_extreme_values() {
    let transform = IdentityTransform;
    let extreme_values = vec![
        f64::MIN,
        f64::MAX,
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        1e-308,
        -1e-308,
        1e308,
        -1e308,
    ];

    for &value in &extreme_values {
        let v = SimpleBackend::from_f64(value);

        // Transform should preserve exact value
        let transformed = <Transform as ParameterTransform<Backend>>::transform(&transform, v);
        // For extreme values, we need exact preservation
        let transformed_val = SimpleBackend::to_f64(&transformed);
        assert!(
            transformed_val.to_bits() == value.to_bits(),
            "Failed to preserve extreme value {value}"
        );

        // Inverse should also preserve
        let inverse = <Transform as ParameterTransform<Backend>>::inverse_transform(&transform, v);
        let inverse_val = SimpleBackend::to_f64(&inverse);
        assert!(
            inverse_val.to_bits() == value.to_bits(),
            "Failed to preserve extreme value {value} in inverse"
        );

        // All extreme values should be valid
        assert!(
            <Transform as ParameterTransform<Backend>>::is_valid_constrained(&transform, v),
            "Extreme value {value} should be valid"
        );
    }
}

#[test]
fn identity_transform_numerical_stability() {
    let transform = IdentityTransform;

    // Test values near zero
    let near_zero_values = vec![
        f64::EPSILON,
        -f64::EPSILON,
        f64::EPSILON * 0.5,
        -f64::EPSILON * 0.5,
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
    ];

    for &value in &near_zero_values {
        let v = SimpleBackend::from_f64(value);

        // Multiple round trips should maintain precision
        let mut current = v;
        for _ in 0..100 {
            current = <Transform as ParameterTransform<Backend>>::transform(&transform, current);
            current = <Transform as ParameterTransform<Backend>>::inverse_transform(&transform, current);
        }

        // Check that the value is preserved exactly
        let current_val = SimpleBackend::to_f64(&current);
        assert!(
            current_val.to_bits() == value.to_bits(),
            "Numerical precision lost after multiple transforms for {value}"
        );
    }
}

#[test]
fn identity_transform_preserves_special_values() {
    let transform = IdentityTransform;

    // Test special mathematical constants
    let special_values = vec![
        0.0,
        -0.0, // Negative zero
        1.0,
        -1.0,
        std::f64::consts::PI,
        std::f64::consts::E,
        std::f64::consts::SQRT_2,
    ];

    for &value in &special_values {
        let v = SimpleBackend::from_f64(value);
        let transformed = <Transform as ParameterTransform<Backend>>::transform(&transform, v);

        // Use binary comparison for exact equality (including -0.0 vs 0.0)
        assert_eq!(
            SimpleBackend::to_f64(&transformed).to_bits(),
            value.to_bits(),
            "Failed to preserve exact representation of {value}"
        );
    }
}
