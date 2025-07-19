//! Property-based tests for HMC parameter transformations.
//!
//! Uses proptest to verify mathematical properties and invariants
//! of parameter transformations.

use aleator::inference::mcmc::hmc::{IdentityTransform, ParameterTransform};
use aleator_core::backend::{ComputationBackend, SimpleBackend};
use proptest::prelude::*;

// Helper to avoid verbose type annotations
type Transform = IdentityTransform;
type Backend = SimpleBackend;

// Strategy for finite f64 values
prop_compose! {
    fn finite_f64()(val in any::<f64>()) -> f64 {
        if val.is_finite() {
            val
        } else {
            0.0
        }
    }
}

proptest! {
    #[test]
    fn identity_transform_is_involution(x in finite_f64()) {
        let transform = IdentityTransform;
        let value = SimpleBackend::from_f64(x);

        // Property: transform(transform(x)) = x (involution)
        let once = <Transform as ParameterTransform<Backend>>::transform(&transform, value);
        let twice = <Transform as ParameterTransform<Backend>>::transform(&transform, once);

        prop_assert!(
            (SimpleBackend::to_f64(&twice) - x).abs() < 1e-10,
            "Identity transform should be an involution"
        );
    }

    #[test]
    fn identity_transform_preserves_ordering(x in finite_f64(), y in finite_f64()) {
        let transform = IdentityTransform;
        let vx = SimpleBackend::from_f64(x);
        let vy = SimpleBackend::from_f64(y);

        let tx = <Transform as ParameterTransform<Backend>>::transform(&transform, vx);
        let ty = <Transform as ParameterTransform<Backend>>::transform(&transform, vy);

        // Property: if x < y then transform(x) < transform(y)
        if x < y {
            prop_assert!(
                SimpleBackend::to_f64(&tx) < SimpleBackend::to_f64(&ty),
                "Identity transform should preserve ordering"
            );
        } else if x > y {
            prop_assert!(
                SimpleBackend::to_f64(&tx) > SimpleBackend::to_f64(&ty),
                "Identity transform should preserve ordering"
            );
        } else {
            prop_assert!(
                (SimpleBackend::to_f64(&tx) - SimpleBackend::to_f64(&ty)).abs() < f64::EPSILON,
                "Identity transform should preserve equality"
            );
        }
    }

    #[test]
    fn identity_transform_jacobian_independent_of_input(x in finite_f64()) {
        let transform = IdentityTransform;
        let value = SimpleBackend::from_f64(x);

        let log_jacobian = <Transform as ParameterTransform<Backend>>::log_abs_det_jacobian(&transform, value);

        // Property: Jacobian of identity is always 1, so log is always 0
        prop_assert!(
            SimpleBackend::to_f64(&log_jacobian).abs() < f64::EPSILON,
            "Identity transform log Jacobian should always be zero"
        );
    }

    #[test]
    fn transform_inverse_composition_is_identity(x in finite_f64()) {
        let transform = IdentityTransform;
        let value = SimpleBackend::from_f64(x);

        // Property: inverse(transform(x)) = x
        let transformed = <Transform as ParameterTransform<Backend>>::transform(&transform, value);
        let recovered = <Transform as ParameterTransform<Backend>>::inverse_transform(&transform, transformed);

        prop_assert!(
            (SimpleBackend::to_f64(&recovered) - x).abs() < 1e-10,
            "transform followed by inverse should yield identity"
        );

        // Property: transform(inverse(x)) = x
        let inverse_first = <Transform as ParameterTransform<Backend>>::inverse_transform(&transform, value);
        let recovered2 = <Transform as ParameterTransform<Backend>>::transform(&transform, inverse_first);

        prop_assert!(
            (SimpleBackend::to_f64(&recovered2) - x).abs() < 1e-10,
            "inverse followed by transform should yield identity"
        );
    }

    #[test]
    fn identity_transform_validity_is_universal(x in any::<f64>()) {
        let transform = IdentityTransform;
        let value = SimpleBackend::from_f64(x);

        // Property: identity transform should accept any f64 value
        prop_assert!(
            <Transform as ParameterTransform<Backend>>::is_valid_constrained(&transform, value),
            "Identity transform should accept all f64 values"
        );
    }
}
