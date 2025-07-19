//! Identity transformation for unconstrained parameters.

use super::ParameterTransform;
use aleator_core::backend::ComputationBackend;

/// Identity transform for unconstrained parameters.
///
/// This transform does nothing - it passes values through unchanged.
/// It's used for parameters that don't have any constraints.
#[derive(Debug, Clone, Copy)]
pub struct IdentityTransform;

impl<B: ComputationBackend> ParameterTransform<B> for IdentityTransform {
    fn transform(&self, constrained: B::Scalar) -> B::Scalar {
        constrained
    }

    fn inverse_transform(&self, unconstrained: B::Scalar) -> B::Scalar {
        unconstrained
    }

    fn log_abs_det_jacobian(&self, _unconstrained: B::Scalar) -> B::Scalar {
        B::from_f64(0.0) // Jacobian is 1, log(1) = 0
    }

    fn is_valid_constrained(&self, _constrained: B::Scalar) -> bool {
        true // All values are valid
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aleator_core::backend::NativeBackend;

    // Minimal unit test for internal implementation details
    #[test]
    fn identity_transform_preserves_zero() {
        let transform = IdentityTransform;
        let zero = NativeBackend::from_f64(0.0);

        // Internal detail: identity transform should preserve exact zero
        let result = <IdentityTransform as ParameterTransform<NativeBackend>>::transform(&transform, zero);
        assert!(NativeBackend::to_f64(&result).abs() < f64::EPSILON);
    }

    #[test]
    fn identity_transform_has_zero_jacobian() {
        let transform = IdentityTransform;
        let value = NativeBackend::from_f64(42.0);

        // Internal detail: log jacobian is always exactly zero
        let log_jac = <IdentityTransform as ParameterTransform<NativeBackend>>::log_abs_det_jacobian(&transform, value);
        assert!(NativeBackend::to_f64(&log_jac).abs() < f64::EPSILON);
    }
}
