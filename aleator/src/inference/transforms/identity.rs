//! Identity transformation for unconstrained parameters.

use super::ParameterTransform;

/// Identity transform for unconstrained parameters.
///
/// This transform does nothing - it passes values through unchanged.
/// It's used for parameters that don't have any constraints.
#[derive(Debug, Clone, Copy)]
pub struct IdentityTransform;

impl ParameterTransform for IdentityTransform {
    fn transform(&self, constrained: f64) -> f64 {
        constrained
    }

    fn inverse_transform(&self, unconstrained: f64) -> f64 {
        unconstrained
    }

    fn log_abs_det_jacobian(&self, _unconstrained: f64) -> f64 {
        // For identity transform, jacobian is 1, log(1) = 0
        0.0
    }

    fn is_valid_constrained(&self, _constrained: f64) -> bool {
        true // All values are valid
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_transform_preserves_zero() {
        let transform = IdentityTransform;
        let zero = 0.0;

        // Internal detail: identity transform should preserve exact zero
        let result = transform.transform(zero);
        assert!(result.abs() < f64::EPSILON);
    }

    #[test]
    fn identity_transform_has_zero_jacobian() {
        let transform = IdentityTransform;
        let value = 42.0;

        // Internal detail: log jacobian is always exactly zero
        let log_jac = transform.log_abs_det_jacobian(value);
        assert!(log_jac.abs() < f64::EPSILON);
    }
}
