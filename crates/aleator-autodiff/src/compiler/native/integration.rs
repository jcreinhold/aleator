//! Integration layer for high-performance native transforms.
//!
//! This module provides the glue between the Cranelift compiler and our
//! native transform implementations, dramatically reducing compilation time.

use super::transforms::ScalarTransforms;
use crate::compiler::graphs::nodes::Constraint;

/// Helper to decide which transform strategy to use based on context.
pub struct TransformIntegration;

impl TransformIntegration {
    /// Apply a transform using the native implementation when possible.
    ///
    /// Returns Some((transformed, `log_jacobian`)) if native was used, None otherwise.
    pub fn try_native_transform(constraint: &Constraint, unconstrained_value: f64) -> Option<(f64, f64)> {
        match constraint {
            Constraint::Positive => Some(ScalarTransforms::exp_with_jacobian(unconstrained_value)),
            Constraint::UnitInterval => Some(ScalarTransforms::sigmoid_with_jacobian(unconstrained_value)),
            Constraint::Unconstrained => {
                // No transform needed, log Jacobian = 0
                Some((unconstrained_value, 0.0))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used)]
    #![allow(clippy::unwrap_used)]

    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_native_transforms() {
        // Test exp transform
        let (value, jacobian) = TransformIntegration::try_native_transform(&Constraint::Positive, 2.0)
            .expect("Should return native transform");
        assert_relative_eq!(value, 2.0_f64.exp(), epsilon = 1e-10);
        assert_relative_eq!(jacobian, 2.0, epsilon = 1e-10);

        // Test sigmoid transform
        let (value, jacobian) = TransformIntegration::try_native_transform(&Constraint::UnitInterval, 0.0)
            .expect("Should return native transform");
        assert_relative_eq!(value, 0.5, epsilon = 1e-10);
        assert_relative_eq!(jacobian, 0.5_f64.ln() + 0.5_f64.ln(), epsilon = 1e-10);

        // Test unconstrained (identity)
        let (value, jacobian) = TransformIntegration::try_native_transform(&Constraint::Unconstrained, 3.1)
            .expect("Should return native transform");
        assert_relative_eq!(value, 3.1, epsilon = 1e-10);
        assert_relative_eq!(jacobian, 0.0, epsilon = 1e-10);
    }
}
