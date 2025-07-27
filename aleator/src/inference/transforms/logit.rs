//! Logit transformation for (0,1) constrained parameters.

use super::ParameterTransform;

/// Logit transform for (0,1) constrained parameters.
///
/// Maps (0,1) → ℝ using log(p/(1-p))
pub struct LogitTransform;

impl ParameterTransform for LogitTransform {
    fn transform(&self, constrained: f64) -> f64 {
        // log(p/(1-p)) for p in (0,1)
        (constrained / (1.0 - constrained)).ln()
    }

    fn inverse_transform(&self, unconstrained: f64) -> f64 {
        // sigmoid: 1/(1 + exp(-x))
        let exp_neg_x = (-unconstrained).exp();
        1.0 / (1.0 + exp_neg_x)
    }

    fn log_abs_det_jacobian(&self, unconstrained: f64) -> f64 {
        // sigmoid(x) = 1/(1 + exp(-x))
        // |d sigmoid/dx| = sigmoid(x) * (1 - sigmoid(x))
        // log|det| = log(sigmoid(x)) + log(1 - sigmoid(x))
        //          = log(1/(1+exp(-x))) + log(exp(-x)/(1+exp(-x)))
        //          = -log(1+exp(-x)) + (-x - log(1+exp(-x)))
        //          = -x - 2*log(1+exp(-x))

        // For numerical stability:
        // if x > 0: -x - 2*log(1 + exp(-x))
        // if x <= 0: -x - 2*log(exp(x) + 1) + x = -2*log(exp(x) + 1)
        if unconstrained > 0.0 {
            2.0f64.mul_add(-(-unconstrained).exp().ln_1p(), -unconstrained)
        } else {
            -2.0 * unconstrained.exp().ln_1p()
        }
    }

    fn is_valid_constrained(&self, constrained: f64) -> bool {
        constrained > 0.0 && constrained < 1.0
    }
}

#[cfg(test)]
mod logit_tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_logit_transform_roundtrip() {
        let transform = LogitTransform;
        let test_values = vec![0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.01];

        for &p in &test_values {
            let unconstrained = transform.transform(p);
            let back = transform.inverse_transform(unconstrained);
            assert_relative_eq!(back, p, epsilon = 1e-10, max_relative = 1e-10);
        }
    }

    #[test]
    fn test_logit_transform_values() {
        let transform = LogitTransform;

        // logit(0.5) = log(0.5/0.5) = log(1) = 0
        let logit_half = transform.transform(0.5);
        assert_relative_eq!(logit_half, 0.0, epsilon = 1e-10);

        // logit(0.73105...) ≈ 1
        let p = 1.0 / (1.0 + (-1.0_f64).exp());
        let logit_p = transform.transform(p);
        assert_relative_eq!(logit_p, 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_logit_jacobian() {
        let transform = LogitTransform;

        // At x=0, sigmoid(0) = 0.5, so jacobian = 0.5 * 0.5 = 0.25
        // log(0.25) = log(1/4) = -log(4) ≈ -1.386
        let log_jac = transform.log_abs_det_jacobian(0.0);
        assert_relative_eq!(log_jac, (0.25_f64).ln(), epsilon = 1e-10);
    }

    #[test]
    fn test_logit_validity() {
        let transform = LogitTransform;

        assert!(transform.is_valid_constrained(0.5));
        assert!(transform.is_valid_constrained(0.001));
        assert!(transform.is_valid_constrained(0.999));

        assert!(!transform.is_valid_constrained(0.0));
        assert!(!transform.is_valid_constrained(1.0));
        assert!(!transform.is_valid_constrained(-0.1));
        assert!(!transform.is_valid_constrained(1.1));
    }

    #[test]
    fn test_logit_numerical_stability() {
        let transform = LogitTransform;

        // Test extreme values
        let test_cases = vec![0.999_999, 0.000_001, 1e-10, 1.0 - 1e-10];

        for p in test_cases {
            let unconstrained = transform.transform(p);
            let back = transform.inverse_transform(unconstrained);

            // Check we get a reasonable value back
            assert!(back > 0.0 && back < 1.0);
            assert!(back.is_finite());
        }
    }
}
