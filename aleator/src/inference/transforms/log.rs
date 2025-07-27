use super::ParameterTransform;

/// Log transform for (0,∞) constrained parameters.
///
/// Maps (0,∞) → ℝ using log(x)
pub struct LogTransform;

impl ParameterTransform for LogTransform {
    fn transform(&self, constrained: f64) -> f64 {
        // log(x) for x > 0
        constrained.ln()
    }

    fn inverse_transform(&self, unconstrained: f64) -> f64 {
        // exp(y)
        unconstrained.exp()
    }

    fn log_abs_det_jacobian(&self, unconstrained: f64) -> f64 {
        // |d exp(y)/dy| = exp(y)
        // log|det| = log(exp(y)) = y
        unconstrained
    }

    fn is_valid_constrained(&self, constrained: f64) -> bool {
        constrained > 0.0
    }
}

#[cfg(test)]
mod log_tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_log_transform_roundtrip() {
        let transform = LogTransform;
        let test_values = vec![0.001, 0.1, 1.0, std::f64::consts::E, 10.0, 100.0, 1e6];

        for &x in &test_values {
            let unconstrained = transform.transform(x);
            let back = transform.inverse_transform(unconstrained);
            assert_relative_eq!(back, x, epsilon = 1e-10, max_relative = 1e-10);
        }
    }

    #[test]
    fn test_log_transform_values() {
        let transform = LogTransform;

        // log(1) = 0
        let log_one = transform.transform(1.0);
        assert_relative_eq!(log_one, 0.0, epsilon = 1e-10);

        // log(e) = 1
        let log_e = transform.transform(std::f64::consts::E);
        assert_relative_eq!(log_e, 1.0, epsilon = 1e-10);

        // exp(0) = 1
        let exp_zero = transform.inverse_transform(0.0);
        assert_relative_eq!(exp_zero, 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_log_jacobian() {
        let transform = LogTransform;
        let test_values = vec![-2.0, -1.0, 0.0, 1.0, 2.0, 5.0];

        for &y in &test_values {
            let log_jac = transform.log_abs_det_jacobian(y);
            assert_relative_eq!(log_jac, y, epsilon = 1e-10);
        }
    }

    #[test]
    fn test_log_validity() {
        let transform = LogTransform;

        assert!(transform.is_valid_constrained(0.001));
        assert!(transform.is_valid_constrained(1.0));
        assert!(transform.is_valid_constrained(1000.0));

        assert!(!transform.is_valid_constrained(0.0));
        assert!(!transform.is_valid_constrained(-1.0));
        assert!(!transform.is_valid_constrained(-0.001));
    }

    #[test]
    fn test_log_extreme_values() {
        let transform = LogTransform;

        // Test very small positive values
        let log_tiny = transform.transform(1e-300);
        let back_tiny = transform.inverse_transform(log_tiny);
        assert!(back_tiny > 0.0);
        assert!(back_tiny.is_finite());

        // Test very large values
        let log_huge = transform.transform(1e300);
        let back_huge = transform.inverse_transform(log_huge);
        assert!(back_huge > 0.0);
        assert!(back_huge.is_finite());
    }
}
