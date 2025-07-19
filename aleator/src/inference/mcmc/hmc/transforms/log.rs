use crate::inference::mcmc::hmc::transforms::ParameterTransform;
use aleator_core::backend::ComputationBackend;

/// Log transform for (0,∞) constrained parameters.
///
/// Maps (0,∞) → ℝ using log(x)
pub struct LogTransform;

impl<B: ComputationBackend> ParameterTransform<B> for LogTransform {
    fn transform(&self, constrained: B::Scalar) -> B::Scalar {
        // log(x) for x > 0
        B::log(&constrained)
    }

    fn inverse_transform(&self, unconstrained: B::Scalar) -> B::Scalar {
        // exp(y)
        B::exp(&unconstrained)
    }

    fn log_abs_det_jacobian(&self, unconstrained: B::Scalar) -> B::Scalar {
        // |d exp(y)/dy| = exp(y)
        // log|det| = log(exp(y)) = y
        unconstrained
    }

    fn is_valid_constrained(&self, constrained: B::Scalar) -> bool {
        B::to_f64(&constrained) > 0.0
    }
}

#[cfg(test)]
mod log_tests {
    use super::*;
    use aleator_core::backend::SimpleBackend;
    use approx::assert_relative_eq;

    #[test]
    fn test_log_transform_roundtrip() {
        let transform = LogTransform;

        // Test various positive values
        let test_values = vec![0.001, 0.1, 1.0, std::f64::consts::E, 10.0, 100.0, 1e6];

        for &x in &test_values {
            let constrained = SimpleBackend::from_f64(x);
            let unconstrained = <LogTransform as ParameterTransform<SimpleBackend>>::transform(&transform, constrained);
            let back =
                <LogTransform as ParameterTransform<SimpleBackend>>::inverse_transform(&transform, unconstrained);

            assert_relative_eq!(SimpleBackend::to_f64(&back), x, epsilon = 1e-10, max_relative = 1e-10);
        }
    }

    #[test]
    fn test_log_transform_values() {
        let transform = LogTransform;

        // log(1) = 0
        let one = SimpleBackend::from_f64(1.0);
        let log_one = <LogTransform as ParameterTransform<SimpleBackend>>::transform(&transform, one);
        assert_relative_eq!(SimpleBackend::to_f64(&log_one), 0.0, epsilon = 1e-10);

        // log(e) = 1
        let e = SimpleBackend::from_f64(std::f64::consts::E);
        let log_e = <LogTransform as ParameterTransform<SimpleBackend>>::transform(&transform, e);
        assert_relative_eq!(SimpleBackend::to_f64(&log_e), 1.0, epsilon = 1e-10);

        // exp(0) = 1
        let zero = SimpleBackend::from_f64(0.0);
        let exp_zero = <LogTransform as ParameterTransform<SimpleBackend>>::inverse_transform(&transform, zero);
        assert_relative_eq!(SimpleBackend::to_f64(&exp_zero), 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_log_jacobian() {
        let transform = LogTransform;

        // Jacobian determinant is just the unconstrained value
        let test_values = vec![-2.0, -1.0, 0.0, 1.0, 2.0, 5.0];

        for &y in &test_values {
            let unconstrained = SimpleBackend::from_f64(y);
            let log_jac =
                <LogTransform as ParameterTransform<SimpleBackend>>::log_abs_det_jacobian(&transform, unconstrained);
            assert_relative_eq!(SimpleBackend::to_f64(&log_jac), y, epsilon = 1e-10);
        }
    }

    #[test]
    fn test_log_validity() {
        let transform = LogTransform;

        assert!(
            <LogTransform as ParameterTransform<SimpleBackend>>::is_valid_constrained(
                &transform,
                SimpleBackend::from_f64(0.001)
            )
        );
        assert!(
            <LogTransform as ParameterTransform<SimpleBackend>>::is_valid_constrained(
                &transform,
                SimpleBackend::from_f64(1.0)
            )
        );
        assert!(
            <LogTransform as ParameterTransform<SimpleBackend>>::is_valid_constrained(
                &transform,
                SimpleBackend::from_f64(1000.0)
            )
        );

        assert!(
            !<LogTransform as ParameterTransform<SimpleBackend>>::is_valid_constrained(
                &transform,
                SimpleBackend::from_f64(0.0)
            )
        );
        assert!(
            !<LogTransform as ParameterTransform<SimpleBackend>>::is_valid_constrained(
                &transform,
                SimpleBackend::from_f64(-1.0)
            )
        );
        assert!(
            !<LogTransform as ParameterTransform<SimpleBackend>>::is_valid_constrained(
                &transform,
                SimpleBackend::from_f64(-0.001)
            )
        );
    }

    #[test]
    fn test_log_extreme_values() {
        let transform = LogTransform;

        // Test very small positive values
        let tiny = SimpleBackend::from_f64(1e-300);
        let log_tiny = <LogTransform as ParameterTransform<SimpleBackend>>::transform(&transform, tiny);
        let back_tiny = <LogTransform as ParameterTransform<SimpleBackend>>::inverse_transform(&transform, log_tiny);
        assert!(SimpleBackend::to_f64(&back_tiny) > 0.0);
        assert!(SimpleBackend::to_f64(&back_tiny).is_finite());

        // Test very large values
        let huge = SimpleBackend::from_f64(1e300);
        let log_huge = <LogTransform as ParameterTransform<SimpleBackend>>::transform(&transform, huge);
        let back_huge = <LogTransform as ParameterTransform<SimpleBackend>>::inverse_transform(&transform, log_huge);
        assert!(SimpleBackend::to_f64(&back_huge) > 0.0);
        assert!(SimpleBackend::to_f64(&back_huge).is_finite());
    }
}
