use aleator_core::backend::ComputationBackend;

use super::ParameterTransform;

/// Logit transform for (0,1) constrained parameters.
///
/// Maps (0,1) → ℝ using logit(p) = log(p/(1-p))
pub struct LogitTransform;

impl<B: ComputationBackend> ParameterTransform<B> for LogitTransform {
    fn transform(&self, constrained: B::Scalar) -> B::Scalar {
        // logit(p) = log(p / (1 - p))
        let one = B::from_f64(1.0);
        let p = constrained;
        let one_minus_p = B::sub(&one, &p);
        let ratio = B::div(&p, &one_minus_p);
        B::log(&ratio)
    }

    fn inverse_transform(&self, unconstrained: B::Scalar) -> B::Scalar {
        // sigmoid(x) = 1 / (1 + exp(-x))
        // For numerical stability, use different formulations based on sign
        let x = unconstrained;
        let one = B::from_f64(1.0);

        if B::to_f64(&x) >= 0.0 {
            // For x >= 0: sigmoid(x) = 1 / (1 + exp(-x))
            let neg_x = B::neg(&x);
            let exp_neg_x = B::exp(&neg_x);
            let denominator = B::add(&one, &exp_neg_x);
            B::div(&one, &denominator)
        } else {
            // For x < 0: sigmoid(x) = exp(x) / (1 + exp(x))
            let exp_x = B::exp(&x);
            let denominator = B::add(&one, &exp_x);
            B::div(&exp_x, &denominator)
        }
    }

    fn log_abs_det_jacobian(&self, unconstrained: B::Scalar) -> B::Scalar {
        // |d sigmoid/dx| = sigmoid(x) * (1 - sigmoid(x))
        // log|det| = log(sigmoid(x)) + log(1 - sigmoid(x))
        //          = log(sigmoid(x) * (1 - sigmoid(x)))
        //          = -log(1 + exp(x)) - log(1 + exp(-x))
        //
        // For numerical stability:
        // = -log(1 + exp(x)) - log(1 + exp(-x))
        // = -log((1 + exp(x))(1 + exp(-x)))
        // = -log(1 + exp(x) + exp(-x) + 1)
        // = -log(2 + exp(x) + exp(-x))
        // = -log(2(1 + cosh(x)/2))
        // = -log(2) - log(1 + cosh(x)/2)

        let x = unconstrained;
        let abs_x = B::abs(&x);

        // For numerical stability, use: -|x| - 2*log(1 + exp(-|x|))
        let neg_abs_x = B::neg(&abs_x);
        let exp_neg_abs_x = B::exp(&neg_abs_x);
        let one_plus_exp = B::add(&B::from_f64(1.0), &exp_neg_abs_x);
        let log_one_plus_exp = B::log(&one_plus_exp);
        let two_log = B::mul(&B::from_f64(2.0), &log_one_plus_exp);
        B::sub(&neg_abs_x, &two_log)
    }

    fn is_valid_constrained(&self, constrained: B::Scalar) -> bool {
        let p = B::to_f64(&constrained);
        p > 0.0 && p < 1.0
    }
}

#[cfg(test)]
mod logit_tests {
    use super::*;
    use aleator_core::backend::NativeBackend;
    use approx::assert_relative_eq;

    #[test]
    fn test_logit_transform_roundtrip() {
        let transform = LogitTransform;

        // Test various values in (0,1)
        let test_values = vec![0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.01];

        for &p in &test_values {
            let constrained = NativeBackend::from_f64(p);
            let unconstrained =
                <LogitTransform as ParameterTransform<NativeBackend>>::transform(&transform, constrained);
            let back =
                <LogitTransform as ParameterTransform<NativeBackend>>::inverse_transform(&transform, unconstrained);

            assert_relative_eq!(NativeBackend::to_f64(&back), p, epsilon = 1e-10, max_relative = 1e-10);
        }
    }

    #[test]
    fn test_logit_transform_values() {
        let transform = LogitTransform;

        // logit(0.5) = log(0.5/0.5) = log(1) = 0
        let half = NativeBackend::from_f64(0.5);
        let logit_half = <LogitTransform as ParameterTransform<NativeBackend>>::transform(&transform, half);
        assert_relative_eq!(NativeBackend::to_f64(&logit_half), 0.0, epsilon = 1e-10);

        // logit(0.73105...) ≈ 1
        let p = NativeBackend::from_f64(1.0 / (1.0 + (-1.0_f64).exp()));
        let logit_p = <LogitTransform as ParameterTransform<NativeBackend>>::transform(&transform, p);
        assert_relative_eq!(NativeBackend::to_f64(&logit_p), 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_logit_jacobian() {
        let transform = LogitTransform;

        // At x=0, sigmoid(0) = 0.5, so jacobian = 0.5 * 0.5 = 0.25
        // log(0.25) = log(1/4) = -log(4) ≈ -1.386
        let zero = NativeBackend::from_f64(0.0);
        let log_jac = <LogitTransform as ParameterTransform<NativeBackend>>::log_abs_det_jacobian(&transform, zero);
        assert_relative_eq!(NativeBackend::to_f64(&log_jac), (0.25_f64).ln(), epsilon = 1e-10);
    }

    #[test]
    fn test_logit_validity() {
        let transform = LogitTransform;

        assert!(
            <LogitTransform as ParameterTransform<NativeBackend>>::is_valid_constrained(
                &transform,
                NativeBackend::from_f64(0.5)
            )
        );
        assert!(
            <LogitTransform as ParameterTransform<NativeBackend>>::is_valid_constrained(
                &transform,
                NativeBackend::from_f64(0.001)
            )
        );
        assert!(
            <LogitTransform as ParameterTransform<NativeBackend>>::is_valid_constrained(
                &transform,
                NativeBackend::from_f64(0.999)
            )
        );

        assert!(
            !<LogitTransform as ParameterTransform<NativeBackend>>::is_valid_constrained(
                &transform,
                NativeBackend::from_f64(0.0)
            )
        );
        assert!(
            !<LogitTransform as ParameterTransform<NativeBackend>>::is_valid_constrained(
                &transform,
                NativeBackend::from_f64(1.0)
            )
        );
        assert!(
            !<LogitTransform as ParameterTransform<NativeBackend>>::is_valid_constrained(
                &transform,
                NativeBackend::from_f64(-0.1)
            )
        );
        assert!(
            !<LogitTransform as ParameterTransform<NativeBackend>>::is_valid_constrained(
                &transform,
                NativeBackend::from_f64(1.1)
            )
        );
    }

    #[test]
    fn test_logit_numerical_stability() {
        let transform = LogitTransform;

        // Test extreme values
        let test_cases = vec![(0.999_999, true), (0.000_001, true), (1e-10, true), (1.0 - 1e-10, true)];

        for (p, should_work) in test_cases {
            let constrained = NativeBackend::from_f64(p);
            if should_work {
                let unconstrained =
                    <LogitTransform as ParameterTransform<NativeBackend>>::transform(&transform, constrained);
                let back =
                    <LogitTransform as ParameterTransform<NativeBackend>>::inverse_transform(&transform, unconstrained);
                let back_val = NativeBackend::to_f64(&back);

                // Check we get a reasonable value back
                assert!(back_val > 0.0 && back_val < 1.0);
                assert!(back_val.is_finite());
            }
        }
    }
}
