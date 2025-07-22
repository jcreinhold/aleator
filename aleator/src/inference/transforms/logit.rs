use aleator_core::backend::float_type::AleatorFloat;
use aleator_core::backend::{ComputeBackend, TensorOps};

use super::ParameterTransform;

/// Logit transform for (0,1) constrained parameters.
///
/// Maps (0,1) → ℝ using logit(p) = log(p/(1-p))
pub struct LogitTransform;

impl<B: ComputeBackend> ParameterTransform<B> for LogitTransform {
    fn transform(&self, backend: &B, constrained: &B::Tensor) -> B::Tensor {
        // logit(p) = log(p / (1 - p))
        let one = backend.scalar(B::Scalar::one());
        let p = constrained;
        let one_minus_p = backend.sub(&one, p);
        let ratio = backend.div(p, &one_minus_p);
        backend.log(&ratio)
    }

    fn inverse_transform(&self, backend: &B, unconstrained: &B::Tensor) -> B::Tensor {
        // sigmoid(x) = 1 / (1 + exp(-x))
        // For numerical stability, use different formulations based on sign
        let x = unconstrained;
        let one = backend.scalar(B::Scalar::one());
        let x_scalar = x.as_scalar(); // Now handles both scalar and [1] shaped tensors

        if x_scalar >= B::Scalar::zero() {
            // For x >= 0: sigmoid(x) = 1 / (1 + exp(-x))
            let neg_x = backend.neg(x);
            let exp_neg_x = backend.exp(&neg_x);
            let denominator = backend.add(&one, &exp_neg_x);
            backend.div(&one, &denominator)
        } else {
            // For x < 0: sigmoid(x) = exp(x) / (1 + exp(x))
            let exp_x = backend.exp(x);
            let denominator = backend.add(&one, &exp_x);
            backend.div(&exp_x, &denominator)
        }
    }

    fn log_abs_det_jacobian(&self, backend: &B, unconstrained: &B::Tensor) -> B::Tensor {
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
        let abs_x = backend.abs(x);

        // For numerical stability, use: -|x| - 2*log(1 + exp(-|x|))
        let neg_abs_x = backend.neg(&abs_x);
        let exp_neg_abs_x = backend.exp(&neg_abs_x);
        let one = backend.scalar(B::Scalar::one());
        let one_plus_exp = backend.add(&one, &exp_neg_abs_x);
        let log_one_plus_exp = backend.log(&one_plus_exp);
        let two = backend.scalar(B::Scalar::from_f64(2.0));
        let two_log = backend.mul(&two, &log_one_plus_exp);
        backend.sub(&neg_abs_x, &two_log)
    }

    fn is_valid_constrained(&self, constrained: &B::Tensor) -> bool {
        let p = constrained.as_scalar();
        p > B::Scalar::zero() && p < B::Scalar::one()
    }
}

#[cfg(test)]
mod logit_tests {
    use super::*;
    use aleator_core::backend::{NativeBackend, TensorOps};
    use approx::assert_relative_eq;

    #[test]
    fn test_logit_transform_roundtrip() {
        let backend = NativeBackend::<f64>::new();
        let transform = LogitTransform;

        // Test various values in (0,1)
        let test_values = vec![0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.01];

        for &p in &test_values {
            let constrained = backend.scalar(p);
            let unconstrained = <LogitTransform as ParameterTransform<NativeBackend<f64>>>::transform(
                &transform,
                &backend,
                &constrained,
            );
            let back = <LogitTransform as ParameterTransform<NativeBackend<f64>>>::inverse_transform(
                &transform,
                &backend,
                &unconstrained,
            );

            assert_relative_eq!(back.as_scalar(), p, epsilon = 1e-10, max_relative = 1e-10);
        }
    }

    #[test]
    fn test_logit_transform_values() {
        let backend = NativeBackend::<f64>::new();
        let transform = LogitTransform;

        // logit(0.5) = log(0.5/0.5) = log(1) = 0
        let half = backend.scalar(0.5);
        let logit_half =
            <LogitTransform as ParameterTransform<NativeBackend<f64>>>::transform(&transform, &backend, &half);
        assert_relative_eq!(logit_half.as_scalar(), 0.0, epsilon = 1e-10);

        // logit(0.73105...) ≈ 1
        let p = backend.scalar(1.0 / (1.0 + (-1.0_f64).exp()));
        let logit_p = <LogitTransform as ParameterTransform<NativeBackend<f64>>>::transform(&transform, &backend, &p);
        assert_relative_eq!(logit_p.as_scalar(), 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_logit_jacobian() {
        let backend = NativeBackend::<f64>::new();
        let transform = LogitTransform;

        // At x=0, sigmoid(0) = 0.5, so jacobian = 0.5 * 0.5 = 0.25
        // log(0.25) = log(1/4) = -log(4) ≈ -1.386
        let zero = backend.scalar(0.0);
        let log_jac = <LogitTransform as ParameterTransform<NativeBackend<f64>>>::log_abs_det_jacobian(
            &transform, &backend, &zero,
        );
        assert_relative_eq!(log_jac.as_scalar(), (0.25_f64).ln(), epsilon = 1e-10);
    }

    #[test]
    fn test_logit_validity() {
        let backend = NativeBackend::<f64>::new();
        let transform = LogitTransform;

        assert!(
            <LogitTransform as ParameterTransform<NativeBackend<f64>>>::is_valid_constrained(
                &transform,
                &backend.scalar(0.5)
            )
        );
        assert!(
            <LogitTransform as ParameterTransform<NativeBackend<f64>>>::is_valid_constrained(
                &transform,
                &backend.scalar(0.001)
            )
        );
        assert!(
            <LogitTransform as ParameterTransform<NativeBackend<f64>>>::is_valid_constrained(
                &transform,
                &backend.scalar(0.999)
            )
        );

        assert!(
            !<LogitTransform as ParameterTransform<NativeBackend<f64>>>::is_valid_constrained(
                &transform,
                &backend.scalar(0.0)
            )
        );
        assert!(
            !<LogitTransform as ParameterTransform<NativeBackend<f64>>>::is_valid_constrained(
                &transform,
                &backend.scalar(1.0)
            )
        );
        assert!(
            !<LogitTransform as ParameterTransform<NativeBackend<f64>>>::is_valid_constrained(
                &transform,
                &backend.scalar(-0.1)
            )
        );
        assert!(
            !<LogitTransform as ParameterTransform<NativeBackend<f64>>>::is_valid_constrained(
                &transform,
                &backend.scalar(1.1)
            )
        );
    }

    #[test]
    fn test_logit_numerical_stability() {
        let backend = NativeBackend::<f64>::new();
        let transform = LogitTransform;

        // Test extreme values
        let test_cases = vec![(0.999_999, true), (0.000_001, true), (1e-10, true), (1.0 - 1e-10, true)];

        for (p, should_work) in test_cases {
            let constrained = backend.scalar(p);
            if should_work {
                let unconstrained = <LogitTransform as ParameterTransform<NativeBackend<f64>>>::transform(
                    &transform,
                    &backend,
                    &constrained,
                );
                let back = <LogitTransform as ParameterTransform<NativeBackend<f64>>>::inverse_transform(
                    &transform,
                    &backend,
                    &unconstrained,
                );
                let back_val = back.as_scalar();

                // Check we get a reasonable value back
                assert!(back_val > 0.0 && back_val < 1.0);
                assert!(back_val.is_finite());
            }
        }
    }
}
