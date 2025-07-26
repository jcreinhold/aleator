use crate::backend::float_type::AleatorFloat;
use crate::backend::{ComputeBackend, TensorOps};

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
