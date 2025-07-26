use super::ParameterTransform;
use crate::backend::float_type::AleatorFloat;
use crate::backend::{ComputeBackend, TensorOps};

/// Log transform for (0,∞) constrained parameters.
///
/// Maps (0,∞) → ℝ using log(x)
pub struct LogTransform;

impl<B: ComputeBackend> ParameterTransform<B> for LogTransform {
    fn transform(&self, backend: &B, constrained: &B::Tensor) -> B::Tensor {
        // log(x) for x > 0
        backend.log(constrained)
    }

    fn inverse_transform(&self, backend: &B, unconstrained: &B::Tensor) -> B::Tensor {
        // exp(y)
        backend.exp(unconstrained)
    }

    fn log_abs_det_jacobian(&self, _backend: &B, unconstrained: &B::Tensor) -> B::Tensor {
        // |d exp(y)/dy| = exp(y)
        // log|det| = log(exp(y)) = y
        unconstrained.clone()
    }

    fn is_valid_constrained(&self, constrained: &B::Tensor) -> bool {
        constrained.as_scalar() > B::Scalar::zero()
    }
}
