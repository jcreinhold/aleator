//! Identity transformation for unconstrained parameters.

use super::ParameterTransform;
use crate::backend::ComputeBackend;
use crate::backend::float_type::AleatorFloat;

/// Identity transform for unconstrained parameters.
///
/// This transform does nothing - it passes values through unchanged.
/// It's used for parameters that don't have any constraints.
#[derive(Debug, Clone, Copy)]
pub struct IdentityTransform;

impl<B: ComputeBackend> ParameterTransform<B> for IdentityTransform {
    fn transform(&self, _backend: &B, constrained: &B::Tensor) -> B::Tensor {
        constrained.clone()
    }

    fn inverse_transform(&self, _backend: &B, unconstrained: &B::Tensor) -> B::Tensor {
        unconstrained.clone()
    }

    fn log_abs_det_jacobian(&self, backend: &B, _unconstrained: &B::Tensor) -> B::Tensor {
        // For identity transform, jacobian is 1, log(1) = 0
        backend.scalar(B::Scalar::zero())
    }

    fn is_valid_constrained(&self, _constrained: &B::Tensor) -> bool {
        true // All values are valid
    }
}
