//! Identity transformation for unconstrained parameters.

use super::ParameterTransform;
use aleator_core::backend::ComputeBackend;
use aleator_core::backend::float_type::AleatorFloat;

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

#[cfg(test)]
mod tests {
    use super::*;
    use aleator_core::backend::{NativeBackend, TensorOps};

    // Minimal unit test for internal implementation details
    #[test]
    fn identity_transform_preserves_zero() {
        let backend = NativeBackend::<f64>::new();
        let transform = IdentityTransform;
        let zero = backend.scalar(<f64 as AleatorFloat>::zero());

        // Internal detail: identity transform should preserve exact zero
        let result =
            <IdentityTransform as ParameterTransform<NativeBackend<f64>>>::transform(&transform, &backend, &zero);
        assert!(result.as_scalar().abs() < f64::EPSILON);
    }

    #[test]
    fn identity_transform_has_zero_jacobian() {
        let backend = NativeBackend::<f64>::new();
        let transform = IdentityTransform;
        let value = backend.scalar(<f64 as AleatorFloat>::from_f64(42.0));

        // Internal detail: log jacobian is always exactly zero
        let log_jac = <IdentityTransform as ParameterTransform<NativeBackend<f64>>>::log_abs_det_jacobian(
            &transform, &backend, &value,
        );
        assert!(log_jac.as_scalar().abs() < f64::EPSILON);
    }
}
