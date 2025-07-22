use super::ParameterTransform;
use aleator_core::backend::float_type::AleatorFloat;
use aleator_core::backend::{ComputeBackend, TensorOps};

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

#[cfg(test)]
mod log_tests {
    use super::*;
    use aleator_core::backend::{NativeBackend, TensorOps};
    use approx::assert_relative_eq;

    #[test]
    fn test_log_transform_roundtrip() {
        let backend = NativeBackend::<f64>::new();
        let transform = LogTransform;

        // Test various positive values
        let test_values = vec![0.001, 0.1, 1.0, std::f64::consts::E, 10.0, 100.0, 1e6];

        for &x in &test_values {
            let constrained = backend.scalar(<f64 as AleatorFloat>::from_f64(x));
            let unconstrained =
                <LogTransform as ParameterTransform<NativeBackend<f64>>>::transform(&transform, &backend, &constrained);
            let back = <LogTransform as ParameterTransform<NativeBackend<f64>>>::inverse_transform(
                &transform,
                &backend,
                &unconstrained,
            );

            assert_relative_eq!(back.as_scalar(), x, epsilon = 1e-10, max_relative = 1e-10);
        }
    }

    #[test]
    fn test_log_transform_values() {
        let backend = NativeBackend::<f64>::new();
        let transform = LogTransform;

        // log(1) = 0
        let one = backend.scalar(<f64 as AleatorFloat>::one());
        let log_one = <LogTransform as ParameterTransform<NativeBackend<f64>>>::transform(&transform, &backend, &one);
        assert_relative_eq!(log_one.as_scalar(), <f64 as AleatorFloat>::zero(), epsilon = 1e-10);

        // log(e) = 1
        let e = backend.scalar(<f64 as AleatorFloat>::from_f64(std::f64::consts::E));
        let log_e = <LogTransform as ParameterTransform<NativeBackend<f64>>>::transform(&transform, &backend, &e);
        assert_relative_eq!(log_e.as_scalar(), <f64 as AleatorFloat>::one(), epsilon = 1e-10);

        // exp(0) = 1
        let zero = backend.scalar(<f64 as AleatorFloat>::zero());
        let exp_zero =
            <LogTransform as ParameterTransform<NativeBackend<f64>>>::inverse_transform(&transform, &backend, &zero);
        assert_relative_eq!(exp_zero.as_scalar(), <f64 as AleatorFloat>::one(), epsilon = 1e-10);
    }

    #[test]
    fn test_log_jacobian() {
        let backend = NativeBackend::<f64>::new();
        let transform = LogTransform;

        // Jacobian determinant is just the unconstrained value
        let test_values = vec![-2.0, -1.0, 0.0, 1.0, 2.0, 5.0];

        for &y in &test_values {
            let unconstrained = backend.scalar(<f64 as AleatorFloat>::from_f64(y));
            let log_jac = <LogTransform as ParameterTransform<NativeBackend<f64>>>::log_abs_det_jacobian(
                &transform,
                &backend,
                &unconstrained,
            );
            assert_relative_eq!(log_jac.as_scalar(), y, epsilon = 1e-10);
        }
    }

    #[test]
    fn test_log_validity() {
        let backend = NativeBackend::<f64>::new();
        let transform = LogTransform;

        assert!(
            <LogTransform as ParameterTransform<NativeBackend<f64>>>::is_valid_constrained(
                &transform,
                &backend.scalar(<f64 as AleatorFloat>::from_f64(0.001))
            )
        );
        assert!(
            <LogTransform as ParameterTransform<NativeBackend<f64>>>::is_valid_constrained(
                &transform,
                &backend.scalar(<f64 as AleatorFloat>::one())
            )
        );
        assert!(
            <LogTransform as ParameterTransform<NativeBackend<f64>>>::is_valid_constrained(
                &transform,
                &backend.scalar(<f64 as AleatorFloat>::from_f64(1000.0))
            )
        );

        assert!(
            !<LogTransform as ParameterTransform<NativeBackend<f64>>>::is_valid_constrained(
                &transform,
                &backend.scalar(<f64 as AleatorFloat>::zero())
            )
        );
        assert!(
            !<LogTransform as ParameterTransform<NativeBackend<f64>>>::is_valid_constrained(
                &transform,
                &backend.scalar(<f64 as AleatorFloat>::from_f64(-1.0))
            )
        );
        assert!(
            !<LogTransform as ParameterTransform<NativeBackend<f64>>>::is_valid_constrained(
                &transform,
                &backend.scalar(<f64 as AleatorFloat>::from_f64(-0.001))
            )
        );
    }

    #[test]
    fn test_log_extreme_values() {
        let backend = NativeBackend::<f64>::new();
        let transform = LogTransform;

        // Test very small positive values
        let tiny = backend.scalar(<f64 as AleatorFloat>::from_f64(1e-300));
        let log_tiny = <LogTransform as ParameterTransform<NativeBackend<f64>>>::transform(&transform, &backend, &tiny);
        let back_tiny = <LogTransform as ParameterTransform<NativeBackend<f64>>>::inverse_transform(
            &transform, &backend, &log_tiny,
        );
        assert!(back_tiny.as_scalar() > <f64 as AleatorFloat>::zero());
        assert!(back_tiny.as_scalar().is_finite());

        // Test very large values
        let huge = backend.scalar(<f64 as AleatorFloat>::from_f64(1e300));
        let log_huge = <LogTransform as ParameterTransform<NativeBackend<f64>>>::transform(&transform, &backend, &huge);
        let back_huge = <LogTransform as ParameterTransform<NativeBackend<f64>>>::inverse_transform(
            &transform, &backend, &log_huge,
        );
        assert!(back_huge.as_scalar() > <f64 as AleatorFloat>::zero());
        assert!(back_huge.as_scalar().is_finite());
    }
}
