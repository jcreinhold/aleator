//! Finite difference gradient checking for autodiff validation.
//!
//! This module provides a generic finite difference gradient checker
//! to validate that our autodiff implementation computes correct gradients.

#[cfg(feature = "burn-backend")]
#[allow(clippy::uninlined_format_args)]
mod finite_difference_tests {
    use aleator_core::backend::burn::{BurnBackend, GradientBackend};
    use aleator_core::backend::{ComputeBackend, TensorOps};
    use burn::backend::{Autodiff, NdArray};

    type TestBackend = BurnBackend<Autodiff<NdArray<f64>>>;

    /// Result of gradient comparison.
    #[derive(Debug)]
    struct GradientCheckResult {
        autodiff_grad: Vec<f64>,
        numerical_grad: Vec<f64>,
        #[allow(dead_code)]
        max_abs_error: f64,
        max_rel_error: f64,
        passed: bool,
    }

    /// Generic finite difference gradient checker.
    ///
    /// Compares autodiff gradients against numerical gradients computed via central differences.
    fn check_gradient<F>(backend: &TestBackend, f: F, x: &[f64], eps: f64, tolerance: f64) -> GradientCheckResult
    where
        F: Fn(&TestBackend, &[<TestBackend as ComputeBackend>::Tensor]) -> <TestBackend as ComputeBackend>::Tensor,
    {
        let n = x.len();
        let mut numerical_grad = vec![0.0; n];

        // Compute numerical gradients via central differences
        for i in 0..n {
            let mut x_plus = x.to_vec();
            let mut x_minus = x.to_vec();
            x_plus[i] += eps;
            x_minus[i] -= eps;

            // Convert to tensors
            let x_plus_tensors: Vec<_> = x_plus.iter().map(|&val| backend.scalar(val)).collect();
            let x_minus_tensors: Vec<_> = x_minus.iter().map(|&val| backend.scalar(val)).collect();

            // Evaluate function
            let f_plus = f(backend, &x_plus_tensors).as_scalar();
            let f_minus = f(backend, &x_minus_tensors).as_scalar();

            // Central difference
            numerical_grad[i] = (f_plus - f_minus) / (2.0 * eps);
        }

        // Compute autodiff gradients
        let x_tensors: Vec<_> = x
            .iter()
            .map(|&val| backend.requires_grad(backend.scalar(val)))
            .collect();

        let output = f(backend, &x_tensors);
        let gradients = backend.backward(output);

        let autodiff_grad: Vec<f64> = x_tensors
            .iter()
            .map(|x_tensor| backend.grad(&gradients, x_tensor).map_or(0.0, |g| g.as_scalar()))
            .collect();

        // Compare gradients
        let mut max_abs_error: f64 = 0.0;
        let mut max_rel_error: f64 = 0.0;

        for i in 0..n {
            let abs_error = (autodiff_grad[i] - numerical_grad[i]).abs();
            max_abs_error = max_abs_error.max(abs_error);

            let scale = autodiff_grad[i].abs().max(numerical_grad[i].abs()).max(1.0);
            let rel_error = abs_error / scale;
            max_rel_error = max_rel_error.max(rel_error);
        }

        GradientCheckResult {
            autodiff_grad,
            numerical_grad,
            max_abs_error,
            max_rel_error,
            passed: max_rel_error < tolerance,
        }
    }

    #[test]
    fn test_gradient_checker_quadratic() {
        let backend = TestBackend::new();

        // f(x) = x^2, gradient = 2x
        let f = |backend: &TestBackend, x: &[<TestBackend as ComputeBackend>::Tensor]| backend.mul(&x[0], &x[0]);

        let result = check_gradient(&backend, f, &[3.0], 1e-7, 1e-5);

        assert!(
            result.passed,
            "Gradient check failed: autodiff = {:?}, numerical = {:?}, rel_error = {}",
            result.autodiff_grad, result.numerical_grad, result.max_rel_error
        );

        // Verify the actual gradient value
        assert!(
            (result.autodiff_grad[0] - 6.0).abs() < 1e-10,
            "Expected gradient 6.0, got {}",
            result.autodiff_grad[0]
        );
    }

    #[test]
    fn test_gradient_checker_exponential() {
        let backend = TestBackend::new();

        // f(x) = exp(x), gradient = exp(x)
        let f = |backend: &TestBackend, x: &[<TestBackend as ComputeBackend>::Tensor]| backend.exp(&x[0]);

        for &x_val in &[0.0, 1.0, -1.0, 2.0] {
            let result = check_gradient(&backend, f, &[x_val], 1e-7, 1e-5);

            assert!(
                result.passed,
                "Gradient check failed at x={}: autodiff = {:?}, numerical = {:?}, rel_error = {}",
                x_val, result.autodiff_grad, result.numerical_grad, result.max_rel_error
            );

            let expected = x_val.exp();
            assert!(
                (result.autodiff_grad[0] - expected).abs() < 1e-10,
                "Expected gradient {}, got {}",
                expected,
                result.autodiff_grad[0]
            );
        }
    }

    #[test]
    fn test_gradient_checker_multivariate() {
        let backend = TestBackend::new();

        // f(x,y) = x^2 * y, gradients = (2xy, x^2)
        let f = |backend: &TestBackend, vars: &[<TestBackend as ComputeBackend>::Tensor]| {
            let x_squared = backend.mul(&vars[0], &vars[0]);
            backend.mul(&x_squared, &vars[1])
        };

        let x = 2.0;
        let y = 3.0;
        let result = check_gradient(&backend, f, &[x, y], 1e-7, 1e-5);

        assert!(
            result.passed,
            "Gradient check failed: autodiff = {:?}, numerical = {:?}, rel_error = {}",
            result.autodiff_grad, result.numerical_grad, result.max_rel_error
        );

        // Verify gradients: df/dx = 2xy = 12, df/dy = x^2 = 4
        assert!(
            (result.autodiff_grad[0] - 12.0).abs() < 1e-10,
            "Expected df/dx = 12, got {}",
            result.autodiff_grad[0]
        );
        assert!(
            (result.autodiff_grad[1] - 4.0).abs() < 1e-10,
            "Expected df/dy = 4, got {}",
            result.autodiff_grad[1]
        );
    }

    #[test]
    fn test_gradient_checker_composition() {
        let backend = TestBackend::new();

        // f(x) = sin(x^2), gradient = 2x * cos(x^2)
        let f = |backend: &TestBackend, x: &[<TestBackend as ComputeBackend>::Tensor]| {
            let x_squared = backend.mul(&x[0], &x[0]);
            backend.sin(&x_squared)
        };

        let x_val = 1.5;
        let result = check_gradient(&backend, f, &[x_val], 1e-7, 1e-5);

        assert!(
            result.passed,
            "Gradient check failed: autodiff = {:?}, numerical = {:?}, rel_error = {}",
            result.autodiff_grad, result.numerical_grad, result.max_rel_error
        );

        let expected = 2.0 * x_val * (x_val * x_val).cos();
        assert!(
            (result.autodiff_grad[0] - expected).abs() < 1e-5,
            "Expected gradient {}, got {}",
            expected,
            result.autodiff_grad[0]
        );
    }

    #[test]
    fn test_adaptive_epsilon() {
        let backend = TestBackend::new();

        // Test with different scales to ensure epsilon adaptation
        let f = |backend: &TestBackend, x: &[<TestBackend as ComputeBackend>::Tensor]| backend.mul(&x[0], &x[0]);

        // Small scale
        let result_small = check_gradient(&backend, f, &[0.001], 1e-9, 1e-5);
        assert!(result_small.passed, "Failed for small x");

        // Large scale
        let result_large = check_gradient(&backend, f, &[1000.0], 1e-4, 1e-5);
        assert!(result_large.passed, "Failed for large x");
    }
}
