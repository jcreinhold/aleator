//! Gradient validation tests for probability distributions.
//!
//! This module tests that autodiff correctly computes gradients
//! of log probabilities for core distributions used in HMC.

#[cfg(feature = "burn-backend")]
#[allow(clippy::uninlined_format_args)]
mod distribution_gradient_tests {
    use aleator_core::backend::burn::{BurnBackend, GradientBackend};
    use aleator_core::backend::{ComputeBackend, TensorOps};
    use aleator_core::distributions::{Distribution, beta, gamma, normal};
    use burn::backend::{Autodiff, NdArray};

    type TestBackend = BurnBackend<Autodiff<NdArray<f64>>>;

    /// Helper to compute gradient of `log_prob` w.r.t. the value.
    fn compute_log_prob_gradient<D>(backend: &TestBackend, dist: &D, x_val: f64) -> f64
    where
        D: Distribution<TestBackend>,
    {
        let x = backend.requires_grad(backend.scalar(x_val));
        let log_prob = dist.log_prob(&x);
        let gradients = backend.backward(log_prob);

        backend.grad(&gradients, &x).map_or(0.0, |g| g.as_scalar())
    }

    /// Verify gradient using finite differences.
    fn verify_gradient_finite_diff<D>(backend: &TestBackend, dist: &D, x_val: f64, expected_grad: f64, tolerance: f64)
    where
        D: Distribution<TestBackend>,
    {
        let eps = 1e-7;

        // Compute numerical gradient
        let x_plus = backend.scalar(x_val + eps);
        let x_minus = backend.scalar(x_val - eps);
        let log_prob_plus = dist.log_prob(&x_plus).as_scalar();
        let log_prob_minus = dist.log_prob(&x_minus).as_scalar();
        let numerical_grad = (log_prob_plus - log_prob_minus) / (2.0 * eps);

        // Compute autodiff gradient
        let autodiff_grad = compute_log_prob_gradient(backend, dist, x_val);

        // Compare
        let abs_error = (autodiff_grad - expected_grad).abs();
        let rel_error = abs_error / (expected_grad.abs().max(1.0));

        assert!(
            rel_error < tolerance,
            "Gradient mismatch at x={x_val}: expected {expected_grad}, autodiff {autodiff_grad}, numerical {numerical_grad}, rel_error {rel_error}"
        );

        // Also check autodiff vs numerical
        let numerical_error = (autodiff_grad - numerical_grad).abs() / (numerical_grad.abs().max(1.0));
        assert!(
            numerical_error < tolerance,
            "Autodiff vs numerical mismatch at x={x_val}: autodiff {autodiff_grad}, numerical {numerical_grad}, rel_error {numerical_error}"
        );
    }

    #[test]
    fn test_normal_distribution_gradient() {
        let backend = TestBackend::new();

        // Test cases: (mean, std, x, expected_gradient)
        // For Normal: d/dx log N(x|μ,σ) = -(x-μ)/σ²
        let test_cases = [
            (0.0, 1.0, 0.0, 0.0),  // At mean, gradient = 0
            (0.0, 1.0, 1.0, -1.0), // d/dx log N(x|0,1) = -x
            (0.0, 1.0, -2.0, 2.0), // d/dx log N(x|0,1) = -x
            (5.0, 2.0, 7.0, -0.5), // d/dx log N(x|5,2) = -(x-5)/4 = -0.5
            (3.0, 0.5, 2.5, 2.0),  // d/dx log N(x|3,0.5) = -(x-3)/0.25 = -(-0.5)/0.25 = 2.0
        ];

        for (mean, std, x, expected_grad) in test_cases {
            let dist = normal(&backend, mean, std);
            verify_gradient_finite_diff(&backend, &dist, x, expected_grad, 1e-5);
        }
    }

    #[test]
    fn test_gamma_distribution_gradient() {
        let backend = TestBackend::new();

        // Gamma gradient: d/dx log Gamma(x|α,β) = (α-1)/x - β
        let test_cases = [
            (2.0, 1.0, 1.0, 0.0), // (2-1)/1 - 1 = 0
            (3.0, 2.0, 1.0, 0.0), // (3-1)/1 - 2 = 0
            (2.0, 0.5, 2.0, 0.0), // (2-1)/2 - 0.5 = 0
            (4.0, 1.0, 2.0, 0.5), // (4-1)/2 - 1 = 0.5
            (3.0, 0.5, 4.0, 0.0), // (3-1)/4 - 0.5 = 0
        ];

        for (shape, rate, x, expected_grad) in test_cases {
            let dist = gamma(&backend, shape, rate);
            verify_gradient_finite_diff(&backend, &dist, x, expected_grad, 1e-5);
        }
    }

    #[test]
    fn test_beta_distribution_gradient() {
        let backend = TestBackend::new();

        // Beta gradient: d/dx log Beta(x|α,β) = (α-1)/x - (β-1)/(1-x)
        let test_cases = [
            (2.0, 2.0, 0.5, 0.0),              // (2-1)/0.5 - (2-1)/0.5 = 2 - 2 = 0
            (3.0, 2.0, 0.6, 0.833_333_333_4),  // (3-1)/0.6 - (2-1)/0.4 = 3.333 - 2.5 ≈ 0.833
            (2.0, 3.0, 0.4, -0.833_333_333_3), // (2-1)/0.4 - (3-1)/0.6 = 2.5 - 3.333 ≈ -0.833
            (4.0, 3.0, 0.7, -2.380_952_381),   // (4-1)/0.7 - (3-1)/0.3 = 4.286 - 6.667 ≈ -2.381
            (2.0, 5.0, 0.2, 0.0),              // (2-1)/0.2 - (5-1)/0.8 = 5 - 5 = 0
        ];

        for (alpha, beta_param, x, expected_grad) in test_cases {
            let dist = beta(&backend, alpha, beta_param);
            verify_gradient_finite_diff(
                &backend,
                &dist,
                x,
                expected_grad,
                1e-4, // Slightly looser tolerance for Beta due to division
            );
        }
    }

    #[test]
    fn test_distribution_gradient_edge_cases() {
        let backend = TestBackend::new();

        // Test near boundaries for numerical stability

        // Gamma near zero
        let gamma_dist = gamma(&backend, 2.0, 1.0);
        let grad = compute_log_prob_gradient(&backend, &gamma_dist, 0.01);
        assert!(grad.is_finite(), "Gamma gradient should be finite near 0");

        // Beta near 0 and 1
        let beta_dist = beta(&backend, 2.0, 2.0);
        let grad_0 = compute_log_prob_gradient(&backend, &beta_dist, 0.01);
        let grad_1 = compute_log_prob_gradient(&backend, &beta_dist, 0.99);
        assert!(grad_0.is_finite(), "Beta gradient should be finite near 0");
        assert!(grad_1.is_finite(), "Beta gradient should be finite near 1");

        // Normal with small std
        let normal_dist = normal(&backend, 0.0, 0.01);
        let grad = compute_log_prob_gradient(&backend, &normal_dist, 0.1);
        assert!(grad.is_finite(), "Normal gradient should be finite with small std");
        #[allow(clippy::float_cmp)]
        {
            assert_eq!(grad, -1000.0, "Normal gradient = -(x-μ)/σ² = -0.1/0.0001 = -1000");
        }
    }

    #[test]
    fn test_gradient_symmetry() {
        let backend = TestBackend::new();

        // Test that symmetric distributions have symmetric gradients

        // Normal centered at 0
        let dist = normal(&backend, 0.0, 1.0);
        let grad_pos = compute_log_prob_gradient(&backend, &dist, 2.0);
        let grad_neg = compute_log_prob_gradient(&backend, &dist, -2.0);
        assert!(
            (grad_pos + grad_neg).abs() < 1e-10,
            "Normal gradient should be antisymmetric: {grad_pos} vs {grad_neg}"
        );

        // Beta(α,α) at x and 1-x
        let dist = beta(&backend, 3.0, 3.0);
        let grad_low = compute_log_prob_gradient(&backend, &dist, 0.3);
        let grad_high = compute_log_prob_gradient(&backend, &dist, 0.7);
        assert!(
            (grad_low + grad_high).abs() < 1e-10,
            "Symmetric Beta gradient should sum to 0: {} + {} = {}",
            grad_low,
            grad_high,
            grad_low + grad_high
        );
    }
}
