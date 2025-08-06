//! Tests for transform gradient correctness.

#![allow(clippy::unwrap_used)]

use aleator::autodiff::transforms::implementations::{TransformType, log_jacobian_gradient, transform_gradient};
use approx::assert_abs_diff_eq;

/// Test gradient computation using finite differences.
fn finite_difference_gradient<F>(f: F, x: f64, h: f64) -> f64
where
    F: Fn(f64) -> f64,
{
    (f(x + h) - f(x - h)) / (2.0 * h)
}

#[test]
fn test_logit_transform_gradient() {
    let transform = TransformType::Logit;
    let x = 0.3;
    let grad_output = 1.0;

    // Analytical gradient
    let analytical = transform_gradient(transform, x, grad_output);

    // Finite difference gradient
    let h = 1e-8;
    let fd_gradient = finite_difference_gradient(|y| transform.forward(y), x, h);

    assert_abs_diff_eq!(analytical, fd_gradient, epsilon = 1e-6);
}

#[test]
fn test_sigmoid_transform_gradient() {
    let transform = TransformType::Sigmoid;
    let x = 0.5;
    let grad_output = 1.0;

    // Analytical gradient
    let analytical = transform_gradient(transform, x, grad_output);

    // Finite difference gradient
    let h = 1e-8;
    let fd_gradient = finite_difference_gradient(|y| transform.forward(y), x, h);

    assert_abs_diff_eq!(analytical, fd_gradient, epsilon = 1e-6);
}

#[test]
fn test_log_transform_gradient() {
    let transform = TransformType::Log;
    let x = 2.0;
    let grad_output = 1.0;

    // Analytical gradient
    let analytical = transform_gradient(transform, x, grad_output);

    // Finite difference gradient
    let h = 1e-8;
    let fd_gradient = finite_difference_gradient(|y| transform.forward(y), x, h);

    assert_abs_diff_eq!(analytical, fd_gradient, epsilon = 1e-6);
}

#[test]
fn test_exp_transform_gradient() {
    let transform = TransformType::Exp;
    let x = 1.0;
    let grad_output = 1.0;

    // Analytical gradient
    let analytical = transform_gradient(transform, x, grad_output);

    // Finite difference gradient
    let h = 1e-8;
    let fd_gradient = finite_difference_gradient(|y| transform.forward(y), x, h);

    assert_abs_diff_eq!(analytical, fd_gradient, epsilon = 1e-6);
}

#[test]
fn test_softplus_transform_gradient() {
    let transform = TransformType::Softplus;
    let x = 0.0;
    let grad_output = 1.0;

    // Analytical gradient
    let analytical = transform_gradient(transform, x, grad_output);

    // Finite difference gradient
    let h = 1e-8;
    let fd_gradient = finite_difference_gradient(|y| transform.forward(y), x, h);

    assert_abs_diff_eq!(analytical, fd_gradient, epsilon = 1e-6);
}

#[test]
fn test_log_jacobian_gradient_logit() {
    let transform = TransformType::Logit;
    let x = 0.7;
    let grad_output = 1.0;

    // Analytical gradient of log Jacobian
    let analytical = log_jacobian_gradient(transform, x, grad_output);

    // Finite difference gradient
    let h = 1e-8;
    let fd_gradient = finite_difference_gradient(|y| transform.log_abs_jacobian(y), x, h);

    assert_abs_diff_eq!(analytical, fd_gradient, epsilon = 1e-6);
}

#[test]
fn test_log_jacobian_gradient_log() {
    let transform = TransformType::Log;
    let x = 3.0;
    let grad_output = 1.0;

    // Analytical gradient of log Jacobian
    let analytical = log_jacobian_gradient(transform, x, grad_output);

    // Finite difference gradient
    let h = 1e-8;
    let fd_gradient = finite_difference_gradient(|y| transform.log_abs_jacobian(y), x, h);

    assert_abs_diff_eq!(analytical, fd_gradient, epsilon = 1e-6);
}

#[test]
fn test_chain_rule_composition() {
    // Test gradient of composite function: sigmoid(log(x))
    let x = 2.0_f64;
    let grad_output = 1.0;

    // Forward pass
    let log_x = x.ln();
    let _sigmoid_log_x = TransformType::Sigmoid.forward(log_x);

    // Backward pass using chain rule
    let grad_sigmoid = transform_gradient(TransformType::Sigmoid, log_x, grad_output);
    let grad_log = transform_gradient(TransformType::Log, x, grad_sigmoid);

    // Finite difference for composite function
    let h = 1e-8;
    let fd_gradient = finite_difference_gradient(|y| TransformType::Sigmoid.forward(y.ln()), x, h);

    assert_abs_diff_eq!(grad_log, fd_gradient, epsilon = 1e-6);
}

#[test]
fn test_affine_transform_gradient() {
    let transform = TransformType::Affine { scale: 2.0, shift: 3.0 };
    let x = 1.5;
    let grad_output = 1.0;

    // Analytical gradient (should be scale)
    let analytical = transform_gradient(transform, x, grad_output);
    assert_abs_diff_eq!(analytical, 2.0, epsilon = 1e-10);

    // Log Jacobian gradient (should be 0 for affine)
    let log_j_grad = log_jacobian_gradient(transform, x, grad_output);
    assert_abs_diff_eq!(log_j_grad, 0.0, epsilon = 1e-10);
}

#[test]
fn test_extreme_values() {
    // Test transforms at extreme values

    // Logit near boundaries
    let transform = TransformType::Logit;
    let x_low = 0.001;
    let x_high = 0.999;

    // Should still compute valid gradients
    let grad_low = transform_gradient(transform, x_low, 1.0);
    let grad_high = transform_gradient(transform, x_high, 1.0);

    assert!(grad_low.is_finite());
    assert!(grad_high.is_finite());
    assert!(grad_low > 0.0);
    assert!(grad_high > 0.0);

    // Log transform near zero
    let transform = TransformType::Log;
    let x_small = 1e-10;
    let grad = transform_gradient(transform, x_small, 1.0);
    assert!(grad.is_finite());
    assert!(grad > 0.0);
}
