//! Tests for transform gradient correctness.

#![allow(clippy::unwrap_used)]

use aleator_nuts::transforms::{ExpTransform, SigmoidTransform, Transform, Unconstrained};
use approx::assert_abs_diff_eq;

/// Test gradient computation using finite differences.
fn finite_difference_gradient<F>(f: F, x: f64, h: f64) -> f64
where
    F: Fn(f64) -> f64,
{
    (f(x + h) - f(x - h)) / (2.0 * h)
}

#[test]
fn test_sigmoid_transform_gradient() {
    let transform = SigmoidTransform;
    let x = 0.3;

    // Analytical gradient via chain rule
    // For sigmoid: dy/dx = y * (1 - y)
    let y = transform.forward(Unconstrained(x)).value();
    let analytical = y * (1.0 - y);

    // Finite difference gradient
    let h = 1e-8;
    let fd_gradient = finite_difference_gradient(|u| transform.forward(Unconstrained(u)).value(), x, h);

    assert_abs_diff_eq!(analytical, fd_gradient, epsilon = 1e-6);
}

#[test]
fn test_exp_transform_gradient() {
    let transform = ExpTransform;
    let x: f64 = 2.0;

    // Analytical gradient: d(exp(x))/dx = exp(x)
    let analytical = x.exp();

    // Finite difference gradient
    let h = 1e-8;
    let fd_gradient = finite_difference_gradient(|u| transform.forward(Unconstrained(u)).value(), x, h);

    assert_abs_diff_eq!(analytical, fd_gradient, epsilon = 1e-6);
}

#[test]
fn test_log_jacobian_gradient() {
    let transform = SigmoidTransform;
    let x = 0.5;

    // Analytical gradient of log|J| for sigmoid
    // log|J| = log(y) + log(1-y) where y = sigmoid(x)
    // d/dx[log|J|] = d/dx[log(y)] + d/dx[log(1-y)]
    //              = (1/y)(dy/dx) + (1/(1-y))(-dy/dx)
    //              = dy/dx * (1/y - 1/(1-y))
    //              = y(1-y) * (1/y - 1/(1-y))
    //              = (1-y) - y = 1 - 2y
    let y = transform.forward(Unconstrained(x)).value();
    let analytical = 2.0f64.mul_add(-y, 1.0);

    // Finite difference gradient of log jacobian
    let h = 1e-8;
    let fd_gradient = finite_difference_gradient(|u| transform.log_abs_det_jacobian(Unconstrained(u)), x, h);

    assert_abs_diff_eq!(analytical, fd_gradient, epsilon = 1e-6);
}

#[test]
fn test_transform_roundtrip() {
    let sigmoid = SigmoidTransform;
    let exp_transform = ExpTransform;

    // Test sigmoid roundtrip
    for x in [-2.0, -0.5, 0.0, 0.5, 2.0] {
        let u = Unconstrained(x);
        let c = sigmoid.forward(u);
        let u_recovered = sigmoid.inverse(c);
        assert_abs_diff_eq!(u.value(), u_recovered.value(), epsilon = 1e-10);
    }

    // Test exp roundtrip
    for x in [-2.0, -0.5, 0.0, 0.5, 2.0] {
        let u = Unconstrained(x);
        let c = exp_transform.forward(u);
        let u_recovered = exp_transform.inverse(c);
        assert_abs_diff_eq!(u.value(), u_recovered.value(), epsilon = 1e-10);
    }
}

#[test]
fn test_jacobian_consistency() {
    // Test that log|J| is consistent with actual transform derivative
    let transform = SigmoidTransform;

    for x in [-2.0, -0.5, 0.0, 0.5, 2.0] {
        let u = Unconstrained(x);

        // Get log jacobian
        let log_j = transform.log_abs_det_jacobian(u);

        // Compute numerical derivative
        let h = 1e-8;
        let derivative = finite_difference_gradient(|v| transform.forward(Unconstrained(v)).value(), x, h);

        // log|J| should equal log(|derivative|)
        let expected_log_j = derivative.abs().ln();

        assert_abs_diff_eq!(log_j, expected_log_j, epsilon = 1e-6);
    }
}
