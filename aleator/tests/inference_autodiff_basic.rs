//! Basic integration tests for Burn autodiff functionality
//!
//! This module tests the fundamental autodiff operations that underpin
//! gradient-based inference algorithms like HMC.

#![cfg(feature = "burn-backend")]

use approx::assert_relative_eq;
use burn::backend::{Autodiff, NdArray};
use burn::prelude::*;

type TestBackend = Autodiff<NdArray>;

#[test]
fn test_quadratic_gradient() {
    // Test f(x) = x^2, f'(x) = 2x

    let x = Tensor::<TestBackend, 1>::from_floats([3.0], &<NdArray as Backend>::Device::default()).require_grad();
    let y = x.clone() * x.clone();

    let f_val = y.clone().into_scalar().elem::<f64>();
    assert_relative_eq!(f_val, 9.0, epsilon = 1e-10); // f(3) = 9

    let grads = y.backward();
    let grad_x = x.grad(&grads).unwrap();
    let grad_val = grad_x.into_scalar().elem::<f64>();
    assert_relative_eq!(grad_val, 6.0, epsilon = 1e-10); // f'(3) = 6
}

#[test]
fn test_normal_log_prob_gradient() {
    // Test log N(x; 0, 1) = -0.5 * x^2 - 0.5 * log(2π)

    let x = Tensor::<TestBackend, 1>::from_floats([2.0], &<NdArray as Backend>::Device::default()).require_grad();
    let log_2pi = (2.0 * std::f64::consts::PI).ln();
    let log_prob = x.clone() * x.clone() * (-0.5) - 0.5 * log_2pi;

    let log_prob_val = log_prob.clone().into_scalar().elem::<f64>();
    let expected_log_prob = (-0.5f64).mul_add(4.0, -(0.5 * log_2pi));
    assert!(
        (log_prob_val - expected_log_prob).abs() < 1e-6,
        "Expected {expected_log_prob}, got {log_prob_val}"
    );

    let grads = log_prob.backward();
    let grad_x = x.grad(&grads).unwrap();
    let grad_val = grad_x.into_scalar().elem::<f64>();
    assert_relative_eq!(grad_val, -2.0, epsilon = 1e-10); // d/dx log p(x) = -x for standard normal
}

#[test]
fn test_multivariate_gradient() {
    // Test f(x,y) = x^2 + y^2 with partial derivatives

    let x = Tensor::<TestBackend, 1>::from_floats([1.0], &<NdArray as Backend>::Device::default()).require_grad();
    let y = Tensor::<TestBackend, 1>::from_floats([2.0], &<NdArray as Backend>::Device::default()).require_grad();
    let f = x.clone() * x.clone() + y.clone() * y.clone();

    let f_val = f.clone().into_scalar().elem::<f64>();
    assert_relative_eq!(f_val, 5.0, epsilon = 1e-10); // f(1,2) = 1 + 4 = 5

    let grads = f.backward();
    let grad_x = x.grad(&grads).unwrap();
    let grad_y = y.grad(&grads).unwrap();

    let grad_x_val = grad_x.into_scalar().elem::<f64>();
    let grad_y_val = grad_y.into_scalar().elem::<f64>();

    assert_relative_eq!(grad_x_val, 2.0, epsilon = 1e-10); // ∂f/∂x = 2x = 2
    assert_relative_eq!(grad_y_val, 4.0, epsilon = 1e-10); // ∂f/∂y = 2y = 4
}
