//! Gradient computation tests for the Burn backend
//!
//! These tests validate automatic differentiation functionality
//! using backends that support gradient computation.

use aleator_tensor::backend::{BurnBackend, ComputeBackend, GradientBackend, TensorOps};
use approx::assert_relative_eq;
use burn::backend::{Autodiff, NdArray};

type GradientTestBackend = BurnBackend<Autodiff<NdArray<f64>>>;

#[test]
fn test_gradient_computation() {
    let backend = GradientTestBackend::new();

    // Test f(x) = x^2, f'(x) = 2x
    let x = backend.scalar(3.0);
    let x = backend.requires_grad(x);
    let y = backend.mul(&x, &x);

    let gradients = backend.backward(y);
    let grad_x = backend.grad(&gradients, &x).expect("Gradient should exist");

    // dy/dx = 2x = 2*3 = 6
    assert_relative_eq!(grad_x.as_scalar(), 6.0, epsilon = 1e-6);
}

#[test]
fn test_chain_rule() {
    let backend = GradientTestBackend::new();

    // Test f(x) = exp(x^2), f'(x) = 2x * exp(x^2)
    let x = backend.scalar(1.0);
    let x = backend.requires_grad(x);
    let x_squared = backend.mul(&x, &x);
    let y = backend.exp(&x_squared);

    let gradients = backend.backward(y);
    let grad_x = backend.grad(&gradients, &x).expect("Gradient should exist");

    let expected = 2.0 * 1.0 * (1.0_f64).exp(); // 2x * exp(x^2) at x=1
    assert_relative_eq!(grad_x.as_scalar(), expected, epsilon = 1e-6);
}

#[test]
fn test_multi_variable_gradient() {
    let backend = GradientTestBackend::new();

    // Test f(x,y) = x*y + x^2, df/dx = y + 2x, df/dy = x
    let x = backend.scalar(3.0);
    let y = backend.scalar(4.0);
    let x = backend.requires_grad(x);
    let y = backend.requires_grad(y);

    let xy = backend.mul(&x, &y);
    let x_squared = backend.mul(&x, &x);
    let f = backend.add(&xy, &x_squared);

    let gradients = backend.backward(f);
    let grad_x = backend.grad(&gradients, &x).expect("Gradient for x should exist");
    let grad_y = backend.grad(&gradients, &y).expect("Gradient for y should exist");

    // df/dx = y + 2x = 4 + 2*3 = 10
    assert_relative_eq!(grad_x.as_scalar(), 10.0, epsilon = 1e-6);
    // df/dy = x = 3
    assert_relative_eq!(grad_y.as_scalar(), 3.0, epsilon = 1e-6);
}

#[test]
fn test_vector_gradient() {
    let backend = GradientTestBackend::new();

    // Create a vector that requires grad
    let x = backend.create_from_slice(&[1.0, 2.0, 3.0], &[3]);
    let x = backend.requires_grad(x);

    // Compute sum of squares
    let x_squared = backend.mul(&x, &x);
    let sum = backend.sum(&x_squared, None);

    let grads = backend.backward(sum);
    let grad_x = backend.grad(&grads, &x).expect("Gradient should exist");

    // d(sum(x^2))/dx = 2x
    let grad_values = grad_x.to_vec();
    assert_eq!(grad_values, vec![2.0, 4.0, 6.0]);
}
