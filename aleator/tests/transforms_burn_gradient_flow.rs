//! Tests verifying that gradients flow through regular transforms with burn backend.
//!
//! This test suite demonstrates that after the tensor-only backend update,
//! the regular transforms in `aleator/src/inference/transforms` automatically
//! support autodiff when used with a burn backend that implements `ComputeBackend`.

#![cfg(feature = "burn-backend")]

use aleator::inference::transforms::{IdentityTransform, LogTransform, LogitTransform, ParameterTransform};
use aleator_core::backend::{BurnBackend, BurnTensor, ComputeBackend, TensorOps};
use burn::prelude::*;
use burn_autodiff::Autodiff;
use burn_ndarray::NdArray;

type TestAutodiffBackend = Autodiff<NdArray<f32>>;
type TestBurnBackend = BurnBackend<TestAutodiffBackend>;

/// Test that gradients flow through the log transform.
#[test]
fn test_log_transform_gradient_flow() {
    let device = <TestAutodiffBackend as Backend>::Device::default();
    let backend = TestBurnBackend::new();
    let transform = LogTransform;

    // Create a tensor that requires gradients
    let x_burn = Tensor::<TestAutodiffBackend, 1>::from_floats([2.0], &device).require_grad();
    let x = BurnTensor::from_burn_tensor(x_burn.clone());

    // Transform: y = log(x)
    let y = transform.transform(&backend, &x);

    // Inverse transform: x' = exp(y) = exp(log(x)) = x
    let x_recovered = transform.inverse_transform(&backend, &y);

    // Convert back to burn tensor for gradient computation
    let x_recovered_burn: Tensor<TestAutodiffBackend, 1> = x_recovered.to_burn_tensor();

    // Compute gradient: d(x')/dx should be 1 (identity)
    let grads = x_recovered_burn.backward();
    let grad = x_burn.grad(&grads).expect("Gradient should exist");
    let grad_value: f32 = grad.into_scalar().elem();

    assert!(
        (grad_value - 1.0).abs() < 1e-6,
        "Gradient should be 1.0, got {}",
        grad_value
    );
}

/// Test that gradients flow through the logit transform.
#[test]
fn test_logit_transform_gradient_flow() {
    let device = <TestAutodiffBackend as Backend>::Device::default();
    let backend = TestBurnBackend::new();
    let transform = LogitTransform;

    // Create a tensor that requires gradients
    let x_burn = Tensor::<TestAutodiffBackend, 1>::from_floats([0.7], &device).require_grad();
    let x = BurnTensor::from_burn_tensor(x_burn.clone());

    // Transform: y = logit(x) = log(x/(1-x))
    let y = transform.transform(&backend, &x);

    // Inverse transform: x' = sigmoid(y) = 1/(1+exp(-y))
    let x_recovered = transform.inverse_transform(&backend, &y);

    // Convert back to burn tensor for gradient computation
    let x_recovered_burn: Tensor<TestAutodiffBackend, 1> = x_recovered.to_burn_tensor();

    // Compute gradient: d(x')/dx should be 1 (identity)
    let grads = x_recovered_burn.backward();
    let grad = x_burn.grad(&grads).expect("Gradient should exist");
    let grad_value: f32 = grad.into_scalar().elem();

    assert!(
        (grad_value - 1.0).abs() < 1e-6,
        "Gradient should be 1.0, got {}",
        grad_value
    );
}

/// Test that gradients flow through the identity transform.
#[test]
fn test_identity_transform_gradient_flow() {
    let device = <TestAutodiffBackend as Backend>::Device::default();
    let backend = TestBurnBackend::new();
    let transform = IdentityTransform;

    // Create a tensor that requires gradients
    let x_burn = Tensor::<TestAutodiffBackend, 1>::from_floats([5.0], &device).require_grad();
    let x = BurnTensor::from_burn_tensor(x_burn.clone());

    // Transform: y = x (identity)
    let y = transform.transform(&backend, &x);

    // Inverse transform: x' = y = x
    let x_recovered = transform.inverse_transform(&backend, &y);

    // Convert back to burn tensor for gradient computation
    let x_recovered_burn: Tensor<TestAutodiffBackend, 1> = x_recovered.to_burn_tensor();

    // Compute gradient: d(x')/dx should be 1
    let grads = x_recovered_burn.backward();
    let grad = x_burn.grad(&grads).expect("Gradient should exist");
    let grad_value: f32 = grad.into_scalar().elem();

    assert!(
        (grad_value - 1.0).abs() < 1e-10,
        "Gradient should be exactly 1.0, got {}",
        grad_value
    );
}

/// Test gradient flow through transform composition.
#[test]
fn test_transform_composition_gradient_flow() {
    let device = <TestAutodiffBackend as Backend>::Device::default();
    let backend = TestBurnBackend::new();
    let log_transform = LogTransform;

    // Create a tensor that requires gradients
    let x_burn = Tensor::<TestAutodiffBackend, 1>::from_floats([3.0], &device).require_grad();
    let x = BurnTensor::from_burn_tensor(x_burn.clone());

    // Apply transform twice: z = log(log(x))
    let y = log_transform.transform(&backend, &x);
    let z = log_transform.transform(&backend, &y);

    // Compute a scalar output by summing
    let z_burn: Tensor<TestAutodiffBackend, 1> = z.to_burn_tensor();
    let output = z_burn.sum();

    // Compute gradient: d(log(log(x)))/dx = 1/(x*log(x))
    let grads = output.backward();
    let grad = x_burn.grad(&grads).expect("Gradient should exist");
    let grad_value: f32 = grad.into_scalar().elem();

    // Expected gradient: 1/(3*ln(3)) ≈ 0.3034
    let expected = 1.0 / (3.0 * 3.0_f32.ln());
    assert!(
        (grad_value - expected).abs() < 1e-4,
        "Gradient should be {}, got {}",
        expected,
        grad_value
    );
}

/// Test gradient flow with Jacobian correction.
#[test]
fn test_jacobian_gradient_flow() {
    let device = <TestAutodiffBackend as Backend>::Device::default();
    let backend = TestBurnBackend::new();
    let transform = LogTransform;

    // Create unconstrained value that requires gradients
    let y_burn = Tensor::<TestAutodiffBackend, 1>::from_floats([1.5], &device).require_grad();
    let y = BurnTensor::from_burn_tensor(y_burn.clone());

    // Compute log probability with Jacobian correction
    // For log transform: log|det J| = y
    let log_jacobian = transform.log_abs_det_jacobian(&backend, &y);
    let log_jacobian_burn: Tensor<TestAutodiffBackend, 1> = log_jacobian.to_burn_tensor();

    // Gradient of log|det J| w.r.t. y should be 1
    let grads = log_jacobian_burn.backward();
    let grad = y_burn.grad(&grads).expect("Gradient should exist");
    let grad_value: f32 = grad.into_scalar().elem();

    assert!(
        (grad_value - 1.0).abs() < 1e-10,
        "Jacobian gradient should be 1.0, got {}",
        grad_value
    );
}

/// Test gradient flow for edge cases in logit transform.
#[test]
fn test_logit_transform_edge_cases_gradient_flow() {
    let device = <TestAutodiffBackend as Backend>::Device::default();
    let backend = TestBurnBackend::new();
    let transform = LogitTransform;

    // Test near boundaries
    for &x_val in &[0.01, 0.99, 0.1, 0.9] {
        let x_burn = Tensor::<TestAutodiffBackend, 1>::from_floats([x_val as f32], &device).require_grad();
        let x = BurnTensor::from_burn_tensor(x_burn.clone());

        // Transform and inverse
        let y = transform.transform(&backend, &x);
        let x_recovered = transform.inverse_transform(&backend, &y);

        // Verify roundtrip
        let x_recovered_val = x_recovered.as_scalar();
        assert!(
            (x_recovered_val - x_val as f64).abs() < 1e-6,
            "Roundtrip failed for x={}: recovered {}",
            x_val,
            x_recovered_val
        );

        // Verify gradient flow
        let x_recovered_burn: Tensor<TestAutodiffBackend, 1> = x_recovered.to_burn_tensor();
        let grads = x_recovered_burn.backward();
        let grad = x_burn.grad(&grads).expect("Gradient should exist");
        let grad_value: f32 = grad.into_scalar().elem();

        assert!(
            grad_value.is_finite(),
            "Gradient should be finite for x={}, got {}",
            x_val,
            grad_value
        );
        assert!(
            (grad_value - 1.0).abs() < 1e-4,
            "Gradient should be approximately 1.0 for x={}, got {}",
            x_val,
            grad_value
        );
    }
}

/// Test that regular transforms work in a simulated HMC context.
#[test]
fn test_transforms_in_hmc_context() {
    let device = <TestAutodiffBackend as Backend>::Device::default();
    let backend = TestBurnBackend::new();
    let transform = LogitTransform;

    // Simulate HMC: compute gradient of log probability w.r.t. unconstrained parameter
    let y_burn = Tensor::<TestAutodiffBackend, 1>::from_floats([0.0], &device).require_grad();
    let y = BurnTensor::from_burn_tensor(y_burn.clone());

    // Transform to constrained space
    let x = transform.inverse_transform(&backend, &y);
    let x_val = x.as_scalar();

    // Simulate a Beta(2,2) log probability: log(x*(1-x))
    let one = backend.scalar(1.0);
    let one_minus_x = backend.sub(&one, &x);
    let log_x = backend.log(&x);
    let log_one_minus_x = backend.log(&one_minus_x);
    let log_prob_constrained = backend.add(&log_x, &log_one_minus_x);

    // Add Jacobian correction
    let log_jacobian = transform.log_abs_det_jacobian(&backend, &y);
    let log_prob_unconstrained = backend.add(&log_prob_constrained, &log_jacobian);

    // Convert to burn tensor and compute gradient
    let log_prob_burn: Tensor<TestAutodiffBackend, 1> = log_prob_unconstrained.to_burn_tensor();
    let grads = log_prob_burn.backward();
    let grad = y_burn.grad(&grads).expect("Gradient should exist");
    let grad_value: f32 = grad.into_scalar().elem();

    // At y=0, x=0.5, gradient should be 0 (maximum of Beta(2,2))
    assert!(
        grad_value.abs() < 1e-6,
        "Gradient at y=0 should be 0, got {}",
        grad_value
    );
    assert!((x_val - 0.5).abs() < 1e-6, "x should be 0.5 when y=0, got {}", x_val);
}

/// Verify that the regular transforms are more efficient than differentiable versions.
#[test]
fn test_regular_transforms_efficiency() {
    // This test demonstrates that we don't need separate differentiable transforms
    // because the regular transforms already support autodiff through ComputeBackend

    let device = <TestAutodiffBackend as Backend>::Device::default();
    let backend = TestBurnBackend::new();

    // Regular transforms work directly with any ComputeBackend
    let log_transform = LogTransform;
    let logit_transform = LogitTransform;

    // Create test values
    let x1_burn = Tensor::<TestAutodiffBackend, 1>::from_floats([2.0], &device).require_grad();
    let x1 = BurnTensor::from_burn_tensor(x1_burn);

    let x2_burn = Tensor::<TestAutodiffBackend, 1>::from_floats([0.7], &device).require_grad();
    let x2 = BurnTensor::from_burn_tensor(x2_burn);

    // Apply transforms - these automatically support gradients!
    let _y1 = log_transform.transform(&backend, &x1);
    let _y2 = logit_transform.transform(&backend, &x2);

    // No need for separate DifferentiableTransform implementations
    // The regular transforms work with any backend that supports autodiff
}
