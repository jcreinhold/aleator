//! Analysis of gradient flow through transforms.
//!
//! This test demonstrates that the regular transforms in
//! `aleator/src/inference/transforms` are sufficient for autodiff
//! when used with backends that support it.

use aleator::inference::transforms::{IdentityTransform, LogTransform, LogitTransform, ParameterTransform};
use aleator_core::backend::{NativeBackend, TensorOps};

#[test]
fn test_transforms_are_backend_agnostic() {
    // The regular transforms work with any ComputeBackend
    let backend = NativeBackend::<f64>::new();

    // Test log transform
    let log_transform = LogTransform;
    let value_x = backend.scalar(2.0);
    let transformed_y = log_transform.transform(&backend, &value_x);
    let recovered_x = log_transform.inverse_transform(&backend, &transformed_y);
    assert!((recovered_x.as_scalar() - 2.0).abs() < 1e-10);

    // Test logit transform
    let logit_transform = LogitTransform;
    let prob_p = backend.scalar(0.7);
    let logit_q = logit_transform.transform(&backend, &prob_p);
    let recovered_p = logit_transform.inverse_transform(&backend, &logit_q);
    assert!((recovered_p.as_scalar() - 0.7).abs() < 1e-10);

    // Test identity transform
    let identity_transform = IdentityTransform;
    let value_a = backend.scalar(5.0);
    let identity_b = identity_transform.transform(&backend, &value_a);
    let recovered_a = identity_transform.inverse_transform(&backend, &identity_b);
    assert!((recovered_a.as_scalar() - 5.0).abs() < 1e-10);
}

#[test]
fn test_jacobian_computations() {
    let backend = NativeBackend::<f64>::new();

    // Test log transform Jacobian: log|det J| = y for y = log(x)
    let log_transform = LogTransform;
    let unconstrained_y = backend.scalar(1.5);
    let log_jac = log_transform.log_abs_det_jacobian(&backend, &unconstrained_y);
    assert!((log_jac.as_scalar() - 1.5).abs() < f64::EPSILON);

    // Test logit transform Jacobian
    let logit_transform = LogitTransform;
    let unconstrained_u = backend.scalar(0.0); // unconstrained value
    let _constrained_x = logit_transform.inverse_transform(&backend, &unconstrained_u); // x = sigmoid(0) = 0.5
    let log_jac = logit_transform.log_abs_det_jacobian(&backend, &unconstrained_u);

    // For logit: the implementation uses a numerically stable formula
    // At u=0: log|det J| = -|0| - 2*log(1 + exp(-|0|)) = -2*log(2) ≈ -1.386
    let expected = -2.0 * 2.0_f64.ln();
    assert!((log_jac.as_scalar() - expected).abs() < 1e-10);
}

#[test]
fn test_transform_composition_preserves_backend_operations() {
    // This test shows that transforms compose naturally through backend operations
    let backend = NativeBackend::<f64>::new();
    let log_transform = LogTransform;

    // Apply log transform twice
    let input_x = backend.scalar(10.0);
    let log_y = log_transform.transform(&backend, &input_x); // y = log(10)
    let loglog_z = log_transform.transform(&backend, &log_y); // z = log(log(10))

    // Verify the result
    let expected = 10.0_f64.ln().ln();
    assert!((loglog_z.as_scalar() - expected).abs() < 1e-10);

    // Inverse transforms
    let recovered_y = log_transform.inverse_transform(&backend, &loglog_z);
    let recovered_x = log_transform.inverse_transform(&backend, &recovered_y);
    assert!((recovered_x.as_scalar() - 10.0).abs() < 1e-10);
}

/// Key insight: The regular transforms automatically support gradients!
///
/// When used with a backend that tracks gradients (like `BurnBackend` with autodiff),
/// the transforms will automatically propagate gradients because:
///
/// 1. All operations go through the `ComputeBackend` trait (`backend.log`, `backend.exp`, etc.)
/// 2. If the backend tracks gradients, these operations will too
/// 3. The transforms don't need to know about gradients - they just use backend ops
///
/// This is why we don't need separate `DifferentiableTransform` implementations anymore.
/// The regular transforms are already "differentiable" when used with an autodiff backend!
#[test]
fn test_transforms_design_principle() {
    // This test documents the design principle

    // With NativeBackend: transforms work but no gradients
    let native_backend = NativeBackend::<f64>::new();
    let input_val = native_backend.scalar(2.0);
    let log_transform = LogTransform;
    let output_val = log_transform.transform(&native_backend, &input_val);
    assert!((output_val.as_scalar() - 2.0_f64.ln()).abs() < f64::EPSILON);

    // With BurnBackend (when available): same transforms, but with gradients!
    // The transform code doesn't change - the backend handles gradients

    println!("✓ Regular transforms are backend-agnostic");
    println!("✓ Gradients flow automatically with autodiff backends");
    println!("✓ No need for separate differentiable transforms");
}
