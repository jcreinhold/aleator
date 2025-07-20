//! Test to verify aleator-core basic functionality after cleanup

use aleator_core::backend::{ComputeBackend, NativeBackend, TensorOps};
use aleator_core::distributions::{Distribution, bernoulli, beta, gamma, normal, uniform};
use rand::thread_rng;

#[test]
fn test_basic_backend_operations() {
    let backend = NativeBackend::<f64>::new();

    // Test scalar operations
    let a = backend.scalar(2.0);
    let b = backend.scalar(3.0);

    let sum = backend.add(&a, &b);
    assert!((sum.as_scalar() - 5.0).abs() < 1e-10);

    let product = backend.mul(&a, &b);
    assert!((product.as_scalar() - 6.0).abs() < 1e-10);

    let quotient = backend.div(&b, &a);
    assert!((quotient.as_scalar() - 1.5).abs() < 1e-10);
}

#[test]
fn test_tensor_operations() {
    let backend = NativeBackend::<f64>::new();

    // Test tensor creation
    let tensor = backend.from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    assert_eq!(tensor.shape(), &[2, 2]);
    assert_eq!(tensor.numel(), 4);

    // Test broadcasting
    let scalar = backend.scalar(10.0);
    let result = backend.add(&tensor, &scalar);
    assert_eq!(result.shape(), &[2, 2]);

    let values = result.to_vec();
    assert!((values[0] - 11.0).abs() < 1e-10);
    assert!((values[1] - 12.0).abs() < 1e-10);
    assert!((values[2] - 13.0).abs() < 1e-10);
    assert!((values[3] - 14.0).abs() < 1e-10);
}

#[test]
fn test_all_distributions() {
    let backend = NativeBackend::<f64>::new();
    let mut rng = thread_rng();

    // Test Normal distribution
    let normal_dist = normal(&backend, 0.0, 1.0);
    let sample = normal_dist.sample(&mut rng);
    assert!(sample.is_scalar());

    let log_prob = normal_dist.log_prob(&backend.scalar(0.0));
    assert!(log_prob.as_scalar() <= 0.0);

    // Test Uniform distribution
    let uniform_dist = uniform(&backend, 0.0, 1.0);
    let sample = uniform_dist.sample(&mut rng);
    let value = sample.as_scalar();
    assert!(value >= 0.0 && value < 1.0);

    // Test Bernoulli distribution
    let bernoulli_dist = bernoulli(&backend, 0.5);
    let sample = bernoulli_dist.sample(&mut rng);
    let value = sample.as_scalar();
    assert!(value == 0.0 || value == 1.0);

    // Test Beta distribution
    let beta_dist = beta(&backend, 2.0, 3.0);
    let sample = beta_dist.sample(&mut rng);
    let value = sample.as_scalar();
    assert!(value >= 0.0 && value <= 1.0);

    // Test Gamma distribution
    let gamma_dist = gamma(&backend, 2.0, 1.0);
    let sample = gamma_dist.sample(&mut rng);
    let value = sample.as_scalar();
    assert!(value > 0.0);
}

#[test]
fn test_log_probability_calculations() {
    let backend = NativeBackend::<f64>::new();

    // Test normal distribution log probability at mean
    let normal_dist = normal(&backend, 0.0, 1.0);
    let log_prob_at_mean = normal_dist.log_prob(&backend.scalar(0.0));

    // Standard normal at mean should be log(1/sqrt(2π)) ≈ -0.9189
    let expected = -0.5 * (2.0 * std::f64::consts::PI).ln();
    assert!((log_prob_at_mean.as_scalar() - expected).abs() < 1e-10);

    // Test uniform distribution
    let uniform_dist = uniform(&backend, 0.0, 2.0);
    let log_prob_inside = uniform_dist.log_prob(&backend.scalar(1.0));
    let expected_uniform = -(2.0_f64.ln()); // log(1/2)
    assert!((log_prob_inside.as_scalar() - expected_uniform).abs() < 1e-10);

    // Outside range should be -∞
    let log_prob_outside = uniform_dist.log_prob(&backend.scalar(3.0));
    assert!(log_prob_outside.as_scalar().is_infinite() && log_prob_outside.as_scalar() < 0.0);
}

#[test]
fn test_prelude_imports() {
    use aleator_core::prelude::*;

    let backend = NativeBackend::<f64>::new();
    let mut rng = thread_rng();

    // Test that prelude provides all necessary imports
    let dist = normal(&backend, 100.0, 15.0);
    let sample = dist.sample(&mut rng);
    let log_prob = dist.log_prob(&sample);

    assert!(sample.is_scalar());
    assert!(log_prob.as_scalar() <= 0.0);
}
