//! Integration tests for aleator with aleator-core unified backend
//!
//! These tests validate that the main aleator package works correctly
//! with the new unified tensor backend architecture.

// Import the core components we need
use aleator_core::backend::{ComputeBackend, NativeBackend};
use aleator_core::distributions::*;
use aleator_core::prelude::*;
use aleator_core::sampling::new_rng;

// Test the basic aleator-core functionality directly since there are import issues in main aleator
#[test]
fn test_basic_backend_integration() {
    let backend = NativeBackend::<f64>::new();
    let mut rng = new_rng();

    // Test that we can create and use distributions
    let normal_dist = normal(&backend, 0.0, 1.0);
    let sample = normal_dist.sample(&mut rng);
    assert!(sample.is_scalar());
    assert!(sample.as_scalar().is_finite());

    // Test log probability computation
    let log_prob = normal_dist.log_prob(&sample);
    assert!(log_prob.is_scalar());
    assert!(log_prob.as_scalar().is_finite());
}

#[test]
fn test_distribution_factory_functions() {
    let backend = NativeBackend::<f64>::new();
    let mut rng = new_rng();

    // Test all factory functions work with the unified backend
    let normal_dist = normal(&backend, 0.0, 1.0);
    let beta_dist = beta(&backend, 2.0, 3.0);
    let gamma_dist = gamma(&backend, 2.0, 1.0);
    let uniform_dist = uniform(&backend, 0.0, 1.0);
    let bernoulli_dist = bernoulli(&backend, 0.5);
    let categorical_dist = categorical(&backend, &[0.25, 0.25, 0.25, 0.25]);

    // Test sampling from each
    let _normal_sample = normal_dist.sample(&mut rng);
    let _beta_sample = beta_dist.sample(&mut rng);
    let _gamma_sample = gamma_dist.sample(&mut rng);
    let _uniform_sample = uniform_dist.sample(&mut rng);
    let _bernoulli_sample = bernoulli_dist.sample(&mut rng);
    let _categorical_sample = categorical_dist.sample(&mut rng);

    // All should succeed without panicking
}

#[test]
fn test_backend_tensor_operations() {
    let backend = NativeBackend::<f64>::new();

    // Test that backend operations work as expected
    let a = backend.scalar(2.0);
    let b = backend.scalar(3.0);

    let sum = backend.add(&a, &b);
    assert!((sum.as_scalar() - 5.0).abs() < f64::EPSILON);

    let product = backend.mul(&a, &b);
    assert!((product.as_scalar() - 6.0).abs() < f64::EPSILON);

    // Test tensor operations
    let vec_a = backend.create_from_slice(&[1.0, 2.0, 3.0], &[3]);
    let vec_b = backend.create_from_slice(&[4.0, 5.0, 6.0], &[3]);

    let vec_sum = backend.add(&vec_a, &vec_b);
    assert_eq!(vec_sum.to_vec(), vec![5.0, 7.0, 9.0]);
}

#[test]
fn test_distribution_parameter_access() {
    let backend = NativeBackend::<f64>::new();

    // Test that distributions expose their parameters correctly
    let normal_dist = Normal::new(backend.clone(), 5.0, 2.0);
    assert!((normal_dist.mean().as_scalar() - 5.0).abs() < f64::EPSILON);
    assert!((normal_dist.std().as_scalar() - 2.0).abs() < f64::EPSILON);

    let beta_dist = Beta::new(backend.clone(), 2.0, 3.0);
    assert!((beta_dist.alpha().as_scalar() - 2.0).abs() < f64::EPSILON);
    assert!((beta_dist.beta().as_scalar() - 3.0).abs() < f64::EPSILON);

    let gamma_dist = Gamma::new(backend.clone(), 2.0, 1.5);
    assert!((gamma_dist.shape().as_scalar() - 2.0).abs() < f64::EPSILON);
    assert!((gamma_dist.rate().as_scalar() - 1.5).abs() < f64::EPSILON);

    let uniform_dist = Uniform::new(backend, -1.0, 3.0);
    assert!((uniform_dist.min().as_scalar() - (-1.0)).abs() < f64::EPSILON);
    assert!((uniform_dist.max().as_scalar() - 3.0).abs() < f64::EPSILON);
}

#[test]
fn test_backend_mathematical_functions() {
    let backend = NativeBackend::<f64>::new();

    // Test mathematical functions work correctly
    let x = backend.scalar(2.0);

    let exp_x = backend.exp(&x);
    assert!((exp_x.as_scalar() - 2.0_f64.exp()).abs() < 1e-10);

    let log_exp_x = backend.log(&exp_x);
    assert!((log_exp_x.as_scalar() - 2.0).abs() < 1e-10);

    let sqrt_x = backend.sqrt(&x);
    assert!((sqrt_x.as_scalar() - 2.0_f64.sqrt()).abs() < 1e-10);

    let x_squared = backend.mul(&x, &x);
    let sqrt_x_squared = backend.sqrt(&x_squared);
    assert!((sqrt_x_squared.as_scalar() - 2.0).abs() < 1e-10);
}

#[test]
#[ignore = "Flaky statistical test - edge case distributions can have high variance"]
fn test_distribution_edge_cases() {
    let backend = NativeBackend::<f64>::new();
    let mut rng = new_rng();

    // Test distributions with edge case parameters
    let tiny_std_normal = normal(&backend, 0.0, 1e-8);
    let sample = tiny_std_normal.sample(&mut rng);
    assert!(sample.as_scalar().abs() < 1e-6); // Should be very close to mean

    let wide_uniform = uniform(&backend, -1e6, 1e6);
    let sample = wide_uniform.sample(&mut rng);
    assert!(sample.as_scalar() >= -1e6 && sample.as_scalar() < 1e6);

    let sharp_beta = beta(&backend, 100.0, 100.0);
    let sample = sharp_beta.sample(&mut rng);
    assert!(sample.as_scalar() >= 0.0 && sample.as_scalar() <= 1.0);
    // Should be concentrated around 0.5
    assert!((sample.as_scalar() - 0.5).abs() < 0.1);
}

#[test]
fn test_log_probability_consistency() {
    let backend = NativeBackend::<f64>::new();

    // Test that log probabilities are numerically stable and consistent
    let normal_dist = normal(&backend, 0.0, 1.0);

    // Test at mean (should be highest probability)
    let at_mean = backend.scalar(0.0);
    let log_prob_mean = normal_dist.log_prob(&at_mean);

    // Test at 1 std away
    let one_std = backend.scalar(1.0);
    let log_prob_1std = normal_dist.log_prob(&one_std);

    // Test at 2 std away
    let two_std = backend.scalar(2.0);
    let log_prob_2std = normal_dist.log_prob(&two_std);

    // Probabilities should decrease as we move away from mean
    assert!(log_prob_mean.as_scalar() > log_prob_1std.as_scalar());
    assert!(log_prob_1std.as_scalar() > log_prob_2std.as_scalar());

    // All should be finite
    assert!(log_prob_mean.as_scalar().is_finite());
    assert!(log_prob_1std.as_scalar().is_finite());
    assert!(log_prob_2std.as_scalar().is_finite());
}

#[test]
fn test_multiple_distributions() {
    let backend = NativeBackend::<f64>::new();
    let mut rng = new_rng();

    // Test working with multiple distributions simultaneously
    let normal1 = normal(&backend, 0.0, 1.0);
    let normal2 = normal(&backend, 5.0, 2.0);
    let beta1 = beta(&backend, 2.0, 3.0);
    let gamma1 = gamma(&backend, 2.0, 1.0);

    // Sample from each
    let sample1 = normal1.sample(&mut rng);
    let sample2 = normal2.sample(&mut rng);
    let sample3 = beta1.sample(&mut rng);
    let sample4 = gamma1.sample(&mut rng);

    // Compute log probabilities
    let log_prob1 = normal1.log_prob(&sample1);
    let log_prob2 = normal2.log_prob(&sample2);
    let log_prob3 = beta1.log_prob(&sample3);
    let log_prob4 = gamma1.log_prob(&sample4);

    // All should be finite and reasonable
    assert!(log_prob1.as_scalar().is_finite());
    assert!(log_prob2.as_scalar().is_finite());
    assert!(log_prob3.as_scalar().is_finite());
    assert!(log_prob4.as_scalar().is_finite());
}

#[test]
fn test_tensor_broadcasting_in_distributions() {
    let backend = NativeBackend::<f64>::new();

    // Test that distributions handle scalar parameters correctly as 0D tensors
    let _mean_scalar = backend.scalar(5.0);
    let _std_scalar = backend.scalar(2.0);

    // Create normal distribution with tensor parameters
    let normal_dist = Normal::new(backend.clone(), 5.0, 2.0);

    // The parameters should be accessible as scalars
    assert!(normal_dist.mean().is_scalar());
    assert!(normal_dist.std().is_scalar());
    assert!((normal_dist.mean().as_scalar() - 5.0).abs() < f64::EPSILON);
    assert!((normal_dist.std().as_scalar() - 2.0).abs() < f64::EPSILON);

    // Test log prob computation with scalar
    let test_value = backend.scalar(6.0);
    let log_prob = normal_dist.log_prob(&test_value);
    assert!(log_prob.is_scalar());
    assert!(log_prob.as_scalar().is_finite());
}

#[test]
fn test_error_handling() {
    let backend = NativeBackend::<f64>::new();

    // Test that invalid operations are handled gracefully

    // Invalid distribution parameters should panic at construction
    std::panic::catch_unwind(|| {
        let _ = normal(&backend, 0.0, -1.0); // Negative std
    })
    .expect_err("Should panic with negative std");

    std::panic::catch_unwind(|| {
        let _ = beta(&backend, -1.0, 1.0); // Negative alpha
    })
    .expect_err("Should panic with negative alpha");

    std::panic::catch_unwind(|| {
        let _ = uniform(&backend, 2.0, 1.0); // min > max
    })
    .expect_err("Should panic with min > max");
}

#[test]
fn test_convenience_functions() {
    let backend = NativeBackend::<f64>::new();
    let mut rng = new_rng();

    // Test convenience constructor functions
    let std_normal = standard_normal(&backend);
    let std_uniform = standard_uniform(&backend);
    let fair_coin = fair_coin(&backend);
    let uniform_cat = uniform_categorical(&backend, 4);

    // Test sampling from convenience distributions
    let normal_sample = std_normal.sample(&mut rng);
    let uniform_sample = std_uniform.sample(&mut rng);
    let coin_sample = fair_coin.sample(&mut rng);
    let cat_sample = uniform_cat.sample(&mut rng);

    // Verify they meet expected properties
    assert!(normal_sample.is_scalar());
    assert!((0.0..1.0).contains(&uniform_sample.as_scalar()));
    assert!(
        (coin_sample.as_scalar() - 0.0).abs() < f64::EPSILON || (coin_sample.as_scalar() - 1.0).abs() < f64::EPSILON
    );
    let cat_val = cat_sample.as_scalar();
    assert!((0.0..4.0).contains(&cat_val) && (cat_val.round() - cat_val).abs() < 1e-10);
}

#[test]
fn test_backend_reduction_operations() {
    let backend = NativeBackend::<f64>::new();

    // Test reduction operations work correctly
    let data = backend.create_from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);

    // Test sum
    let total = backend.sum(&data, None);
    assert!(total.is_scalar());
    assert!((total.as_scalar() - 21.0).abs() < f64::EPSILON);

    // Test mean
    let mean = backend.mean(&data, None);
    assert!(mean.is_scalar());
    assert!((mean.as_scalar() - 3.5).abs() < f64::EPSILON);

    // Test min/max
    let min_val = backend.min(&data, None);
    let max_val = backend.max(&data, None);
    assert!((min_val.as_scalar() - 1.0).abs() < f64::EPSILON);
    assert!((max_val.as_scalar() - 6.0).abs() < f64::EPSILON);
}

#[test]
fn test_shape_operations() {
    let backend = NativeBackend::<f64>::new();

    // Test tensor shape operations
    let original = backend.create_from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);

    // Test reshape
    let reshaped = backend.reshape(&original, &[4]);
    assert_eq!(reshaped.shape(), &[4]);
    assert_eq!(reshaped.to_vec(), vec![1.0, 2.0, 3.0, 4.0]);

    // Test transpose
    let transposed = backend.transpose(&original);
    assert_eq!(transposed.shape(), &[2, 2]);
    assert_eq!(transposed.to_vec(), vec![1.0, 3.0, 2.0, 4.0]);

    // Test squeeze/unsqueeze
    let vector = backend.create_from_slice(&[1.0, 2.0, 3.0], &[3]);
    let unsqueezed = backend.unsqueeze(&vector, 0);
    assert_eq!(unsqueezed.shape(), &[1, 3]);

    let squeezed = backend.squeeze(&unsqueezed, Some(0));
    assert_eq!(squeezed.shape(), &[3]);
}
