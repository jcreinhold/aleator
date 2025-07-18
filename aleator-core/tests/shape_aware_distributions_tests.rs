//! Tests for shape-aware distributions
//!
//! These tests verify that distributions can work with both scalar
//! and tensor-valued parameters and samples.
//!
//! NOTE: These tests require a backend that implements `TensorBackend`.
//! `SimpleBackend` doesn't support tensors, so these tests are disabled for now.

#![allow(clippy::indexing_slicing)]

use aleator_core::backend::{ComputationBackend, SimpleBackend, TensorBackend};
use aleator_core::distributions::shape_aware::ShapeAwareDistribution;
use aleator_core::value::{Shape, Value};
use approx::assert_relative_eq;
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;

// Helper to create a seeded RNG for reproducible tests
fn test_rng() -> ChaCha8Rng {
    ChaCha8Rng::seed_from_u64(42)
}

#[test]
fn test_normal_scalar_parameters_scalar_sample() {
    let mean = Value::<SimpleBackend>::scalar(0.0);
    let std = Value::scalar(1.0);
    let dist = aleator_core::distributions::shape_aware::Normal::new(mean, std).unwrap();

    let mut rng = test_rng();
    let sample = dist.sample(&mut rng);

    // Should return a scalar sample
    assert!(sample.is_scalar());

    // Log prob should also work
    let log_prob = dist.log_prob(&sample);
    assert!(log_prob.is_scalar());
}

#[test]
fn test_normal_tensor_parameters_tensor_sample() {
    // Create tensor parameters - different mean and std for each element
    let mean_data = vec![0.0, 1.0, -1.0, 2.0];
    let mean = Value::<SimpleBackend>::tensor(
        SimpleBackend::tensor_from_slice(&mean_data, &[2, 2]),
        Shape::new(vec![2, 2]),
    );

    let std_data = vec![1.0, 0.5, 2.0, 1.5];
    let std = Value::tensor(
        SimpleBackend::tensor_from_slice(&std_data, &[2, 2]),
        Shape::new(vec![2, 2]),
    );

    let dist = aleator_core::distributions::shape_aware::Normal::new(mean, std).unwrap();

    let mut rng = test_rng();
    let sample = dist.sample(&mut rng);

    // Should return a tensor sample with same shape
    assert_eq!(sample.shape(), Shape::new(vec![2, 2]));

    // Log prob should work with tensor input
    let log_prob = dist.log_prob(&sample);
    assert_eq!(log_prob.shape(), Shape::new(vec![2, 2]));
}

#[test]
fn test_normal_broadcasting_scalar_mean_tensor_std() {
    // Scalar mean, tensor std - should broadcast
    let mean = Value::<SimpleBackend>::scalar(0.0);
    let std = Value::tensor(
        SimpleBackend::tensor_from_slice(&[1.0, 2.0, 0.5], &[3]),
        Shape::new(vec![3]),
    );

    let dist = aleator_core::distributions::shape_aware::Normal::new(mean, std).unwrap();

    let mut rng = test_rng();
    let sample = dist.sample(&mut rng);

    // Should return tensor with shape of std
    assert_eq!(sample.shape(), Shape::new(vec![3]));
}

#[test]
fn test_normal_broadcasting_tensor_mean_scalar_std() {
    // Tensor mean, scalar std - should broadcast
    let mean = Value::<SimpleBackend>::tensor(
        SimpleBackend::tensor_from_slice(&[0.0, 1.0, -1.0], &[3]),
        Shape::new(vec![3]),
    );
    let std = Value::scalar(1.0);

    let dist = aleator_core::distributions::shape_aware::Normal::new(mean, std).unwrap();

    let mut rng = test_rng();
    let sample = dist.sample(&mut rng);

    // Should return tensor with shape of mean
    assert_eq!(sample.shape(), Shape::new(vec![3]));
}

#[test]
fn test_normal_batch_sampling() {
    let mean = Value::<SimpleBackend>::scalar(0.0);
    let std = Value::scalar(1.0);
    let dist = aleator_core::distributions::shape_aware::Normal::new(mean, std).unwrap();

    let mut rng = test_rng();
    let batch_shape = Shape::new(vec![10, 5]);
    let samples = dist.sample_batch(&mut rng, &batch_shape);

    // Should return tensor with requested batch shape
    assert_eq!(samples.shape(), batch_shape);

    // Each sample should have reasonable values
    if let Value::Tensor { data, .. } = &samples {
        let values = SimpleBackend::tensor_to_scalars(data);
        for val in values {
            let v = SimpleBackend::to_f64(&val);
            assert!(v > -5.0 && v < 5.0); // 5 sigma range
        }
    }
}

#[test]
fn test_uniform_shape_aware() {
    // Test uniform distribution with tensor bounds
    let low = Value::<SimpleBackend>::tensor(
        SimpleBackend::tensor_from_slice(&[0.0, -1.0, 2.0], &[3]),
        Shape::new(vec![3]),
    );
    let high = Value::<SimpleBackend>::tensor(
        SimpleBackend::tensor_from_slice(&[1.0, 1.0, 3.0], &[3]),
        Shape::new(vec![3]),
    );

    let dist = aleator_core::distributions::shape_aware::Uniform::new(low, high).unwrap();

    let mut rng = test_rng();
    let sample = dist.sample(&mut rng);

    assert_eq!(sample.shape(), Shape::new(vec![3]));

    // Check bounds
    if let Value::Tensor { data, .. } = &sample {
        let values = SimpleBackend::tensor_to_scalars(data);
        assert!(SimpleBackend::to_f64(&values[0]) >= 0.0 && SimpleBackend::to_f64(&values[0]) < 1.0);
        assert!(SimpleBackend::to_f64(&values[1]) >= -1.0 && SimpleBackend::to_f64(&values[1]) < 1.0);
        assert!(SimpleBackend::to_f64(&values[2]) >= 2.0 && SimpleBackend::to_f64(&values[2]) < 3.0);
    }
}

#[test]
fn test_gamma_shape_aware() {
    // Test gamma distribution with shape-aware parameters
    let alpha =
        Value::<SimpleBackend>::tensor(SimpleBackend::tensor_from_slice(&[2.0, 3.0], &[2]), Shape::new(vec![2]));
    let beta = Value::<SimpleBackend>::scalar(1.0);

    let dist = aleator_core::distributions::shape_aware::Gamma::new(alpha, beta).unwrap();

    let mut rng = test_rng();
    let sample = dist.sample(&mut rng);

    assert_eq!(sample.shape(), Shape::new(vec![2]));

    // All samples should be positive
    if let Value::Tensor { data, .. } = &sample {
        let values = SimpleBackend::tensor_to_scalars(data);
        for val in values {
            assert!(SimpleBackend::to_f64(&val) > 0.0);
        }
    }
}

#[test]
fn test_bernoulli_shape_aware() {
    // Test Bernoulli with tensor probabilities
    let probs = Value::<SimpleBackend>::tensor(
        SimpleBackend::tensor_from_slice(&[0.1, 0.5, 0.9], &[3]),
        Shape::new(vec![3]),
    );

    let dist = aleator_core::distributions::shape_aware::Bernoulli::new(probs).unwrap();

    let mut rng = test_rng();

    // Sample many times to check probabilities
    let n_samples = 1000;
    let mut counts = [0.0; 3];

    for _ in 0..n_samples {
        let sample = dist.sample(&mut rng);
        if let Value::Tensor { data, .. } = &sample {
            let values = SimpleBackend::tensor_to_scalars(data);
            for (i, val) in values.iter().enumerate() {
                if SimpleBackend::to_f64(val) > 0.5 {
                    counts[i] += 1.0;
                }
            }
        }
    }

    // Check empirical probabilities
    assert_relative_eq!(counts[0] / f64::from(n_samples), 0.1, epsilon = 0.05);
    assert_relative_eq!(counts[1] / f64::from(n_samples), 0.5, epsilon = 0.05);
    assert_relative_eq!(counts[2] / f64::from(n_samples), 0.9, epsilon = 0.05);
}

#[test]
fn test_distribution_parameter_validation() {
    // Test that invalid parameters are rejected

    // Negative standard deviation
    let mean = Value::<SimpleBackend>::scalar(0.0);
    let std = Value::scalar(-1.0);
    assert!(aleator_core::distributions::shape_aware::Normal::new(mean, std).is_err());

    // Mismatched shapes (when not broadcastable)
    let mean = Value::<SimpleBackend>::tensor(SimpleBackend::tensor_from_slice(&[0.0, 1.0], &[2]), Shape::new(vec![2]));
    let std = Value::tensor(
        SimpleBackend::tensor_from_slice(&[1.0, 1.0, 1.0], &[3]),
        Shape::new(vec![3]),
    );
    assert!(aleator_core::distributions::shape_aware::Normal::new(mean, std).is_err());
}

#[test]
fn test_log_prob_shape_consistency() {
    // Test that log_prob returns correct shapes
    let mean = Value::<SimpleBackend>::tensor(SimpleBackend::tensor_from_slice(&[0.0, 1.0], &[2]), Shape::new(vec![2]));
    let std = Value::<SimpleBackend>::scalar(1.0);

    let dist = aleator_core::distributions::shape_aware::Normal::new(mean, std).unwrap();

    // Scalar input -> broadcasted output
    let scalar_value = Value::scalar(0.5);
    let log_prob = dist.log_prob(&scalar_value);
    assert_eq!(log_prob.shape(), Shape::new(vec![2]));

    // Tensor input with same shape
    let tensor_value = Value::tensor(SimpleBackend::tensor_from_slice(&[0.0, 1.0], &[2]), Shape::new(vec![2]));
    let log_prob = dist.log_prob(&tensor_value);
    assert_eq!(log_prob.shape(), Shape::new(vec![2]));
}

#[cfg(feature = "burn-backend")]
#[test]
fn test_shape_aware_with_burn_backend() {
    use aleator_core::backend::burn::BurnBackend;
    use burn_ndarray::NdArray;

    type Burn = BurnBackend<NdArray>;

    // Test with Burn backend
    let mean = Value::<Burn>::tensor(
        Burn::tensor_from_slice(&[Burn::from_f64(0.0), Burn::from_f64(1.0)], &[2]),
        Shape::new(vec![2]),
    );
    let std = Value::scalar(Burn::from_f64(1.0));

    let dist = aleator_core::distributions::shape_aware::Normal::<Burn>::new(mean, std).unwrap();

    let mut rng = test_rng();
    let sample = dist.sample(&mut rng);

    assert_eq!(sample.shape(), Shape::new(vec![2]));
}
