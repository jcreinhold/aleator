//! Comprehensive tests for distribution correctness and consistency
//!
//! These tests validate that distributions behave correctly with the
//! unified tensor backend and maintain statistical properties.
//!
//! # Test Strategy
//! - Deterministic seeded RNGs for reproducibility
//! - Multiple seeds to catch seed-specific failures
//! - Adaptive tolerances based on sample size
//! - Statistical power analysis for sample size selection

use aleator_core::backend::{ComputeBackend, NativeBackend, TensorOps};
use aleator_core::distributions::*;
use aleator_core::test_utils::{
    RECOMMENDED_SAMPLES_STATISTICAL, STANDARD_TEST_SEEDS, adaptive_tolerance, test_rng, with_seeds,
};
use approx::assert_relative_eq;
// fastrand::Rng is used directly by Distribution trait

/// Test distribution statistical properties with many samples
fn test_distribution_properties<D, B>(
    dist: &D,
    expected_mean: f64,
    expected_var: f64,
    name: &str,
    rng: &mut fastrand::Rng,
    seed: u64,
) where
    D: Distribution<B>,
    B: ComputeBackend<Scalar = f64>,
{
    // Sample many values
    let n_samples = RECOMMENDED_SAMPLES_STATISTICAL;
    let samples: Vec<f64> = (0..n_samples).map(|_| dist.sample(rng).as_scalar()).collect();

    // Calculate sample statistics
    let sample_mean = samples.iter().sum::<f64>() / n_samples as f64;
    let sample_var = samples.iter().map(|x| (x - sample_mean).powi(2)).sum::<f64>() / (n_samples - 1) as f64;

    // Use adaptive tolerances based on sample size
    // For mean: use 4 standard errors (99.99% confidence) instead of 3
    let mean_tolerance = adaptive_tolerance(n_samples, 4.0 * (expected_var / n_samples as f64).sqrt());
    // For variance: use larger tolerance as variance estimates are less stable
    let var_tolerance = adaptive_tolerance(n_samples, 0.3 * expected_var.max(0.01));

    assert!(
        (sample_mean - expected_mean).abs() < mean_tolerance,
        "Seed {seed}: Mean test failed for {name}: expected {expected_mean}, got {sample_mean}, tolerance {mean_tolerance}",
    );

    assert!(
        (sample_var - expected_var).abs() < var_tolerance,
        "Seed {seed}: Variance test failed for {name}: expected {expected_var}, got {sample_var}, tolerance {var_tolerance}",
    );
}

#[test]
fn test_normal_distribution_properties() {
    with_seeds(STANDARD_TEST_SEEDS, |seed, rng| {
        let backend = NativeBackend::<f64>::new();

        // Standard normal
        let std_normal = normal(&backend, 0.0, 1.0);
        test_distribution_properties(&std_normal, 0.0, 1.0, "Standard Normal", rng, seed);

        // Normal with different parameters
        let normal_dist = normal(&backend, 5.0, 2.0);
        test_distribution_properties(&normal_dist, 5.0, 4.0, "Normal(5, 2)", rng, seed);
    });
}

#[test]
fn test_uniform_distribution_properties() {
    with_seeds(STANDARD_TEST_SEEDS, |seed, rng| {
        let backend = NativeBackend::<f64>::new();

        // Uniform [0, 1]
        let uniform01 = uniform(&backend, 0.0, 1.0);
        let expected_mean = 0.5;
        let expected_var = 1.0 / 12.0;
        test_distribution_properties(&uniform01, expected_mean, expected_var, "Uniform(0, 1)", rng, seed);

        // Uniform [2, 5]
        let uniform25 = uniform(&backend, 2.0, 5.0);
        let expected_mean = 3.5;
        let expected_var = (5.0_f64 - 2.0_f64).powi(2) / 12.0;
        test_distribution_properties(&uniform25, expected_mean, expected_var, "Uniform(2, 5)", rng, seed);
    });
}

#[test]
fn test_beta_distribution_properties() {
    with_seeds(STANDARD_TEST_SEEDS, |seed, rng| {
        let backend = NativeBackend::<f64>::new();

        // Beta(2, 2) - symmetric
        let beta_22 = beta(&backend, 2.0, 2.0);
        let alpha = 2.0_f64;
        let beta_param = 2.0_f64;
        let expected_mean = alpha / (alpha + beta_param);
        let expected_var = (alpha * beta_param) / ((alpha + beta_param).powi(2) * (alpha + beta_param + 1.0));
        test_distribution_properties(&beta_22, expected_mean, expected_var, "Beta(2, 2)", rng, seed);
    });
}

#[test]
fn test_gamma_distribution_properties() {
    with_seeds(STANDARD_TEST_SEEDS, |seed, rng| {
        let backend = NativeBackend::<f64>::new();

        // Gamma(2, 1)
        let gamma_dist = gamma(&backend, 2.0, 1.0);
        let shape = 2.0;
        let rate = 1.0_f64;
        let expected_mean = shape / rate;
        let expected_var = shape / rate.powi(2_i32);
        test_distribution_properties(&gamma_dist, expected_mean, expected_var, "Gamma(2, 1)", rng, seed);
    });
}

#[test]
fn test_bernoulli_distribution_properties() {
    with_seeds(STANDARD_TEST_SEEDS, |seed, rng| {
        let backend = NativeBackend::<f64>::new();

        // Bernoulli(0.3)
        let bernoulli_dist = bernoulli(&backend, 0.3);
        let p = 0.3;
        let expected_mean = p;
        let expected_var = p * (1.0 - p);
        test_distribution_properties(
            &bernoulli_dist,
            expected_mean,
            expected_var,
            "Bernoulli(0.3)",
            rng,
            seed,
        );
    });
}

#[test]
fn test_distribution_log_prob_consistency() {
    with_seeds(STANDARD_TEST_SEEDS, |seed, rng| {
        let backend = NativeBackend::<f64>::new();

        // Test that log_prob is consistent with sampling
        let dist = normal(&backend, 0.0, 1.0);

        // Sample and check log_prob is finite
        for _ in 0..100 {
            let sample = dist.sample(rng);
            let log_p = dist.log_prob(&sample);
            assert!(log_p.as_scalar().is_finite(), "Seed {seed}: Log prob should be finite");
            assert!(log_p.as_scalar() <= 0.0, "Seed {seed}: Log prob should be <= 0");
        }
    });
}

#[test]
fn test_distribution_deterministic_seeding() {
    let backend = NativeBackend::<f64>::new();
    let dist = normal(&backend, 0.0, 1.0);

    // Two RNGs with same seed should produce same samples
    let mut rng1 = test_rng(12345);
    let mut rng2 = test_rng(12345);

    for _ in 0..10 {
        let s1 = dist.sample(&mut rng1).as_scalar();
        let s2 = dist.sample(&mut rng2).as_scalar();
        assert_relative_eq!(s1, s2, epsilon = 1e-15);
    }
}

#[test]
fn test_sample_n_consistency() {
    with_seeds(STANDARD_TEST_SEEDS, |seed, rng| {
        let backend = NativeBackend::<f64>::new();
        let dist = uniform(&backend, 0.0, 1.0);

        // Test sample_n produces correct number of samples
        let n = 50;
        let samples = dist.sample_n(rng, n);
        assert_eq!(samples.len(), n);

        // All samples should be valid
        for sample in samples {
            let value = sample.as_scalar();
            assert!(
                (0.0..=1.0).contains(&value),
                "Seed {seed}: Sample {value} out of range [0, 1]"
            );
        }
    });
}

#[test]
fn test_edge_case_parameters() {
    with_seeds(STANDARD_TEST_SEEDS, |seed, rng| {
        let backend = NativeBackend::<f64>::new();

        // Test distributions with edge case parameters
        let small_std = normal(&backend, 0.0, 1e-10);
        let sample = small_std.sample(rng).as_scalar();
        assert!(
            (sample - 0.0).abs() < 1e-8,
            "Seed {seed}: Small std dev should produce values near mean, got {sample}"
        );

        let narrow_uniform = uniform(&backend, 1.0, 1.0 + 1e-10);
        let sample = narrow_uniform.sample(rng).as_scalar();
        assert!(
            (sample - 1.0).abs() < 1e-8,
            "Seed {seed}: Narrow uniform should produce values near min, got {sample}"
        );
    });
}

#[test]
fn test_distribution_panic_safety() {
    let backend = NativeBackend::<f64>::new();

    // These should panic with appropriate messages
    let result = std::panic::catch_unwind(|| {
        let _ = normal(&backend, 0.0, -1.0); // Negative std dev
    });
    assert!(result.is_err());

    let result = std::panic::catch_unwind(|| {
        let _ = uniform(&backend, 5.0, 2.0); // min > max
    });
    assert!(result.is_err());

    let result = std::panic::catch_unwind(|| {
        let _ = beta(&backend, 0.0, 1.0); // alpha = 0
    });
    assert!(result.is_err());

    let result = std::panic::catch_unwind(|| {
        let _ = gamma(&backend, -1.0, 1.0); // negative shape
    });
    assert!(result.is_err());
}
