//! Safety tests for discrete distributions focusing on edge cases.
//!
//! # Test Strategy
//! - Deterministic seeded RNGs for reproducibility
//! - Multiple seeds to catch seed-specific failures
//! - Edge case testing for boundary conditions
//! - Property-based testing with fixed seeds

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::indexing_slicing
)]

use aleator_core::backend::{NativeBackend, TensorOps};
use aleator_core::distributions::{Distribution, bernoulli, categorical};
use aleator_core::test_utils::{STANDARD_TEST_SEEDS, test_rng, with_seeds};
use approx::assert_relative_eq;
use proptest::prelude::*;

const EPSILON: f64 = 1e-10;

#[test]
fn test_bernoulli_extreme_probabilities() {
    with_seeds(STANDARD_TEST_SEEDS, |seed, rng| {
        let backend = NativeBackend::<f64>::new();

        // Test with probability 0
        let bernoulli0 = bernoulli(&backend, 0.0);

        // Should always return 0
        for _ in 0..100 {
            let sample = bernoulli0.sample(rng).as_scalar();
            assert!((sample - 0.0).abs() < EPSILON, "Seed {seed}: Expected 0, got {sample}");
        }

        // Test with probability 1
        let bernoulli1 = bernoulli(&backend, 1.0);

        // Should always return 1
        for _ in 0..100 {
            let sample = bernoulli1.sample(rng).as_scalar();
            assert!((sample - 1.0).abs() < EPSILON, "Seed {seed}: Expected 1, got {sample}");
        }
    });
}

#[test]
fn test_bernoulli_log_prob_edge_cases() {
    let backend = NativeBackend::<f64>::new();

    // Test with p=0.5 (symmetric case)
    let bernoulli = bernoulli(&backend, 0.5);

    let zero = backend.scalar(0.0);
    let one = backend.scalar(1.0);

    let log_prob_0 = bernoulli.log_prob(&zero).as_scalar();
    let log_prob_1 = bernoulli.log_prob(&one).as_scalar();

    // Both should have same log probability for symmetric case
    assert_relative_eq!(log_prob_0, log_prob_1, epsilon = EPSILON);
    assert_relative_eq!(log_prob_0, 0.5_f64.ln(), epsilon = EPSILON);
}

#[test]
fn test_bernoulli_safe_clamping() {
    let backend = NativeBackend::<f64>::new();

    // Test that invalid probabilities are clamped
    let dist_negative = bernoulli(&backend, -0.1);
    let p_negative = dist_negative.p().as_scalar();
    assert!(
        p_negative > 0.0 && p_negative < 0.001,
        "Negative probability should be clamped to small positive value"
    );

    let dist_too_large = bernoulli(&backend, 1.1);
    let p_too_large = dist_too_large.p().as_scalar();
    assert!(
        p_too_large < 1.0 && p_too_large > 0.999,
        "Probability > 1 should be clamped to value < 1"
    );

    // Test edge cases are handled
    let dist_zero = bernoulli(&backend, 0.0);
    let p_zero = dist_zero.p().as_scalar();
    assert!(p_zero > 0.0, "Probability 0 should be clamped to small positive value");

    let dist_one = bernoulli(&backend, 1.0);
    let p_one = dist_one.p().as_scalar();
    assert!(p_one < 1.0, "Probability 1 should be clamped to value < 1");
}

#[test]
fn test_categorical_uniform_distribution() {
    with_seeds(STANDARD_TEST_SEEDS, |seed, rng| {
        let backend = NativeBackend::<f64>::new();

        // Uniform distribution over 4 categories
        let probs = vec![0.25, 0.25, 0.25, 0.25];
        let cat = categorical(&backend, &probs);

        // Sample many times and check distribution
        let mut counts = [0; 4];
        let n_samples = 10000;

        for _ in 0..n_samples {
            let sample = cat.sample(rng).as_scalar() as usize;
            counts[sample] += 1;
        }

        // Each category should get approximately 25% of samples
        // Use a reasonable tolerance for multinomial sampling
        for (i, count) in counts.iter().enumerate() {
            let frequency = *count as f64 / n_samples as f64;
            assert!(
                (frequency - 0.25).abs() < 0.02,
                "Seed {seed}: Category {i} expected frequency ~0.25, got {frequency}"
            );
        }
    });
}

#[test]
fn test_categorical_single_category() {
    with_seeds(STANDARD_TEST_SEEDS, |seed, rng| {
        let backend = NativeBackend::<f64>::new();

        // All probability on first category
        let probs = vec![1.0, 0.0, 0.0];
        let cat = categorical(&backend, &probs);

        // Should always return 0
        for _ in 0..100 {
            let sample = cat.sample(rng).as_scalar() as usize;
            assert_eq!(sample, 0, "Seed {seed}: Expected category 0, got {sample}");
        }
    });
}

#[test]
fn test_categorical_log_prob() {
    let backend = NativeBackend::<f64>::new();

    let probs = vec![0.2, 0.5, 0.3];
    let cat = categorical(&backend, &probs);

    // Test log probabilities
    let indices = [backend.scalar(0.0), backend.scalar(1.0), backend.scalar(2.0)];

    let log_probs = [
        cat.log_prob(&indices[0]).as_scalar(),
        cat.log_prob(&indices[1]).as_scalar(),
        cat.log_prob(&indices[2]).as_scalar(),
    ];

    assert_relative_eq!(log_probs[0], 0.2_f64.ln(), epsilon = EPSILON);
    assert_relative_eq!(log_probs[1], 0.5_f64.ln(), epsilon = EPSILON);
    assert_relative_eq!(log_probs[2], 0.3_f64.ln(), epsilon = EPSILON);
}

#[test]
#[should_panic(expected = "Probabilities must be non-negative")]
fn test_categorical_negative_probability() {
    let backend = NativeBackend::<f64>::new();
    let probs = vec![0.5, -0.1, 0.6];
    let _ = categorical(&backend, &probs);
}

#[test]
#[should_panic(expected = "Probabilities must sum to 1")]
fn test_categorical_probabilities_not_normalized() {
    let backend = NativeBackend::<f64>::new();
    let probs = vec![0.2, 0.3, 0.4]; // Sum = 0.9
    let _ = categorical(&backend, &probs);
}

#[test]
#[should_panic(expected = "Probabilities cannot be empty")]
fn test_categorical_empty_probabilities() {
    let backend = NativeBackend::<f64>::new();
    let probs = vec![];
    let _ = categorical(&backend, &probs);
}

// Property-based tests with fixed seed configuration
proptest! {
    #![proptest_config(ProptestConfig::with_cases(100))]

    #[test]
    fn prop_bernoulli_samples_in_range(p in 0.0..=1.0) {
        let backend = NativeBackend::<f64>::new();
        let dist = bernoulli(&backend, p);
        let mut rng = test_rng(42);

        for _ in 0..10 {
            let sample = dist.sample(&mut rng).as_scalar();
            assert!((sample - 0.0).abs() < 1e-10 || (sample - 1.0).abs() < 1e-10,
                    "Sample {sample} not in {{0, 1}} for p={p}");
        }
    }

    #[test]
    fn prop_bernoulli_log_prob_valid(p in 0.01f64..0.99f64) {
        let backend = NativeBackend::<f64>::new();
        let dist = bernoulli(&backend, p);

        let zero = backend.scalar(0.0);
        let one = backend.scalar(1.0);

        let log_prob_0 = dist.log_prob(&zero).as_scalar();
        let log_prob_1 = dist.log_prob(&one).as_scalar();

        // Log probabilities should be negative (or zero)
        assert!(log_prob_0 <= 0.0, "log_prob(0) = {log_prob_0} should be <= 0 for p={p}");
        assert!(log_prob_1 <= 0.0, "log_prob(1) = {log_prob_1} should be <= 0 for p={p}");

        // Check they match expected values
        assert_relative_eq!(log_prob_0, (1.0f64 - p).ln(), epsilon = 1e-10);
        assert_relative_eq!(log_prob_1, p.ln(), epsilon = 1e-10);
    }

    #[test]
    fn prop_categorical_samples_valid(n in 2usize..10usize) {
        let backend = NativeBackend::<f64>::new();

        // Generate uniform probabilities
        let p = 1.0 / n as f64;
        let probs: Vec<f64> = vec![p; n];

        let dist = categorical(&backend, &probs);
        let mut rng = test_rng(42);

        for _ in 0..20 {
            let sample = dist.sample(&mut rng).as_scalar() as usize;
            assert!(sample < n, "Sample {sample} out of range for {n} categories");
        }
    }
}
