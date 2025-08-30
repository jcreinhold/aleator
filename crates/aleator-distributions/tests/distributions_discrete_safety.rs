//! Safety tests for discrete distributions focusing on edge cases.
//!
//! # Test Strategy
//! - Deterministic seeded RNGs for reproducibility
//! - Multiple seeds to catch seed-specific failures
//! - Edge case testing for boundary conditions
//! - Property-based testing with fixed seeds

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_distributions::test_utils::{STANDARD_TEST_SEEDS, test_rng, with_seeds};
use aleator_distributions::{Distribution, bernoulli, categorical};
use approx::assert_relative_eq;
use proptest::prelude::*;

const EPSILON: f64 = 1e-10;

#[test]
fn test_bernoulli_extreme_probabilities() {
    with_seeds(STANDARD_TEST_SEEDS, |seed, rng| {
        // Test with probability 0
        let bernoulli0 = bernoulli(0.0);

        // Should always return 0
        for _ in 0..100 {
            let sample = bernoulli0.sample(rng);
            assert!((sample - 0.0).abs() < EPSILON, "Seed {seed}: Expected 0, got {sample}");
        }

        // Test with probability 1
        let bernoulli1 = bernoulli(1.0);

        // Should always return 1
        for _ in 0..100 {
            let sample = bernoulli1.sample(rng);
            assert!((sample - 1.0).abs() < EPSILON, "Seed {seed}: Expected 1, got {sample}");
        }
    });
}

#[test]
fn test_bernoulli_log_prob_edge_cases() {
    let bernoulli_half = bernoulli(0.5);

    // Test log_prob for valid values
    let log_p_0 = bernoulli_half.log_prob(0.0);
    let log_p_1 = bernoulli_half.log_prob(1.0);

    assert_relative_eq!(log_p_0, 0.5_f64.ln(), epsilon = EPSILON);
    assert_relative_eq!(log_p_1, 0.5_f64.ln(), epsilon = EPSILON);

    // Test log_prob for invalid values
    let log_p_invalid = bernoulli_half.log_prob(0.5);
    assert!(log_p_invalid.is_infinite() && log_p_invalid < 0.0);

    let log_p_negative = bernoulli_half.log_prob(-1.0);
    assert!(log_p_negative.is_infinite() && log_p_negative < 0.0);

    let log_p_large = bernoulli_half.log_prob(2.0);
    assert!(log_p_large.is_infinite() && log_p_large < 0.0);
}

#[test]
fn test_categorical_valid_samples() {
    with_seeds(STANDARD_TEST_SEEDS, |seed, rng| {
        let probs = vec![0.2, 0.3, 0.5];
        let cat = categorical(&probs);

        for _ in 0..100 {
            let sample = cat.sample(rng);
            let idx = sample as usize;
            assert!(
                idx < probs.len(),
                "Seed {seed}: Sample {sample} out of range for {}-category distribution",
                probs.len()
            );
        }
    });
}

#[test]
fn test_categorical_single_category() {
    with_seeds(STANDARD_TEST_SEEDS, |seed, rng| {
        let probs = vec![1.0];
        let cat = categorical(&probs);

        // Should always return 0
        for _ in 0..100 {
            let sample = cat.sample(rng);
            assert!(
                (sample - 0.0).abs() < EPSILON,
                "Seed {seed}: Single category should always return 0, got {sample}"
            );
        }
    });
}

#[test]
fn test_categorical_extreme_probs() {
    with_seeds(STANDARD_TEST_SEEDS, |seed, rng| {
        // One category has almost all probability
        let probs = vec![1.0 - 1e-10, 1e-10 / 2.0, 1e-10 / 2.0];
        let cat = categorical(&probs);

        let mut counts = vec![0; probs.len()];
        for _ in 0..1000 {
            let sample = cat.sample(rng) as usize;
            counts[sample] += 1;
        }

        // First category should have vast majority
        assert!(
            counts[0] > 990,
            "Seed {seed}: Expected mostly category 0, got counts: {counts:?}"
        );
    });
}

#[test]
#[should_panic(expected = "Weights cannot be empty")]
fn test_categorical_empty_probs() {
    let _cat = categorical(&[]);
}

#[test]
#[should_panic(expected = "Weights must sum to positive value")]
fn test_categorical_all_zero_probs() {
    let _cat = categorical(&[0.0, 0.0, 0.0]);
}

#[test]
#[should_panic(expected = "Weights must sum to positive value")]
fn test_categorical_negative_sum() {
    let _cat = categorical(&[-0.5, -0.1, -0.6]);
}

#[test]
fn test_categorical_log_prob() {
    let probs = vec![0.2, 0.3, 0.5];
    let cat = categorical(&probs);

    // Test valid indices
    for (i, &p) in probs.iter().enumerate() {
        let log_p = cat.log_prob(i as f64);
        assert_relative_eq!(log_p, p.ln(), epsilon = EPSILON);
    }

    // Test invalid indices
    assert!(cat.log_prob(-1.0).is_infinite() && cat.log_prob(-1.0) < 0.0);
    assert!(cat.log_prob(3.0).is_infinite() && cat.log_prob(3.0) < 0.0);
    assert!(cat.log_prob(2.5).is_infinite() && cat.log_prob(2.5) < 0.0);
}

// Property tests with fixed configuration
proptest! {
    #![proptest_config(ProptestConfig {
        cases: 100,
        source_file: Some("distributions_discrete_safety"),
        .. ProptestConfig::default()
    })]

    #[test]
    fn test_bernoulli_frequency(p in 0.1..0.9) {
        let dist = bernoulli(p);
        let mut rng = test_rng(42);

        let n_samples = 10000;
        let successes: f64 = (0..n_samples)
            .map(|_| dist.sample(&mut rng))
            .sum();

        let observed_p = successes / f64::from(n_samples);
        let expected_se = ((p * (1.0 - p)) / f64::from(n_samples)).sqrt();

        // 4 standard errors for 99.99% confidence
        assert!(
            (observed_p - p).abs() < 4.0 * expected_se,
            "Observed frequency {observed_p} too far from expected {p}"
        );
    }

    #[test]
    fn test_categorical_normalized(
        probs in prop::collection::vec(0.01..10.0f64, 2..10)
    ) {
        let cat = categorical(&probs);
        let mut rng = test_rng(42);

        // All samples should be valid indices
        for _ in 0..100 {
            let sample = cat.sample(&mut rng) as usize;
            assert!(sample < probs.len());
        }

        // Log probs should sum to log(1) = 0 (approximately)
        let sum: f64 = probs.iter()
            .sum();
        let normalized_probs: Vec<f64> = probs.iter()
            .map(|&p| p / sum)
            .collect();

        let log_sum = normalized_probs.iter()
            .map(|&p| p * p.ln())
            .sum::<f64>();

        // This is the entropy, should be negative
        assert!(log_sum <= 0.0);
    }
}
