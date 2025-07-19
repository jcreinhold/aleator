//! Safety tests for discrete distributions focusing on edge cases.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::indexing_slicing
)]

use aleator_core::backend::{ComputationBackend, NativeBackend};
use aleator_core::distributions::Distribution;
use aleator_core::distributions::discrete::{Bernoulli, Categorical};
use aleator_core::types::Probability;
use approx::assert_relative_eq;
use proptest::prelude::*;

const EPSILON: f64 = 1e-10;

#[test]
fn test_bernoulli_extreme_probabilities() {
    // Test with probability 0
    let p0 = Probability::<NativeBackend>::from_f64(0.0).unwrap();
    let bernoulli0 = Bernoulli::new(p0);

    // Should always return 0
    for _ in 0..100 {
        let sample = NativeBackend::to_f64(&bernoulli0.sample(&mut rand::rng()));
        assert!((sample - 0.0).abs() < EPSILON);
    }

    // Test with probability 1
    let p1 = Probability::<NativeBackend>::from_f64(1.0).unwrap();
    let bernoulli1 = Bernoulli::new(p1);

    // Should always return 1
    for _ in 0..100 {
        let sample = NativeBackend::to_f64(&bernoulli1.sample(&mut rand::rng()));
        assert!((sample - 1.0).abs() < EPSILON);
    }
}

#[test]
fn test_bernoulli_log_prob_edge_cases() {
    let p = Probability::<NativeBackend>::from_f64(0.7).unwrap();
    let bernoulli = Bernoulli::new(p);

    // Test log prob for non-binary values (should return negative infinity)
    let log_prob_half = bernoulli.log_prob(&NativeBackend::from_f64(0.5));
    assert!(NativeBackend::to_f64(&log_prob_half).is_infinite() && NativeBackend::to_f64(&log_prob_half) < 0.0);
}

#[test]
fn test_categorical_single_outcome() {
    // Test categorical with only one outcome
    let probs = vec![Probability::<NativeBackend>::from_f64(1.0).unwrap()];
    let cat = Categorical::new(probs).unwrap();

    // Should always return 0 (the only category)
    for _ in 0..100 {
        let sample = NativeBackend::to_f64(&cat.sample(&mut rand::rng()));
        assert_relative_eq!(sample, 0.0, epsilon = EPSILON);
    }
}

#[test]
fn test_categorical_near_zero_probabilities() {
    // Test with very small probabilities
    let p1 = Probability::<NativeBackend>::from_f64(1e-10).unwrap();
    let p2 = Probability::<NativeBackend>::from_f64(1.0 - 1e-10).unwrap();
    let probs = vec![p1, p2];

    let cat = Categorical::new(probs).unwrap();

    // Should work without panicking
    for _ in 0..10 {
        let sample = cat.sample(&mut rand::rng());
        let idx = NativeBackend::to_f64(&sample) as usize;
        assert!(idx < 2);
    }
}

#[test]
fn test_categorical_uniform_edge_cases() {
    // Test uniform distribution with many categories
    let n = 100;
    let p = 1.0 / n as f64;
    let probs: Vec<_> = (0..n)
        .map(|_| Probability::<NativeBackend>::from_f64(p).unwrap())
        .collect();

    let cat = Categorical::new(probs).unwrap();

    // Sample and check bounds
    for _ in 0..1000 {
        let sample = NativeBackend::to_f64(&cat.sample(&mut rand::rng()));
        assert!(sample >= 0.0 && sample < n as f64);
    }
}

#[test]
fn test_categorical_log_prob_bounds() {
    let probs = vec![
        Probability::<NativeBackend>::from_f64(0.2).unwrap(),
        Probability::<NativeBackend>::from_f64(0.3).unwrap(),
        Probability::<NativeBackend>::from_f64(0.5).unwrap(),
    ];
    let cat = Categorical::new(probs).unwrap();

    // Test log prob for all valid categories
    for i in 0..3 {
        let log_prob = cat.log_prob(&NativeBackend::from_f64(i as f64));
        assert!(NativeBackend::to_f64(&log_prob) <= 0.0); // Log prob should be non-positive
    }

    // Test log prob for out-of-bounds category
    let log_prob_oob = cat.log_prob(&NativeBackend::from_f64(10.0));
    assert!(NativeBackend::to_f64(&log_prob_oob).is_infinite() && NativeBackend::to_f64(&log_prob_oob) < 0.0);
}

#[test]
fn test_sample_n_safety() {
    let p = Probability::<NativeBackend>::from_f64(0.6).unwrap();
    let bernoulli = Bernoulli::new(p);

    // Test sampling 0 samples
    let samples = bernoulli.sample_n(&mut rand::rng(), 0);
    assert!(samples.is_empty());

    // Test sampling large number
    let samples = bernoulli.sample_n(&mut rand::rng(), 10000);
    assert_eq!(samples.len(), 10000);

    // Check all samples are valid
    for &sample in &samples {
        let val = NativeBackend::to_f64(&sample);
        assert!((val - 0.0).abs() < EPSILON || (val - 1.0).abs() < EPSILON);
    }
}

// Property-based tests
proptest! {
    #[test]
    fn prop_bernoulli_sample_valid(p in 0.0..=1.0) {
        let prob = Probability::<NativeBackend>::from_f64(p).unwrap();
        let bernoulli = Bernoulli::new(prob);

        for _ in 0..10 {
            let sample = NativeBackend::to_f64(&bernoulli.sample(&mut rand::rng()));
            prop_assert!((sample - 0.0).abs() < EPSILON || (sample - 1.0).abs() < EPSILON);
        }
    }

    #[test]
    fn prop_bernoulli_log_prob_valid(p in 0.0..=1.0, value in 0.0..=1.0) {
        let prob = Probability::<NativeBackend>::from_f64(p).unwrap();
        let bernoulli = Bernoulli::new(prob);

        let log_prob = bernoulli.log_prob(&NativeBackend::from_f64(value));
        let log_prob_val = NativeBackend::to_f64(&log_prob);

        prop_assert!(log_prob_val.is_finite() || (log_prob_val.is_infinite() && log_prob_val < 0.0));
        prop_assert!(log_prob_val <= 0.0 || log_prob_val.abs() < EPSILON);
    }

    #[test]
    fn prop_categorical_normalized_probs(weights in prop::collection::vec(0.1f64..10.0, 2..10)) {
        // Create probabilities that sum to 1
        let sum: f64 = weights.iter().sum();
        let probs: Vec<_> = weights.iter()
            .map(|&w| Probability::<NativeBackend>::from_f64(w / sum).unwrap())
            .collect();

        let cat = Categorical::new(probs.clone()).unwrap();

        // Sample many times
        let mut counts = vec![0usize; probs.len()];
        let n_samples = 10000;

        for _ in 0..n_samples {
            let sample = NativeBackend::to_f64(&cat.sample(&mut rand::rng()));
            let idx = sample as usize;
            prop_assert!(idx < probs.len());
            counts[idx] = counts[idx].saturating_add(1);
        }

        // Very rough check that sampling is working
        // (proper statistical test would use chi-squared)
        for count in counts {
            prop_assert!(count > 0, "Category never sampled");
        }
    }
}
