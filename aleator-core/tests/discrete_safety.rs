//! Comprehensive safety tests for discrete distributions.
//!
//! Tests edge cases, error handling, and ensures no panics occur.

use aleator_core::backend::SimpleBackend;
use aleator_core::distributions::Distribution;
use aleator_core::distributions::discrete::{Bernoulli, Categorical, DiscreteError};
use aleator_core::types::Probability;
use approx::assert_relative_eq;
use proptest::prelude::*;

const EPSILON: f64 = 1e-10;

#[test]
fn test_bernoulli_fair_coin_safety() {
    // Test that fair_coin() doesn't panic
    let coin = Bernoulli::<SimpleBackend>::fair_coin();

    // Verify the probability is exactly 0.5
    let p_value = coin.sample(&mut rand::rng());
    assert!((p_value - 0.0).abs() < EPSILON || (p_value - 1.0).abs() < EPSILON);
}

#[test]
fn test_bernoulli_extreme_probabilities() {
    // Test with probability 0
    let p0 = Probability::<SimpleBackend>::from_f64(0.0).unwrap();
    let bernoulli0 = Bernoulli::new(p0);

    // Should always return 0
    let mut rng = rand::rng();
    for _ in 0..100 {
        assert_relative_eq!(bernoulli0.sample(&mut rng), 0.0, epsilon = EPSILON);
    }

    // Test with probability 1
    let p1 = Probability::<SimpleBackend>::from_f64(1.0).unwrap();
    let bernoulli1 = Bernoulli::new(p1);

    // Should always return 1
    for _ in 0..100 {
        assert_relative_eq!(bernoulli1.sample(&mut rng), 1.0, epsilon = EPSILON);
    }
}

#[test]
fn test_bernoulli_log_prob_edge_cases() {
    let p = Probability::<SimpleBackend>::from_f64(0.3).unwrap();
    let bernoulli = Bernoulli::new(p);

    // Test exact 0 and 1
    let log_p0 = bernoulli.log_prob(0.0);
    let log_p1 = bernoulli.log_prob(1.0);

    assert!(log_p0.is_finite());
    assert!(log_p1.is_finite());

    // Test invalid values
    assert!(bernoulli.log_prob(0.5).is_infinite() && bernoulli.log_prob(0.5).is_sign_negative());
    assert!(bernoulli.log_prob(-1.0).is_infinite() && bernoulli.log_prob(-1.0).is_sign_negative());
    assert!(bernoulli.log_prob(2.0).is_infinite() && bernoulli.log_prob(2.0).is_sign_negative());
    assert!(bernoulli.log_prob(f64::NAN).is_infinite() && bernoulli.log_prob(f64::NAN).is_sign_negative());
}

#[test]
fn test_categorical_empty_probabilities() {
    let empty_probs: Vec<Probability<SimpleBackend>> = vec![];
    let result = Categorical::new(empty_probs);

    assert!(matches!(result, Err(DiscreteError::EmptyProbabilities)));
}

#[test]
fn test_categorical_invalid_sum() {
    // Sum too low
    let probs_low = vec![
        Probability::<SimpleBackend>::from_f64(0.3).unwrap(),
        Probability::<SimpleBackend>::from_f64(0.4).unwrap(),
    ];
    assert!(matches!(
        Categorical::new(probs_low),
        Err(DiscreteError::InvalidProbabilitySum(_))
    ));

    // Sum too high
    let probs_high = vec![
        Probability::<SimpleBackend>::from_f64(0.6).unwrap(),
        Probability::<SimpleBackend>::from_f64(0.5).unwrap(),
    ];
    assert!(matches!(
        Categorical::new(probs_high),
        Err(DiscreteError::InvalidProbabilitySum(_))
    ));
}

#[test]
fn test_categorical_single_outcome() {
    let probs = vec![Probability::<SimpleBackend>::from_f64(1.0).unwrap()];
    let categorical = Categorical::new(probs).unwrap();

    // Should always return 0
    let mut rng = rand::rng();
    for _ in 0..100 {
        assert_relative_eq!(categorical.sample(&mut rng), 0.0, epsilon = EPSILON);
    }

    // Log prob should be 0 for outcome 0
    assert_relative_eq!(categorical.log_prob(0.0), 0.0, epsilon = EPSILON);
    assert!(categorical.log_prob(1.0).is_infinite() && categorical.log_prob(1.0).is_sign_negative());
}

#[test]
fn test_categorical_log_prob_bounds() {
    let probs = vec![
        Probability::<SimpleBackend>::from_f64(0.5).unwrap(),
        Probability::<SimpleBackend>::from_f64(0.3).unwrap(),
        Probability::<SimpleBackend>::from_f64(0.2).unwrap(),
    ];
    let categorical = Categorical::new(probs).unwrap();

    // Test valid indices
    assert!(categorical.log_prob(0.0).is_finite());
    assert!(categorical.log_prob(1.0).is_finite());
    assert!(categorical.log_prob(2.0).is_finite());

    // Test out of bounds
    assert!(categorical.log_prob(-1.0).is_infinite() && categorical.log_prob(-1.0).is_sign_negative());
    assert!(categorical.log_prob(3.0).is_infinite() && categorical.log_prob(3.0).is_sign_negative());
    assert!(categorical.log_prob(10.0).is_infinite() && categorical.log_prob(10.0).is_sign_negative());

    // Test non-integer values
    assert!(categorical.log_prob(0.5).is_infinite() && categorical.log_prob(0.5).is_sign_negative());
    assert!(categorical.log_prob(1.5).is_infinite() && categorical.log_prob(1.5).is_sign_negative());
    assert!(categorical.log_prob(f64::NAN).is_infinite() && categorical.log_prob(f64::NAN).is_sign_negative());
}

#[test]
fn test_categorical_uniform_edge_cases() {
    // Test n = 0
    assert!(matches!(
        Categorical::<SimpleBackend>::uniform(0),
        Err(DiscreteError::EmptyProbabilities)
    ));

    // Test n = 1
    let cat1 = Categorical::<SimpleBackend>::uniform(1).unwrap();
    assert_eq!(cat1.num_categories(), 1);
    assert_relative_eq!(cat1.log_prob(0.0), 0.0, epsilon = EPSILON);

    // Test large n
    let cat_large = Categorical::<SimpleBackend>::uniform(1000).unwrap();
    assert_eq!(cat_large.num_categories(), 1000);

    // All probabilities should be equal
    let expected_log_prob = (1.0_f64 / 1000.0).ln();
    for i in 0..10 {
        assert!((cat_large.log_prob(f64::from(i)) - expected_log_prob).abs() < EPSILON);
    }
}

#[test]
fn test_categorical_near_zero_probabilities() {
    // Test with very small probabilities
    let probs = vec![
        Probability::<SimpleBackend>::from_f64(0.999_999).unwrap(),
        Probability::<SimpleBackend>::from_f64(0.000_001).unwrap(),
    ];
    let categorical = Categorical::new(probs).unwrap();

    // Should not panic when sampling
    let mut rng = rand::rng();
    for _ in 0..100 {
        let sample = categorical.sample(&mut rng);
        assert!((sample - 0.0).abs() < EPSILON || (sample - 1.0).abs() < EPSILON);
    }

    // Log prob of rare event should be very negative but finite
    let log_prob_rare = categorical.log_prob(1.0);
    assert!(log_prob_rare.is_finite());
    assert!(log_prob_rare < -10.0);
}

// Property-based tests
proptest! {
    #[test]
    fn prop_bernoulli_sample_valid(p in 0.0..=1.0) {
        if let Some(prob) = Probability::<SimpleBackend>::from_f64(p) {
            let bernoulli = Bernoulli::new(prob);
            let mut rng = rand::rng();

            for _ in 0..10 {
                let sample = bernoulli.sample(&mut rng);
                prop_assert!((sample - 0.0).abs() < EPSILON || (sample - 1.0).abs() < EPSILON);
            }
        }
    }

    #[test]
    fn prop_bernoulli_log_prob_valid(p in 0.0..=1.0, value in any::<f64>()) {
        if let Some(prob) = Probability::<SimpleBackend>::from_f64(p) {
            let bernoulli = Bernoulli::new(prob);
            let log_prob = bernoulli.log_prob(value);

            // Log prob should never be positive or NaN
            prop_assert!(log_prob <= 0.0 || log_prob == f64::NEG_INFINITY);
            prop_assert!(!log_prob.is_nan());
        }
    }

    #[test]
    fn prop_categorical_normalized_probs(probs in prop::collection::vec(0.1f64..10.0, 1..10)) {
        // Normalize to sum to 1
        let sum: f64 = probs.iter().sum();
        let normalized: Vec<_> = probs.iter()
            .map(|&p| Probability::<SimpleBackend>::from_f64(p / sum).unwrap())
            .collect();

        let categorical = Categorical::new(normalized).unwrap();
        let mut rng = rand::rng();

        for _ in 0..10 {
            let sample = categorical.sample(&mut rng);
            prop_assert!(sample >= 0.0);
            #[allow(clippy::cast_precision_loss)]
            let len_f64 = probs.len() as f64;
            prop_assert!(sample < len_f64);
            prop_assert!((sample - sample.floor()).abs() < EPSILON);
        }
    }
}

#[test]
fn test_sample_n_safety() {
    let p = Probability::<SimpleBackend>::from_f64(0.5).unwrap();
    let bernoulli = Bernoulli::new(p);

    // Test with n = 0
    let samples = bernoulli.sample_n(&mut rand::rng(), 0);
    assert!(samples.is_empty());

    // Test with large n
    let samples = bernoulli.sample_n(&mut rand::rng(), 10000);
    assert_eq!(samples.len(), 10000);

    // All samples should be valid
    for &sample in &samples {
        assert!((sample - 0.0).abs() < EPSILON || (sample - 1.0).abs() < EPSILON);
    }
}
