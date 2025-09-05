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

use aleator_distributions::bernoulli;
use aleator_distributions::test_utils::{STANDARD_TEST_SEEDS, test_rng, with_seeds};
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

// Property-based test for Bernoulli distribution
proptest! {
    #[test]
    fn test_bernoulli_normalized(
        prob in 0.0_f64..1.0_f64,
    ) {
        let mut rng = test_rng(12345);
        let bernoulli = bernoulli(prob);

        let mut count_1s = 0;
        let n_samples = 10000;

        for _ in 0..n_samples {
            let sample = bernoulli.sample(&mut rng) as usize;
            prop_assert!(sample <= 1, "Bernoulli sample must be 0 or 1");
            count_1s += sample;
        }

        let empirical_prob = count_1s as f64 / f64::from(n_samples);

        // Should be close to the true probability
        prop_assert!(
            (empirical_prob - prob).abs() < 0.05,
            "Empirical probability {} should be close to true probability {}",
            empirical_prob, prob
        );
    }
}
