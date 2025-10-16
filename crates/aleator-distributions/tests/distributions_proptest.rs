//! Property-based tests for probability distributions.
//!
//! # Test Strategy
//! - Fixed proptest configuration for reproducibility
//! - Deterministic RNGs within property tests
//! - Mathematical properties and invariants testing

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_distributions::test_utils::test_rng;
use aleator_distributions::{Distribution, bernoulli, beta, gamma, normal, uniform};
use approx::assert_relative_eq;
use proptest::prelude::*;

// Strategies for distribution parameters
fn positive_finite() -> impl Strategy<Value = f64> {
    prop_oneof![0.01..100.0, 0.1..10.0, 1.0..5.0,]
}

fn probability() -> impl Strategy<Value = f64> {
    0.01..0.99
}

fn finite_range() -> impl Strategy<Value = (f64, f64)> {
    (-100.0..100.0f64).prop_flat_map(|min| (Just(min), min + 0.1..min + 100.0))
}

// Configure proptest for reproducible tests
// The seed can be set via PROPTEST_RNG_SEED environment variable or will be deterministic
// based on the test location (source_file + test_name)
proptest! {
    #![proptest_config(ProptestConfig {
        cases: 100,
        source_file: Some("distributions_proptest"),
        .. ProptestConfig::default()
    })]
    #[test]
    fn test_normal_properties(mean in -1000.0..1000.0f64, std in positive_finite()) {
        let dist = normal(mean, std);

        // Property: log_prob is highest at the mean
        let log_p_mean = dist.log_prob(mean);
        let log_p_shifted = dist.log_prob(mean + std);

        assert!(
            log_p_mean > log_p_shifted,
            "Normal distribution should have maximum density at mean"
        );

        // Property: log_prob is symmetric around mean
        let delta = std * 2.0;
        let log_p_plus = dist.log_prob(mean + delta);
        let log_p_minus = dist.log_prob(mean - delta);

        assert_relative_eq!(
            log_p_plus,
            log_p_minus,
            epsilon = 1e-10
        );

        // Property: Total probability integrates to 1 (sanity check with samples)
        // Use a fixed seed for deterministic sampling within the test
        let mut rng = test_rng(42);
        let samples: Vec<f64> = (0..1000)
            .map(|_| dist.sample(&mut rng))
            .collect();

        // Check that samples are finite
        assert!(samples.iter().all(|&x| x.is_finite()));

        // Rough check that mean is close to expected
        #[allow(clippy::cast_precision_loss)]
        let sample_mean = samples.iter().sum::<f64>() / samples.len() as f64;
        #[allow(clippy::cast_precision_loss)]
        let sample_size_sqrt = (samples.len() as f64).sqrt();
        assert!((sample_mean - mean).abs() < 5.0 * std / sample_size_sqrt);
    }

    #[test]
    fn test_uniform_properties((min, max) in finite_range()) {
        let dist = uniform(min, max);

        // Property: log_prob is constant inside range
        let mid = f64::midpoint(min, max);
        let quarter = min + (max - min) / 4.0;

        let log_p_mid = dist.log_prob(mid);
        let log_p_quarter = dist.log_prob(quarter);

        assert_relative_eq!(
            log_p_mid,
            log_p_quarter,
            epsilon = 1e-10
        );

        // Property: log_prob is -∞ outside range
        let outside_low = dist.log_prob(min - 1.0);
        let outside_high = dist.log_prob(max + 1.0);

        assert!(outside_low.is_infinite() && outside_low < 0.0);
        assert!(outside_high.is_infinite() && outside_high < 0.0);

        // Property: All samples are within range
        let mut rng = test_rng(42);
        for _ in 0..100 {
            let sample = dist.sample(&mut rng);
            assert!(sample >= min && sample < max,
                "Sample {sample} outside range [{min}, {max})");
        }
    }

    #[test]
    fn test_beta_properties(alpha in positive_finite(), beta_param in positive_finite()) {
        let dist = beta(alpha, beta_param);

        // Property: All samples in [0, 1]
        let mut rng = test_rng(42);
        for _ in 0..100 {
            let sample = dist.sample(&mut rng);
            assert!((0.0..=1.0).contains(&sample),
                "Beta sample {sample} outside [0, 1]");
        }

        // Property: log_prob is finite for values in (0, 1)
        for x in [0.1, 0.5, 0.9] {
            let log_p = dist.log_prob(x);
            assert!(log_p.is_finite());
        }

        // Property: Mode location for α > 1, β > 1
        if alpha > 1.0 && beta_param > 1.0 {
            let mode = (alpha - 1.0) / (alpha + beta_param - 2.0);
            let log_p_mode = dist.log_prob(mode);
            let log_p_shifted = dist.log_prob((mode + 0.5).min(0.99));

            assert!(log_p_mode >= log_p_shifted,
                "Beta should have maximum at mode");
        }
    }

    #[test]
    fn test_gamma_properties(shape in positive_finite(), rate in positive_finite()) {
        let dist = gamma(shape, rate);

        // Property: All samples are positive
        let mut rng = test_rng(42);
        for _ in 0..100 {
            let sample = dist.sample(&mut rng);
            assert!(sample > 0.0, "Gamma sample must be positive");
        }

        // Property: log_prob is -∞ for non-positive values
        assert!(dist.log_prob(0.0).is_infinite() && dist.log_prob(0.0) < 0.0);
        assert!(dist.log_prob(-1.0).is_infinite() && dist.log_prob(-1.0) < 0.0);

        // Property: Mean approximation with samples
        let samples: Vec<f64> = (0..1000)
            .map(|_| dist.sample(&mut rng))
            .collect();

        #[allow(clippy::cast_precision_loss)]
        let sample_mean = samples.iter().sum::<f64>() / samples.len() as f64;
        let expected_mean = shape / rate;

        // Gamma can have high variance, so be lenient
        let tolerance = 5.0 * (shape / (rate * rate)).sqrt() / (1000_f64).sqrt();
        assert!((sample_mean - expected_mean).abs() < tolerance,
            "Sample mean {sample_mean} too far from expected {expected_mean}");
    }

    #[test]
    fn test_bernoulli_properties(p in probability()) {
        let dist = bernoulli(p);

        // Property: Only produces 0.0 or 1.0
        let mut rng = test_rng(42);
        for _ in 0..100 {
            let sample = dist.sample(&mut rng);
            assert!((sample - 0.0).abs() < f64::EPSILON || (sample - 1.0).abs() < f64::EPSILON,
                "Bernoulli should only produce 0 or 1");
        }

        // Property: log_prob values
        let log_p_1 = dist.log_prob(1.0);
        let log_p_0 = dist.log_prob(0.0);

        assert_relative_eq!(log_p_1, p.ln(), epsilon = 1e-10);
        assert_relative_eq!(log_p_0, (1.0 - p).ln(), epsilon = 1e-10);

        // Property: Frequency approximates p
        let samples: Vec<f64> = (0..1000)
            .map(|_| dist.sample(&mut rng))
            .collect();

        #[allow(clippy::cast_precision_loss)]
        let freq = samples.iter().sum::<f64>() / samples.len() as f64;
        let expected_se = ((p * (1.0 - p)) / 1000.0).sqrt();

        assert!((freq - p).abs() < 4.0 * expected_se,
            "Frequency {freq} too far from p = {p}");
    }

    #[test]
    fn test_log_prob_consistency(
        mean in -10.0..10.0f64,
        std in positive_finite(),
        x in -100.0..100.0f64
    ) {
        let normal_dist = normal(mean, std);

        // Property: exp(log_prob) is non-negative
        let log_p = normal_dist.log_prob(x);
        if log_p.is_finite() {
            assert!(log_p.exp() >= 0.0);
        }

        // Property: log_prob decreases as we move away from mean
        let dist_from_mean = (x - mean).abs();
        if dist_from_mean > 0.0 {
            let closer_x = (x - mean).mul_add(0.5, mean);
            let log_p_closer = normal_dist.log_prob(closer_x);
            assert!(log_p_closer >= log_p);
        }
    }

    #[test]
    fn test_distribution_edge_cases(
        shape in positive_finite(),
        rate in positive_finite()
    ) {
        // Test with extreme values
        let normal_dist = normal(0.0, 1e-10);
        let mut rng = test_rng(42);
        let x = normal_dist.sample(&mut rng);
        let log_p = normal_dist.log_prob(x);

        // Should still produce valid results
        assert!(x.is_finite());
        assert!(log_p.is_finite() || (log_p.is_infinite() && log_p < 0.0));

        // Gamma with tiny shape
        let gamma_dist = gamma(shape, rate);
        let positive_x = shape / rate; // Use mean as test point
        let log_p_gamma = gamma_dist.log_prob(positive_x);
        assert!(log_p_gamma.is_finite() || (log_p_gamma.is_infinite() && log_p_gamma < 0.0));
    }

    #[test]
    fn test_numerical_stability(tiny in 1e-10..1e-5f64, huge in 1e5..1e10f64) {
        // Test that distributions handle extreme parameters gracefully
        {
            let dist = normal(0.0, tiny);
            let log_p = dist.log_prob(0.0);
            assert!(log_p.is_finite() || log_p == f64::INFINITY);
        }

        {
            let dist = normal(huge, 1.0);
            let log_p = dist.log_prob(huge);
            assert!(log_p.is_finite());
        }
    }
}
