//! Tests for the `HalfCauchy` distribution.
//!
//! This test suite verifies the mathematical correctness and numerical stability
//! of the `HalfCauchy` distribution implementation.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_distributions::{half_cauchy, sampling::new_rng_seeded};
use approx::assert_relative_eq;

/// Test basic `HalfCauchy` creation
#[test]
fn test_half_cauchy_creation() {
    let _hc = half_cauchy(2.0);
    // Test passes if creation doesn't panic
}

/// Test that `HalfCauchy` can be created with any parameters (no validation at construction)
#[test]
fn test_half_cauchy_invalid_scale() {
    let _hc = half_cauchy(0.0); // Doesn't panic at construction
    // Validation happens during sampling/log_prob evaluation
}

#[test]
fn test_half_cauchy_negative_scale() {
    let _hc = half_cauchy(-1.0); // Doesn't panic at construction  
    // Validation happens during sampling/log_prob evaluation
}

/// Test `HalfCauchy` median through empirical sampling
#[test]
fn test_half_cauchy_median() {
    let hc = half_cauchy(3.0);
    let mut rng = new_rng_seeded(42);

    let n = 10000;
    let mut samples = Vec::with_capacity(n);
    for _ in 0..n {
        samples.push(hc.sample(&mut rng));
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let empirical_median = samples[n / 2];
    // Median should be approximately equal to scale parameter
    assert_relative_eq!(empirical_median, 3.0, epsilon = 0.2);
}

/// Test `HalfCauchy` mode through log probability
#[test]
fn test_half_cauchy_mode() {
    let hc = half_cauchy(2.0);

    // Mode is at x=0, so log_prob(0) should be higher than other values
    let log_prob_at_zero = hc.log_prob(0.0);
    let log_prob_at_one = hc.log_prob(1.0);
    let log_prob_at_two = hc.log_prob(2.0);

    assert!(log_prob_at_zero > log_prob_at_one);
    assert!(log_prob_at_one > log_prob_at_two);
}

/// Test that mean and variance don't exist for `HalfCauchy` (theoretical property)
#[test]
fn test_half_cauchy_mean_variance() {
    let _hc = half_cauchy(1.0);
    // This test is purely conceptual - HalfCauchy has undefined mean and variance
    // The distribution is well-defined but heavy-tailed
    // Test passes if creation doesn't panic
}

/// Test `HalfCauchy` sampling produces positive values
#[test]
fn test_half_cauchy_sampling_positive() {
    let hc = half_cauchy(1.0);
    let mut rng = new_rng_seeded(42);

    for _ in 0..1000 {
        let sample = hc.sample(&mut rng);
        assert!(sample >= 0.0, "HalfCauchy samples must be non-negative");
        assert!(sample.is_finite(), "HalfCauchy samples must be finite");
    }
}

/// Test `HalfCauchy` log probability calculation
#[test]
fn test_half_cauchy_log_prob() {
    let hc = half_cauchy(2.0);

    // Test at mode (should have highest probability)
    let log_prob_at_mode = hc.log_prob(0.0);
    assert!(log_prob_at_mode.is_finite());

    // Test that log prob decreases away from mode
    let log_prob_1 = hc.log_prob(1.0);
    let log_prob_4 = hc.log_prob(4.0);
    assert!(log_prob_at_mode > log_prob_1);
    assert!(log_prob_1 > log_prob_4);

    // Test boundary conditions
    assert_relative_eq!(hc.log_prob(-1.0), f64::NEG_INFINITY);
    assert_relative_eq!(hc.log_prob(-0.001), f64::NEG_INFINITY);

    // Test specific value using the PDF formula
    // PDF: f(x; γ) = (2/π) * (γ/(γ² + x²))
    // log PDF: log(2/π) + log(γ) - log(γ² + x²)
    let x: f64 = 2.0;
    let scale: f64 = 2.0;
    const LOG_2_OVER_PI: f64 = -0.451_582_705_289_454_8;
    let expected_log_prob = LOG_2_OVER_PI + scale.ln() - scale.mul_add(scale, x * x).ln();

    assert_relative_eq!(hc.log_prob(x), expected_log_prob, epsilon = 1e-10);
}

/// Test sampling distribution properties via empirical estimates
#[test]
fn test_half_cauchy_empirical_properties() {
    let scale = 1.0;
    let hc = half_cauchy(scale);
    let mut rng = new_rng_seeded(12345);

    let n = 100_000;
    let mut samples = Vec::with_capacity(n);

    for _ in 0..n {
        samples.push(hc.sample(&mut rng));
    }

    // Sort samples to compute quantiles
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());

    // Check median (should be close to scale parameter)
    let empirical_median = samples[n / 2];
    assert_relative_eq!(empirical_median, scale, epsilon = 0.05);

    // Check that samples follow the expected distribution
    // Count how many samples are below the scale parameter
    let below_scale = samples.iter().filter(|&&x| x < scale).count();
    let proportion_below = below_scale as f64 / n as f64;

    // Theoretical proportion: P(X < γ) = 0.5 for HalfCauchy(γ)
    assert_relative_eq!(proportion_below, 0.5, epsilon = 0.01);

    // Check heavy tail property - should have more extreme values than normal
    let above_5_scale = samples.iter().filter(|&&x| x > 5.0 * scale).count();
    let tail_proportion = above_5_scale as f64 / n as f64;

    // For HalfCauchy(1), P(X > 5) ≈ 0.127
    // This is much heavier than a half-normal would be
    assert!(tail_proportion > 0.10, "HalfCauchy should have heavy tails");
}

/// Test numerical stability for extreme parameter values
#[test]
fn test_half_cauchy_numerical_stability() {
    // Very small scale
    let hc_small = half_cauchy(1e-10);
    let mut rng = new_rng_seeded(42);
    for _ in 0..100 {
        let sample = hc_small.sample(&mut rng);
        assert!(sample >= 0.0 && sample.is_finite());
    }

    // Very large scale
    let hc_large = half_cauchy(1e10);
    for _ in 0..100 {
        let sample = hc_large.sample(&mut rng);
        assert!(sample >= 0.0 && sample.is_finite());
    }

    // Test log prob stability
    let hc = half_cauchy(1.0);

    // Very small values
    let log_prob_small = hc.log_prob(1e-300);
    assert!(log_prob_small.is_finite());

    // Very large values
    let log_prob_large = hc.log_prob(1e300);
    assert!(log_prob_large.is_finite() || log_prob_large == f64::NEG_INFINITY);
}

/// Test the inverse transform sampling method
#[test]
fn test_half_cauchy_inverse_transform() {
    let scale = 2.0;
    let hc = half_cauchy(scale);
    let mut rng = new_rng_seeded(123);

    // The sampling uses: scale * tan(π/2 * u) where u ~ Uniform(0,1)
    // This should produce the correct distribution

    let n = 10000;
    let mut count_below_median = 0;

    for _ in 0..n {
        let sample = hc.sample(&mut rng);
        if sample < scale {
            count_below_median += 1;
        }
    }

    // Should be approximately 50% below the median (which equals the scale)
    let proportion = f64::from(count_below_median) / f64::from(n);
    assert_relative_eq!(proportion, 0.5, epsilon = 0.02);
}

/// Test that `type_name` returns correct metadata
#[test]
fn test_half_cauchy_type_name() {
    let hc = half_cauchy(3.7);
    assert_eq!(hc.type_name(), "HalfCauchy");
}

/// Test comparison with standard Cauchy (folded at zero)
#[test]
fn test_half_cauchy_relationship_to_cauchy() {
    // Half-Cauchy(γ) is |X| where X ~ Cauchy(0, γ)
    // This means the PDF is twice the Cauchy PDF for positive values

    let scale = 1.5;
    let hc = half_cauchy(scale);

    // Test that log prob at 0 matches expected value
    // PDF at 0: (2/π) * (1/γ)
    // log PDF at 0: log(2/π) - log(γ)
    const LOG_2_OVER_PI: f64 = -0.451_582_705_289_454_8;
    let expected_at_zero = LOG_2_OVER_PI - scale.ln();

    assert_relative_eq!(hc.log_prob(0.0), expected_at_zero, epsilon = 1e-10);
}
