//! Tests for the `InverseGamma` distribution.
//!
//! This test suite verifies the mathematical correctness and numerical stability
//! of the `InverseGamma` distribution implementation.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_distributions::{inverse_gamma, sampling::new_rng_seeded};
use approx::assert_relative_eq;

/// Test basic `InverseGamma` creation
#[test]
fn test_inverse_gamma_creation() {
    let _ig = inverse_gamma(2.0, 3.0);
    // Test passes if creation doesn't panic
}

/// Test that `InverseGamma` panics with invalid parameters
#[test]
#[should_panic(expected = "Invalid InverseGamma distribution parameters")]
fn test_inverse_gamma_invalid_shape() {
    let _ = inverse_gamma(0.0, 1.0);
}

#[test]
#[should_panic(expected = "Invalid InverseGamma distribution parameters")]
fn test_inverse_gamma_invalid_rate() {
    let _ = inverse_gamma(1.0, -1.0);
}

/// Test `InverseGamma` sampling produces positive values
#[test]
fn test_inverse_gamma_sampling_positive() {
    let ig = inverse_gamma(2.0, 1.0);
    let mut rng = new_rng_seeded(42);

    for _ in 0..1000 {
        let sample = ig.sample(&mut rng);
        assert!(sample > 0.0, "InverseGamma samples must be positive");
        assert!(sample.is_finite(), "InverseGamma samples must be finite");
    }
}

/// Test `InverseGamma` log probability calculation
#[test]
fn test_inverse_gamma_log_prob() {
    let ig = inverse_gamma(2.0, 3.0);

    // Test valid positive values
    let log_prob_1 = ig.log_prob(1.0);
    assert!(log_prob_1.is_finite());

    let log_prob_2 = ig.log_prob(2.0);
    assert!(log_prob_2.is_finite());

    // Test boundary conditions
    assert_relative_eq!(ig.log_prob(0.0), f64::NEG_INFINITY);
    assert_relative_eq!(ig.log_prob(-1.0), f64::NEG_INFINITY);
}

/// Test `InverseGamma` type name
#[test]
fn test_inverse_gamma_type_name() {
    let ig = inverse_gamma(2.5, 3.7);
    assert_eq!(ig.type_name(), "InverseGamma");
}

/// Test sampling distribution properties via empirical estimates
#[test]
fn test_inverse_gamma_empirical_properties() {
    let shape = 3.0; // shape > 2 so variance exists
    let rate = 2.0;
    let ig = inverse_gamma(shape, rate);
    let mut rng = new_rng_seeded(12345);

    let n = 10000;
    let mut samples = Vec::with_capacity(n);

    for _ in 0..n {
        samples.push(ig.sample(&mut rng));
    }

    // All samples should be positive
    for &sample in &samples {
        assert!(sample > 0.0);
        assert!(sample.is_finite());
    }

    // Compute empirical mean
    let empirical_mean = samples.iter().sum::<f64>() / n as f64;

    // Theoretical mean for InverseGamma(α, β) is β/(α-1) when α > 1
    let theoretical_mean = rate / (shape - 1.0); // 2.0 / (3.0 - 1.0) = 1.0
    assert_relative_eq!(empirical_mean, theoretical_mean, epsilon = 0.1);
}

/// Test numerical stability for extreme parameter values
#[test]
fn test_inverse_gamma_numerical_stability() {
    // Very small shape
    let ig_small_shape = inverse_gamma(0.1, 1.0);
    let mut rng = new_rng_seeded(42);
    for _ in 0..100 {
        let sample = ig_small_shape.sample(&mut rng);
        assert!(sample > 0.0 && sample.is_finite());
    }

    // Very large parameters
    let ig_large = inverse_gamma(100.0, 200.0);
    for _ in 0..100 {
        let sample = ig_large.sample(&mut rng);
        assert!(sample > 0.0 && sample.is_finite());
    }

    // Test log prob stability
    let ig = inverse_gamma(2.0, 1.0);

    // Very small values
    let log_prob_small = ig.log_prob(1e-300);
    assert!(log_prob_small.is_finite() || log_prob_small == f64::NEG_INFINITY);

    // Very large values
    let log_prob_large = ig.log_prob(1e300);
    assert!(log_prob_large.is_finite() || log_prob_large == f64::NEG_INFINITY);
}

/// Test that log probability is highest at mode
#[test]
fn test_inverse_gamma_mode_property() {
    let shape = 3.0;
    let rate = 4.0;
    let ig = inverse_gamma(shape, rate);

    // Mode of InverseGamma(α, β) is β/(α+1)
    let theoretical_mode = rate / (shape + 1.0); // 4.0 / (3.0 + 1.0) = 1.0

    let log_prob_at_mode = ig.log_prob(theoretical_mode);
    let log_prob_left = ig.log_prob(theoretical_mode * 0.8);
    let log_prob_right = ig.log_prob(theoretical_mode * 1.2);

    // Log probability should be highest at the mode
    assert!(log_prob_at_mode > log_prob_left);
    assert!(log_prob_at_mode > log_prob_right);
}
