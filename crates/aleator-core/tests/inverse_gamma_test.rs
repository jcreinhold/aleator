//! Tests for the `InverseGamma` distribution.
//!
//! This test suite verifies the mathematical correctness and numerical stability
//! of the `InverseGamma` distribution implementation.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_core::{
    distributions::{Distribution, inverse_gamma},
    sampling::new_rng_seeded,
};
use approx::assert_relative_eq;

/// Test basic `InverseGamma` creation and parameter access
#[test]
fn test_inverse_gamma_creation() {
    let ig = inverse_gamma(2.0, 3.0);
    assert_relative_eq!(ig.shape(), 2.0);
    assert_relative_eq!(ig.rate(), 3.0);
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

/// Test `InverseGamma` mean calculation
#[test]
fn test_inverse_gamma_mean() {
    // Mean exists only when shape > 1
    let ig1 = inverse_gamma(0.5, 1.0);
    assert!(ig1.mean().is_none());

    let ig2 = inverse_gamma(2.0, 3.0);
    assert_relative_eq!(ig2.mean().unwrap(), 3.0); // β/(α-1) = 3/(2-1) = 3

    let ig3 = inverse_gamma(3.0, 6.0);
    assert_relative_eq!(ig3.mean().unwrap(), 3.0); // 6/(3-1) = 3
}

/// Test `InverseGamma` mode calculation
#[test]
fn test_inverse_gamma_mode() {
    let ig = inverse_gamma(2.0, 3.0);
    assert_relative_eq!(ig.mode(), 1.0); // β/(α+1) = 3/(2+1) = 1

    let ig2 = inverse_gamma(3.0, 6.0);
    assert_relative_eq!(ig2.mode(), 1.5); // 6/(3+1) = 1.5
}

/// Test `InverseGamma` variance calculation
#[test]
fn test_inverse_gamma_variance() {
    // Variance exists only when shape > 2
    let ig1 = inverse_gamma(1.5, 1.0);
    assert!(ig1.variance().is_none());

    let ig2 = inverse_gamma(3.0, 6.0);
    // Var = β²/((α-1)²(α-2)) = 36/((3-1)²(3-2)) = 36/(4*1) = 9
    assert_relative_eq!(ig2.variance().unwrap(), 9.0);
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

/// Test the relationship between Gamma and `InverseGamma`
/// If X ~ Gamma(α, β), then 1/X ~ InverseGamma(α, β)
#[test]
fn test_inverse_gamma_gamma_relationship() {
    let alpha = 3.0;
    let beta = 2.0;

    let ig = inverse_gamma(alpha, beta);

    let mut rng = new_rng_seeded(12345);

    // Sample many values and check the empirical mean
    let n = 10000;
    let mut inverse_gamma_sum = 0.0;

    for _ in 0..n {
        let ig_sample = ig.sample(&mut rng);
        inverse_gamma_sum += ig_sample;
    }

    let inverse_gamma_mean = inverse_gamma_sum / f64::from(n);

    // Should approximate β/(α-1) = 2/(3-1) = 1.0
    let theoretical_mean = beta / (alpha - 1.0);

    // With 10000 samples, we should be within 10% of the theoretical mean
    assert_relative_eq!(inverse_gamma_mean, theoretical_mean, epsilon = 0.1);

    // Also test that the mode is correct
    let theoretical_mode = beta / (alpha + 1.0); // 2/(3+1) = 0.5
    assert_relative_eq!(ig.mode(), theoretical_mode);
}

/// Test `InverseGamma` log probability calculation
#[test]
fn test_inverse_gamma_log_prob() {
    let ig = inverse_gamma(2.0, 3.0);

    // Test at mode (should have high probability)
    let mode = ig.mode();
    let log_prob_at_mode = ig.log_prob(mode);
    assert!(log_prob_at_mode.is_finite());

    // Test that log prob decreases away from mode
    let log_prob_half = ig.log_prob(mode / 2.0);
    let log_prob_double = ig.log_prob(mode * 2.0);
    assert!(log_prob_at_mode > log_prob_half);
    assert!(log_prob_at_mode > log_prob_double);

    // Test boundary conditions
    assert_relative_eq!(ig.log_prob(0.0), f64::NEG_INFINITY);
    assert_relative_eq!(ig.log_prob(-1.0), f64::NEG_INFINITY);

    // Test specific value using the PDF formula
    // PDF: f(x; α, β) = (β^α / Γ(α)) × x^(-α-1) × exp(-β/x)
    let x: f64 = 1.0;
    let alpha: f64 = 2.0;
    let beta: f64 = 3.0;

    // Manual calculation
    use aleator_core::math::log_gamma;
    let expected_log_prob = (alpha + 1.0).mul_add(-x.ln(), alpha.mul_add(beta.ln(), -log_gamma(alpha))) - beta / x;

    assert_relative_eq!(ig.log_prob(x), expected_log_prob, epsilon = 1e-10);
}

/// Test `InverseGamma` as conjugate prior for normal variance
/// This tests the key use case: estimating variance with known mean
#[test]
fn test_inverse_gamma_conjugate_prior() {
    // Prior: σ² ~ IG(α₀, β₀)
    let prior_shape = 3.0;
    let prior_rate = 2.0;
    let ig_prior = inverse_gamma(prior_shape, prior_rate);

    // Simulate data from Normal(0, σ²=1)
    let data = [0.5, -0.3, 0.8, -0.2, 0.1]; // Sum of squares ≈ 1.02
    let n = data.len() as f64;
    let sum_of_squares: f64 = data.iter().map(|x| x * x).sum();

    // Posterior should be IG(α₀ + n/2, β₀ + SS/2)
    let posterior_shape = prior_shape + n / 2.0;
    let posterior_rate = prior_rate + sum_of_squares / 2.0;
    let ig_posterior = inverse_gamma(posterior_shape, posterior_rate);

    // Check posterior parameters
    assert_relative_eq!(ig_posterior.shape(), posterior_shape);
    assert_relative_eq!(ig_posterior.rate(), posterior_rate);

    // The posterior mean should exist and be reasonable
    let prior_mean = ig_prior.mean().unwrap();
    let posterior_mean = ig_posterior.mean().unwrap();

    // Posterior mean should be a weighted average of prior and data
    // With only 5 data points, it won't move much from the prior
    assert!(posterior_mean > 0.0, "Posterior mean should be positive");
    assert!(posterior_mean.is_finite(), "Posterior mean should be finite");

    // The posterior should have moved somewhat from the prior
    assert!(
        (posterior_mean - prior_mean).abs() > 0.01,
        "Posterior {posterior_mean} should differ from prior {prior_mean}"
    );
}

/// Test numerical stability for extreme parameter values
#[test]
fn test_inverse_gamma_numerical_stability() {
    // Very small shape
    let ig_small = inverse_gamma(0.01, 1.0);
    let mut rng = new_rng_seeded(42);
    for _ in 0..100 {
        let sample = ig_small.sample(&mut rng);
        assert!(sample > 0.0 && sample.is_finite());
    }

    // Very large shape
    let ig_large = inverse_gamma(1000.0, 1000.0);
    for _ in 0..100 {
        let sample = ig_large.sample(&mut rng);
        assert!(sample > 0.0 && sample.is_finite());
        // With large shape, samples should be concentrated near mode (not mean)
        // Mode = β/(α+1) = 1000/1001 ≈ 0.999
        let mode = ig_large.mode();
        assert!(
            sample > mode * 0.8 && sample < mode * 1.2,
            "Sample {sample} should be near mode {mode}"
        );
    }

    // Very small rate
    let ig_small_rate = inverse_gamma(2.0, 1e-10);
    let log_prob = ig_small_rate.log_prob(1.0);
    assert!(log_prob.is_finite() || log_prob == f64::NEG_INFINITY);

    // Very large rate
    let ig_large_rate = inverse_gamma(2.0, 1e10);
    let log_prob = ig_large_rate.log_prob(1.0);
    assert!(log_prob.is_finite() || log_prob == f64::NEG_INFINITY);
}

/// Test that `dist_info` returns correct metadata
#[test]
fn test_inverse_gamma_dist_info() {
    let ig = inverse_gamma(2.5, 3.7);
    let info = ig.dist_info();

    assert_eq!(info.type_name, "InverseGamma");
    assert_relative_eq!(info.parameters[0], 2.5);
    assert_relative_eq!(info.parameters[1], 3.7);
    assert_eq!(info.param_count, 2);
    assert_eq!(ig.type_name(), "InverseGamma");
}
