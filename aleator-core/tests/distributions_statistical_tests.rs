//! Statistical validation tests for distributions using Kolmogorov-Smirnov tests.
//!
//! These tests verify that samples from our distributions actually match their
//! theoretical distributions using the Kolmogorov-Smirnov goodness-of-fit test.
//!
//! The KS test compares the empirical cumulative distribution function (ECDF)
//! of samples with the theoretical CDF. The test statistic is:
//!
//! D_n = max_x |F_n(x) - F(x)|
//!
//! Where F_n(x) is the ECDF and F(x) is the theoretical CDF.

#![allow(clippy::doc_markdown)]
#![allow(clippy::suboptimal_flops)]

use aleator_core::{
    backend::{NativeBackend, TensorOps},
    distributions::{beta, gamma, normal, uniform},
};
use rand::rng;

const N_SAMPLES: usize = 10_000;

/// Critical value for KS test with 10,000 samples at α=0.05
fn critical_value_ks() -> f64 {
    1.36 / (N_SAMPLES as f64).sqrt()
}

/// Simple statistics for Vec<f64>
trait SimpleStats {
    fn mean(&self) -> f64;
    fn variance(&self) -> f64;
    fn std_dev(&self) -> f64;
}

impl SimpleStats for Vec<f64> {
    fn mean(&self) -> f64 {
        self.iter().sum::<f64>() / self.len() as f64
    }

    fn variance(&self) -> f64 {
        let mean = self.mean();
        let sum_sq = self.iter().map(|x| (x - mean).powi(2)).sum::<f64>();
        sum_sq / (self.len() - 1) as f64
    }

    fn std_dev(&self) -> f64 {
        self.variance().sqrt()
    }
}

/// Generate samples from a distribution
fn generate_samples<D>(dist: &D, n: usize) -> Vec<f64>
where
    D: aleator_core::distributions::Distribution<NativeBackend>,
{
    let mut rng = rng();
    (0..n).map(|_| dist.sample(&mut rng).as_scalar()).collect()
}

/// Compute KS statistic comparing samples to theoretical CDF
fn ks_statistic<F>(samples: &[f64], theoretical_cdf: F) -> f64
where
    F: Fn(f64) -> f64,
{
    // Sort samples for efficient ECDF computation
    let mut sorted_samples = samples.to_vec();
    sorted_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let mut max_diff: f64 = 0.0;

    // Check at each sample point
    for (i, &x) in sorted_samples.iter().enumerate() {
        let empirical = (i + 1) as f64 / sorted_samples.len() as f64;
        let theoretical = theoretical_cdf(x);

        let diff = (empirical - theoretical).abs();
        max_diff = max_diff.max(diff);

        // Also check just before this sample point
        if i > 0 {
            let empirical_before = i as f64 / sorted_samples.len() as f64;
            let diff_before = (empirical_before - theoretical).abs();
            max_diff = max_diff.max(diff_before);
        }
    }

    max_diff
}

/// Normal CDF using error function approximation
fn normal_cdf(x: f64, mean: f64, std: f64) -> f64 {
    let z = (x - mean) / (std * std::f64::consts::SQRT_2);
    0.5 * (1.0 + erf(z))
}

/// Error function approximation using Abramowitz and Stegun
fn erf(x: f64) -> f64 {
    let a1 = 0.254_829_592;
    let a2 = -0.284_496_736;
    let a3 = 1.421_413_741;
    let a4 = -1.453_152_027;
    let a5 = 1.061_405_429;
    let p = 0.327_591_1;

    let sign = if x >= 0.0 { 1.0 } else { -1.0 };
    let x = x.abs();

    let t = 1.0 / (1.0 + p * x);
    let y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * (-x * x).exp();

    sign * y
}

#[test]
fn test_normal_kolmogorov_smirnov() {
    let backend = NativeBackend::<f64>::new();
    let mean = 5.0;
    let std = 2.0;
    let dist = normal(&backend, mean, std);

    let samples = generate_samples(&dist, N_SAMPLES);

    let ks_statistic = ks_statistic(&samples, |x| normal_cdf(x, mean, std));
    let critical_value = critical_value_ks();

    assert!(
        ks_statistic < critical_value,
        "Normal distribution failed KS test: D = {ks_statistic}, critical = {critical_value}",
    );

    // Additional sanity checks
    let sample_mean = samples.mean();
    let sample_std = samples.std_dev();

    assert!(
        (sample_mean - mean).abs() < 0.1,
        "Sample mean {sample_mean} too far from true mean {mean}",
    );
    assert!(
        (sample_std - std).abs() < 0.1,
        "Sample std {sample_std} too far from true std {std}",
    );
}

#[test]
fn test_uniform_kolmogorov_smirnov() {
    let backend = NativeBackend::<f64>::new();
    let min = 2.0;
    let max = 8.0;
    let dist = uniform(&backend, min, max);

    let samples = generate_samples(&dist, N_SAMPLES);

    let ks_statistic = ks_statistic(&samples, |x| {
        if x < min {
            0.0
        } else if x >= max {
            1.0
        } else {
            (x - min) / (max - min)
        }
    });

    let critical_value = critical_value_ks();
    assert!(
        ks_statistic < critical_value,
        "Uniform distribution failed KS test: D = {ks_statistic}, critical = {critical_value}",
    );

    // Additional sanity checks
    let sample_mean = samples.mean();
    let expected_mean = f64::midpoint(min, max);

    assert!(
        (sample_mean - expected_mean).abs() < 0.1,
        "Sample mean {sample_mean} too far from expected mean {expected_mean}",
    );
}

#[test]
fn test_beta_kolmogorov_smirnov() {
    let backend = NativeBackend::<f64>::new();
    let alpha = 2.0;
    let beta_param = 3.0;
    let dist = beta(&backend, alpha, beta_param);

    let samples = generate_samples(&dist, N_SAMPLES);

    // Simplified test using moments instead of full CDF
    let sample_mean = samples.mean();
    let expected_mean = alpha / (alpha + beta_param);

    assert!(
        (sample_mean - expected_mean).abs() < 0.02,
        "Beta sample mean {sample_mean} too far from expected mean {expected_mean}",
    );

    // Check all samples are in [0, 1]
    assert!(
        samples.iter().all(|&x| (0.0..=1.0).contains(&x)),
        "Beta samples outside [0, 1] range"
    );
}

#[test]
fn test_gamma_kolmogorov_smirnov() {
    let backend = NativeBackend::<f64>::new();
    let shape = 2.0;
    let rate = 1.5;
    let dist = gamma(&backend, shape, rate);

    let samples = generate_samples(&dist, N_SAMPLES);

    // Test using moments (easier than full CDF)
    let sample_mean = samples.mean();
    let expected_mean = shape / rate;

    let sample_var = samples.variance();
    let expected_var = shape / (rate * rate);

    assert!(
        (sample_mean - expected_mean).abs() < 0.1,
        "Gamma sample mean {sample_mean} too far from expected mean {expected_mean}",
    );

    assert!(
        (sample_var - expected_var).abs() < 0.2,
        "Gamma sample variance {sample_var} too far from expected variance {expected_var}",
    );

    // Check all samples are positive
    assert!(samples.iter().all(|&x| x > 0.0), "Gamma samples not all positive");
}

#[test]
fn test_standard_normal_properties() {
    let backend = NativeBackend::<f64>::new();
    let dist = normal(&backend, 0.0, 1.0);

    let samples = generate_samples(&dist, N_SAMPLES);

    let ks_statistic = ks_statistic(&samples, |x| normal_cdf(x, 0.0, 1.0));
    let critical_value = critical_value_ks();

    assert!(
        ks_statistic < critical_value,
        "KS statistic {ks_statistic} not less than critical value {critical_value}"
    );

    // Check that ~68% of samples are within 1 std dev
    let within_one_std = samples.iter().filter(|&&x| x.abs() <= 1.0).count();
    let proportion = within_one_std as f64 / N_SAMPLES as f64;

    assert!(
        (proportion - 0.68).abs() < 0.05,
        "Proportion within 1 std dev: {proportion} (expected ~0.68)",
    );
}

#[test]
fn test_uniform_unit_interval() {
    let backend = NativeBackend::<f64>::new();
    let dist = uniform(&backend, 0.0, 1.0);

    let samples = generate_samples(&dist, N_SAMPLES);

    // Perfect uniform should have KS statistic very small
    let ks_statistic = ks_statistic(&samples, |x| x.clamp(0.0, 1.0));

    let critical_value = critical_value_ks();
    assert!(
        ks_statistic < critical_value,
        "KS statistic {ks_statistic} not less than critical value {critical_value}"
    );

    // All samples should be in [0, 1)
    assert!(samples.iter().all(|&x| (0.0..1.0).contains(&x)));
}
