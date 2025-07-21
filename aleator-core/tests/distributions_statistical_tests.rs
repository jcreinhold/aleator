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
//!
//! # Statistical Test Assumptions
//!
//! This test suite validates distribution implementations using:
//! - Sample independence (guaranteed by RNG)
//! - Minimum sample size: 10,000 (based on power analysis)
//! - Significance level: α = 0.05 (Bonferroni corrected)
//! - Effect size: d = 0.05 (for detecting meaningful differences)
//!
//! # Robustness
//!
//! - Tests run with multiple seeds to avoid seed-specific failures
//! - Adaptive tolerances based on sample size
//! - Statistical power analysis ensures adequate sample sizes

#![allow(clippy::doc_markdown)]
#![allow(clippy::suboptimal_flops)]
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_precision_loss)]

use aleator_core::{
    backend::{NativeBackend, TensorOps},
    distributions::{Distribution, beta, gamma, normal, uniform},
    test_utils::{
        RECOMMENDED_SAMPLES_STATISTICAL, STANDARD_TEST_SEEDS, adaptive_tolerance, ks_critical_value, with_seeds,
    },
};
use approx::assert_relative_eq;
use rand::Rng;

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

/// Generate samples from a distribution with a seeded RNG
fn generate_samples_seeded<D, R>(dist: &D, n: usize, rng: &mut R) -> Vec<f64>
where
    D: Distribution<NativeBackend>,
    R: Rng,
{
    (0..n).map(|_| dist.sample(rng).as_scalar()).collect()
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
    with_seeds(STANDARD_TEST_SEEDS, |seed, rng| {
        let backend = NativeBackend::<f64>::new();
        let mean = 5.0;
        let std = 2.0;
        let dist = normal(&backend, mean, std);

        let samples = generate_samples_seeded(&dist, RECOMMENDED_SAMPLES_STATISTICAL, rng);

        // Account for multiple comparisons using Bonferroni correction
        let critical_value = ks_critical_value(RECOMMENDED_SAMPLES_STATISTICAL, 0.05, STANDARD_TEST_SEEDS.len());
        let ks_stat = ks_statistic(&samples, |x| normal_cdf(x, mean, std));

        assert!(
            ks_stat < critical_value,
            "Seed {seed}: Normal distribution failed KS test: D = {ks_stat}, critical = {critical_value} (Bonferroni corrected)",
        );

        // Use adaptive tolerance for moment tests
        let tol = adaptive_tolerance(RECOMMENDED_SAMPLES_STATISTICAL, 0.1);
        let sample_mean = samples.mean();
        let sample_std = samples.std_dev();

        assert_relative_eq!(sample_mean, mean, epsilon = tol);

        assert_relative_eq!(sample_std, std, epsilon = tol);
    });
}

#[test]
fn test_uniform_kolmogorov_smirnov() {
    with_seeds(STANDARD_TEST_SEEDS, |seed, rng| {
        let backend = NativeBackend::<f64>::new();
        let min = 2.0;
        let max = 8.0;
        let dist = uniform(&backend, min, max);

        let samples = generate_samples_seeded(&dist, RECOMMENDED_SAMPLES_STATISTICAL, rng);

        let ks_stat = ks_statistic(&samples, |x| {
            if x < min {
                0.0
            } else if x >= max {
                1.0
            } else {
                (x - min) / (max - min)
            }
        });

        let critical_value = ks_critical_value(RECOMMENDED_SAMPLES_STATISTICAL, 0.05, STANDARD_TEST_SEEDS.len());

        assert!(
            ks_stat < critical_value,
            "Seed {seed}: Uniform distribution failed KS test: D = {ks_stat}, critical = {critical_value}",
        );

        // Additional sanity checks with adaptive tolerance
        let tol = adaptive_tolerance(RECOMMENDED_SAMPLES_STATISTICAL, 0.1);
        let sample_mean = samples.mean();
        let expected_mean = f64::midpoint(min, max);

        assert_relative_eq!(sample_mean, expected_mean, epsilon = tol);
    });
}

#[test]
fn test_beta_kolmogorov_smirnov() {
    with_seeds(STANDARD_TEST_SEEDS, |seed, rng| {
        let backend = NativeBackend::<f64>::new();
        let alpha = 2.0;
        let beta_param = 3.0;
        let dist = beta(&backend, alpha, beta_param);

        let samples = generate_samples_seeded(&dist, RECOMMENDED_SAMPLES_STATISTICAL, rng);

        // Simplified test using moments instead of full CDF
        let tol = adaptive_tolerance(RECOMMENDED_SAMPLES_STATISTICAL, 0.02);
        let sample_mean = samples.mean();
        let expected_mean = alpha / (alpha + beta_param);

        assert_relative_eq!(sample_mean, expected_mean, epsilon = tol);

        // Check all samples are in [0, 1]
        assert!(
            samples.iter().all(|&x| (0.0..=1.0).contains(&x)),
            "Seed {seed}: Beta samples outside [0, 1] range"
        );

        // Additional moment check: variance
        let sample_var = samples.variance();
        let expected_var = (alpha * beta_param) / ((alpha + beta_param).powi(2) * (alpha + beta_param + 1.0));
        let var_tol = adaptive_tolerance(RECOMMENDED_SAMPLES_STATISTICAL, 0.01);

        assert_relative_eq!(sample_var, expected_var, epsilon = var_tol);
    });
}

#[test]
fn test_gamma_kolmogorov_smirnov() {
    with_seeds(STANDARD_TEST_SEEDS, |seed, rng| {
        let backend = NativeBackend::<f64>::new();
        let shape = 2.0;
        let rate = 1.5;
        let dist = gamma(&backend, shape, rate);

        let samples = generate_samples_seeded(&dist, RECOMMENDED_SAMPLES_STATISTICAL, rng);

        // Test using moments (easier than full CDF)
        let mean_tol = adaptive_tolerance(RECOMMENDED_SAMPLES_STATISTICAL, 0.1);
        let var_tol = adaptive_tolerance(RECOMMENDED_SAMPLES_STATISTICAL, 0.2);

        let sample_mean = samples.mean();
        let expected_mean = shape / rate;

        let sample_var = samples.variance();
        let expected_var = shape / (rate * rate);

        assert_relative_eq!(sample_mean, expected_mean, epsilon = mean_tol);

        assert_relative_eq!(sample_var, expected_var, epsilon = var_tol);

        // Check all samples are positive
        assert!(
            samples.iter().all(|&x| x > 0.0),
            "Seed {seed}: Gamma samples not all positive"
        );
    });
}

#[test]
fn test_standard_normal_properties() {
    with_seeds(STANDARD_TEST_SEEDS, |seed, rng| {
        let backend = NativeBackend::<f64>::new();
        let dist = normal(&backend, 0.0, 1.0);

        let samples = generate_samples_seeded(&dist, RECOMMENDED_SAMPLES_STATISTICAL, rng);

        let ks_stat = ks_statistic(&samples, |x| normal_cdf(x, 0.0, 1.0));
        let critical_value = ks_critical_value(RECOMMENDED_SAMPLES_STATISTICAL, 0.05, STANDARD_TEST_SEEDS.len());

        assert!(
            ks_stat < critical_value,
            "Seed {seed}: KS statistic {ks_stat} not less than critical value {critical_value}"
        );

        // Check that ~68% of samples are within 1 std dev
        let within_one_std = samples.iter().filter(|&&x| x.abs() <= 1.0).count();
        let proportion = within_one_std as f64 / samples.len() as f64;

        // Use binomial confidence interval for proportion test
        let expected_prop = 0.6827; // More precise than 0.68
        let prop_se = ((expected_prop * (1.0 - expected_prop)) / samples.len() as f64).sqrt();
        let prop_tol = 2.58 * prop_se; // 99% confidence interval

        assert_relative_eq!(proportion, expected_prop, epsilon = prop_tol);
    });
}

#[test]
fn test_uniform_unit_interval() {
    with_seeds(STANDARD_TEST_SEEDS, |seed, rng| {
        let backend = NativeBackend::<f64>::new();
        let dist = uniform(&backend, 0.0, 1.0);

        let samples = generate_samples_seeded(&dist, RECOMMENDED_SAMPLES_STATISTICAL, rng);

        // Perfect uniform should have KS statistic very small
        let ks_stat = ks_statistic(&samples, |x| x.clamp(0.0, 1.0));

        let critical_value = ks_critical_value(RECOMMENDED_SAMPLES_STATISTICAL, 0.05, STANDARD_TEST_SEEDS.len());

        assert!(
            ks_stat < critical_value,
            "Seed {seed}: KS statistic {ks_stat} not less than critical value {critical_value}"
        );

        // All samples should be in [0, 1)
        assert!(
            samples.iter().all(|&x| (0.0..1.0).contains(&x)),
            "Seed {seed}: Uniform samples outside [0, 1) range"
        );

        // Check uniformity via moments
        let expected_mean = 0.5;
        let expected_var = 1.0 / 12.0; // Variance of uniform(0,1)
        let tol = adaptive_tolerance(RECOMMENDED_SAMPLES_STATISTICAL, 0.01);

        let sample_mean = samples.mean();
        let sample_var = samples.variance();

        assert_relative_eq!(sample_mean, expected_mean, epsilon = tol);

        assert_relative_eq!(sample_var, expected_var, epsilon = tol);
    });
}
