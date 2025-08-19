//! Shared test utilities for NUTS validation tests.
//!
//! This module provides common statistical functions, test utilities, and mathematical
//! tools used across multiple NUTS test suites to eliminate code duplication.

#![allow(
    dead_code,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::float_cmp,
    clippy::cast_lossless,
    clippy::suboptimal_flops,
    clippy::missing_panics_doc,
    clippy::uninlined_format_args,
    clippy::unreadable_literal
)]

/// Statistical testing utilities for validating NUTS sampling results.
pub struct StatisticalTest;

impl StatisticalTest {
    /// Compute sample mean.
    pub fn mean(samples: &[f64]) -> f64 {
        samples.iter().sum::<f64>() / samples.len() as f64
    }

    /// Compute sample variance (with Bessel's correction).
    pub fn variance(samples: &[f64]) -> f64 {
        let mean = Self::mean(samples);
        let sum_sq_diff: f64 = samples.iter().map(|x| (x - mean).powi(2)).sum();
        sum_sq_diff / (samples.len() - 1) as f64
    }

    /// Compute effective sample size using autocorrelation.
    pub fn effective_sample_size(samples: &[f64]) -> f64 {
        let n = samples.len();
        if n < 4 {
            return n as f64;
        }

        let mean = Self::mean(samples);
        let variance = Self::variance(samples);

        if variance <= 0.0 {
            return n as f64;
        }

        // Compute autocorrelation function
        let max_lag = (n / 4).min(200);
        let mut autocorr = Vec::new();

        for lag in 0..max_lag {
            let mut sum = 0.0;
            let mut count = 0;

            for i in 0..(n - lag) {
                sum += (samples[i] - mean) * (samples[i + lag] - mean);
                count += 1;
            }

            if count > 0 {
                autocorr.push(sum / (f64::from(count) * variance));
            } else {
                break;
            }
        }

        // Find first negative autocorrelation
        let mut tau_int = 1.0;
        for (i, &rho) in autocorr.iter().enumerate().skip(1) {
            if rho <= 0.0 {
                break;
            }
            tau_int += 2.0 * rho;

            // Stop when autocorrelation becomes unreliable
            if i as f64 >= 6.0 * tau_int {
                break;
            }
        }

        n as f64 / (2.0 * tau_int)
    }

    /// Z-test for mean convergence (requires known true mean and variance).
    pub fn z_test_mean(samples: &[f64], true_mean: f64, true_variance: f64) -> (f64, f64) {
        let sample_mean = Self::mean(samples);
        let n = samples.len() as f64;
        let standard_error = (true_variance / n).sqrt();
        let z_score = (sample_mean - true_mean) / standard_error;
        let p_value = 2.0 * (1.0 - Self::standard_normal_cdf(z_score.abs()));
        (z_score, p_value)
    }

    /// Standard normal CDF approximation.
    pub fn standard_normal_cdf(x: f64) -> f64 {
        0.5 * (1.0 + Self::erf(x / 2.0_f64.sqrt()))
    }

    /// Error function approximation.
    pub fn erf(x: f64) -> f64 {
        let a1: f64 = 0.254_829_592;
        let a2: f64 = -0.284_496_736;
        let a3: f64 = 1.421_413_741;
        let a4: f64 = -1.453_152_027;
        let a5: f64 = 1.061_405_429;
        let p: f64 = 0.327_591_1;

        let sign: f64 = if x < 0.0 { -1.0 } else { 1.0 };
        let x = x.abs();
        let t = 1.0 / p.mul_add(x, 1.0);
        let y = (a5.mul_add(t, a4).mul_add(t, a3).mul_add(t, a2).mul_add(t, a1) * t).mul_add(-(-x * x).exp(), 1.0);
        sign * y
    }

    /// Kolmogorov-Smirnov test statistic for normal distribution.
    pub fn ks_test_normal(samples: &[f64], mean: f64, variance: f64) -> f64 {
        let mut sorted_samples = samples.to_vec();
        sorted_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());

        let n = samples.len() as f64;
        let std_dev = variance.sqrt();

        let mut max_diff: f64 = 0.0;
        for (i, &x) in sorted_samples.iter().enumerate() {
            let empirical_cdf = (i + 1) as f64 / n;
            let theoretical_cdf = Self::standard_normal_cdf((x - mean) / std_dev);
            let diff = (empirical_cdf - theoretical_cdf).abs();
            max_diff = max_diff.max(diff);
        }

        max_diff
    }
}

/// Beta-Binomial conjugate model utilities.
pub struct BetaBinomialUtils;

impl BetaBinomialUtils {
    /// Compute analytical posterior parameters for Beta-Binomial conjugate model.
    ///
    /// Given:
    /// - Prior: θ ~ Beta(α, β)
    /// - Likelihood: X ~ Binomial(n, θ)
    ///
    /// Returns: (`α_posterior`, `β_posterior`) where θ|X ~ Beta(α + X, β + n - X)
    pub fn posterior_params(alpha_prior: f64, beta_prior: f64, successes: i32, trials: i32) -> (f64, f64) {
        let alpha_post = alpha_prior + f64::from(successes);
        let beta_post = beta_prior + f64::from(trials - successes);
        (alpha_post, beta_post)
    }

    /// Compute analytical posterior mean.
    pub fn posterior_mean(alpha_prior: f64, beta_prior: f64, successes: i32, trials: i32) -> f64 {
        let (alpha_post, beta_post) = Self::posterior_params(alpha_prior, beta_prior, successes, trials);
        alpha_post / (alpha_post + beta_post)
    }

    /// Compute analytical posterior variance.
    pub fn posterior_variance(alpha_prior: f64, beta_prior: f64, successes: i32, trials: i32) -> f64 {
        let (alpha_post, beta_post) = Self::posterior_params(alpha_prior, beta_prior, successes, trials);
        (alpha_post * beta_post) / ((alpha_post + beta_post).powi(2) * (alpha_post + beta_post + 1.0))
    }
}

/// Normal-Normal conjugate model utilities.
pub struct NormalConjugateUtils;

impl NormalConjugateUtils {
    /// Compute analytical posterior parameters for Normal-Normal conjugate model.
    ///
    /// Given:
    /// - Prior: μ ~ N(μ₀, σ₀²)
    /// - Likelihood: X₁, ..., Xₙ ~ N(μ, σ²) with known σ²
    ///
    /// Returns: (μₙ, σₙ²) where μ|X ~ N(μₙ, σₙ²)
    pub fn posterior_params(mu_0: f64, sigma_0: f64, sigma: f64, observations: &[f64]) -> (f64, f64) {
        let n = observations.len() as f64;
        let x_bar = observations.iter().sum::<f64>() / n;

        let sigma_n_sq = (sigma.powi(2) * sigma_0.powi(2)) / sigma.mul_add(sigma, n * sigma_0.powi(2));
        let mu_n = sigma.powi(2).mul_add(mu_0, n * sigma_0.powi(2) * x_bar) / sigma.mul_add(sigma, n * sigma_0.powi(2));

        (mu_n, sigma_n_sq)
    }
}

/// Simple utility functions for basic statistics.
pub fn mean(samples: &[f64]) -> f64 {
    StatisticalTest::mean(samples)
}

pub fn variance(samples: &[f64]) -> f64 {
    StatisticalTest::variance(samples)
}

pub fn effective_sample_size(samples: &[f64]) -> f64 {
    StatisticalTest::effective_sample_size(samples)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_basic_statistics() {
        let samples = vec![1.0, 2.0, 3.0, 4.0, 5.0];

        assert_relative_eq!(mean(&samples), 3.0, epsilon = 1e-10);
        assert_relative_eq!(variance(&samples), 2.5, epsilon = 1e-10);
    }

    #[test]
    fn test_beta_binomial_utils() {
        let (alpha_post, beta_post) = BetaBinomialUtils::posterior_params(2.0, 3.0, 7, 10);
        assert_relative_eq!(alpha_post, 9.0, epsilon = 1e-10);
        assert_relative_eq!(beta_post, 6.0, epsilon = 1e-10);

        let mean = BetaBinomialUtils::posterior_mean(2.0, 3.0, 7, 10);
        assert_relative_eq!(mean, 9.0 / 15.0, epsilon = 1e-10);
    }

    #[test]
    fn test_normal_conjugate_utils() {
        let observations = vec![1.0, 2.0, 3.0];
        let (mu_n, sigma_n_sq) = NormalConjugateUtils::posterior_params(0.0, 2.0, 1.0, &observations);

        // Expected: μₙ = (1²×0 + 3×4×2)/(1² + 3×4) = 24/13 ≈ 1.846
        // Expected: σₙ² = (1²×4)/(1² + 3×4) = 4/13 ≈ 0.308
        assert_relative_eq!(mu_n, 24.0 / 13.0, epsilon = 1e-10);
        assert_relative_eq!(sigma_n_sq, 4.0 / 13.0, epsilon = 1e-10);
    }
}
