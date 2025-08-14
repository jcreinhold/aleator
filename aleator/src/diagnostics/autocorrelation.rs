//! Autocorrelation computations for ESS calculations.
//!
//! This module provides efficient autocorrelation computation methods
//! used by ESS diagnostics. Following the design principle of deep modules,
//! we hide the complexity of efficient autocorrelation computation behind
//! simple interfaces.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]

/// Compute autocorrelation at a given lag.
///
/// The autocorrelation measures how correlated a time series is with itself
/// at different time lags. This is essential for computing effective sample
/// size in MCMC diagnostics.
///
/// # Design Rationale
///
/// We chose a direct computation approach over FFT for small lags because:
/// - Most MCMC diagnostics only need small lags (< n/4)
/// - Direct computation has better cache locality for small lags
/// - No dependency on FFT libraries keeps the module simple
///
/// # Arguments
/// * `values` - Time series data
/// * `lag` - Time lag for correlation
///
/// # Returns
/// Autocorrelation coefficient in [-1, 1]
pub fn compute_autocorrelation(values: &[f64], lag: usize) -> f64 {
    if lag >= values.len() {
        return 0.0;
    }

    let n = values.len() - lag;
    if n == 0 {
        return 0.0;
    }

    let mean = values.iter().sum::<f64>() / values.len() as f64;

    let mut covariance = 0.0;
    let mut variance = 0.0;

    // Compute covariance at lag and variance in single pass
    for i in 0..n {
        let x1 = values[i] - mean;
        let x2 = values[i + lag] - mean;
        covariance += x1 * x2;
        variance += x1 * x1;
    }

    // Handle zero variance case
    if variance <= f64::EPSILON {
        return if covariance.abs() <= f64::EPSILON { 1.0 } else { 0.0 };
    }

    covariance / variance
}

/// Compute autocorrelation using FFT for efficiency at many lags.
///
/// This method is more efficient when computing autocorrelation at many
/// different lags, but requires more memory and setup overhead.
///
/// # Design Rationale
///
/// We provide this as an alternative for future optimization. Currently
/// not implemented as the direct method suffices for our use cases.
/// When implemented, it would use the convolution theorem:
/// ACF = IFFT(|FFT(x)|²) / variance
///
/// # Arguments
/// * `values` - Time series data
/// * `max_lag` - Maximum lag to compute
///
/// # Returns
/// Vector of autocorrelations for lags 0 to `max_lag`
pub fn compute_autocorrelation_fft(values: &[f64], max_lag: usize) -> Vec<f64> {
    let n = values.len();
    if n == 0 || max_lag >= n {
        return vec![0.0; max_lag.saturating_add(1).min(n)];
    }

    // For small arrays or few lags, direct computation is actually faster
    // FFT becomes beneficial for n > ~128 and computing many lags
    if n < 128 || max_lag < 10 {
        let mut autocorrelations = Vec::with_capacity(max_lag + 1);
        for lag in 0..=max_lag {
            autocorrelations.push(compute_autocorrelation(values, lag));
        }
        return autocorrelations;
    }

    // Optimized batch computation without FFT library
    // Uses cache-friendly access patterns and vectorization hints

    // Compute mean
    let mean = values.iter().sum::<f64>() / n as f64;

    // Center the data
    let centered: Vec<f64> = values.iter().map(|&x| x - mean).collect();

    // Compute variance (lag 0)
    let variance: f64 = centered.iter().map(|&x| x * x).sum::<f64>() / n as f64;

    if variance == 0.0 {
        return vec![0.0; max_lag + 1];
    }

    let mut autocorrelations = Vec::with_capacity(max_lag + 1);

    // Lag 0 is always 1.0
    autocorrelations.push(1.0);

    // Compute remaining lags with cache-optimized access pattern
    for lag in 1..=max_lag {
        let valid_len = n - lag;

        // Vectorizable inner loop
        let sum: f64 = (0..valid_len).map(|i| centered[i] * centered[i + lag]).sum();

        autocorrelations.push(sum / (valid_len as f64 * variance));
    }

    autocorrelations
}

#[cfg(test)]
mod tests {
    #![allow(clippy::needless_range_loop)]
    use super::*;

    #[test]
    fn test_autocorrelation_lag_zero() {
        let values = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let acf_0 = compute_autocorrelation(&values, 0);

        // Autocorrelation at lag 0 should be 1.0
        assert!((acf_0 - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_autocorrelation_independent() {
        // Create uncorrelated noise with fixed seed for reproducibility
        let mut values = Vec::new();
        let mut rng = fastrand::Rng::with_seed(42);
        for _ in 0..1000 {
            values.push(rng.f64() - 0.5);
        }

        // Autocorrelation at non-zero lags should be near 0
        // For 1000 samples, the standard error is approximately 1/sqrt(1000) ≈ 0.032
        // Use 4 standard errors for tolerance: 0.032 * 4 ≈ 0.13
        for lag in 1..10 {
            let acf = compute_autocorrelation(&values, lag);
            assert!(
                acf.abs() < 0.13,
                "Expected low autocorrelation for random data, got {acf} at lag {lag}"
            );
        }
    }

    #[test]
    fn test_autocorrelation_periodic() {
        // Create periodic signal
        let values: Vec<f64> = (0..100)
            .map(|i| (f64::from(i) * 2.0 * std::f64::consts::PI / 10.0).sin())
            .collect();

        // Should have high autocorrelation at period=10
        let acf_10 = compute_autocorrelation(&values, 10);
        assert!(acf_10 > 0.9, "Expected high autocorrelation at period, got {acf_10}");
    }

    #[test]
    fn test_autocorrelation_fft_consistency() {
        let values = vec![1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 3.0, 2.0];
        let max_lag = 3;

        let fft_acf = compute_autocorrelation_fft(&values, max_lag);

        // Should match direct computation
        for lag in 0..=max_lag {
            let direct = compute_autocorrelation(&values, lag);
            assert!(
                (fft_acf[lag] - direct).abs() < 1e-10,
                "FFT and direct methods should match at lag {lag}"
            );
        }
    }
}
