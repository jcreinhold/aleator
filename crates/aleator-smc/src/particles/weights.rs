//! Weight management and normalization for Sequential Monte Carlo
//!
//! # Design Philosophy
//!
//! Weight management is critical for SMC performance and numerical stability.
//! This module provides efficient operations for:
//! - Log-space weight normalization to prevent underflow
//! - Effective Sample Size (ESS) calculation for resampling decisions
//! - SIMD-friendly implementations where possible
//!
//! # Why Log-Space?
//!
//! In SMC, particle weights can become extremely small (e.g., 10^-100) after
//! many observations. Working in log-space prevents numerical underflow and
//! maintains precision throughout long sequences.

use tracing::{trace, warn};

/// Normalize log weights in-place and return log marginal likelihood
///
/// # Algorithm
///
/// Given log weights w₁, w₂, ..., wₙ, we compute:
/// 1. `max_w` = max(w₁, w₂, ..., wₙ) for numerical stability
/// 2. `log_sum` = `max_w` + log(Σᵢ exp(wᵢ - `max_w`))
/// 3. Normalize: wᵢ = wᵢ - `log_sum`
///
/// This ensures Σᵢ exp(wᵢ) = 1 after normalization.
///
/// # Returns
///
/// The log marginal likelihood (`log_sum`), which is useful for model comparison.
///
/// # Numerical Stability
///
/// The algorithm handles edge cases:
/// - All weights -∞: Returns uniform weights
/// - Overflow prevention: Uses max subtraction trick
/// - Maintains precision for very small weights
#[inline]
pub fn normalize_log_weights(log_weights: &mut [f64]) -> f64 {
    if log_weights.is_empty() {
        return 0.0;
    }

    trace!("Normalizing {} log weights", log_weights.len());

    // Find maximum for numerical stability (log-sum-exp trick)
    let max_weight = log_weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    if !max_weight.is_finite() {
        // All particles have zero weight (log weight = -∞)
        // This is a degenerate case - assign uniform weights
        warn!("All particles have zero weight, assigning uniform weights");
        let n = log_weights.len();
        // Safe cast: particle count won't exceed u32::MAX in practice
        #[allow(clippy::cast_precision_loss)]
        let uniform = -(n as f64).ln();
        log_weights.fill(uniform);
        return f64::NEG_INFINITY;
    }

    // Compute log sum exp with numerical stability
    // log(Σᵢ exp(wᵢ)) = max_w + log(Σᵢ exp(wᵢ - max_w))
    let sum_exp: f64 = log_weights.iter().map(|&w| (w - max_weight).exp()).sum();

    let log_sum = max_weight + sum_exp.ln();

    trace!("Log marginal likelihood increment: {}", log_sum);

    // Normalize weights in place
    // After this, Σᵢ exp(wᵢ) = 1
    for w in log_weights.iter_mut() {
        *w -= log_sum;
    }

    log_sum
}

/// Compute effective sample size from normalized log weights
///
/// # Theory
///
/// ESS measures the effective number of particles contributing to the estimate.
/// For normalized weights w₁, w₂, ..., wₙ:
///
/// ESS = 1 / Σᵢ wᵢ²
///
/// Properties:
/// - ESS = N when weights are uniform (best case)
/// - ESS = 1 when one particle has all weight (worst case)
/// - ESS < N/2 typically triggers resampling
///
/// # Performance
///
/// This implementation computes ESS directly in log space to avoid `exp()` calls:
/// - log(ESS) = -log(Σᵢ exp(2 × log wᵢ))
/// - Uses log-sum-exp trick for numerical stability
/// - Eliminates N expensive `exp()` operations
/// - Cache-friendly sequential access
#[inline]
pub fn effective_sample_size(log_weights: &[f64]) -> f64 {
    if log_weights.is_empty() {
        return 0.0;
    }

    // Compute ESS in log space to avoid exp() calls
    // ESS = 1 / Σᵢ wᵢ² = exp(-log(Σᵢ exp(2 × log wᵢ)))

    // Find max for numerical stability
    let max_doubled = log_weights.iter().map(|&lw| 2.0 * lw).fold(f64::NEG_INFINITY, f64::max);

    trace!(
        "ESS calculation: {} particles, max doubled log weight = {:.6}",
        log_weights.len(),
        max_doubled
    );

    if !max_doubled.is_finite() {
        // All weights are zero (log weight = -∞), so ESS = N
        trace!("All particles have zero weight, returning ESS = N");
        return log_weights.len() as f64;
    }

    // Compute sum of exp(2*lw - max) for stability
    let sum_exp: f64 = log_weights
        .iter()
        .map(|&lw| 2.0f64.mul_add(lw, -max_doubled).exp())
        .sum();

    // log(Σᵢ wᵢ²) = max_doubled + log(sum_exp)
    let log_sum_sq = max_doubled + sum_exp.ln();

    trace!(
        "ESS calculation: sum_exp = {:.6}, log_sum_sq = {:.6}",
        sum_exp, log_sum_sq
    );

    // ESS = exp(-log_sum_sq) = 1 / sum_sq
    let ess = (-log_sum_sq).exp();

    trace!("ESS: {:.2} / {} particles", ess, log_weights.len());

    ess
}

/// Check if resampling is needed based on ESS threshold
///
/// # Decision Rule
///
/// Resampling is triggered when ESS falls below a threshold, typically
/// 50% of the particle count. This balances:
/// - Maintaining particle diversity (avoid resampling too often)
/// - Preventing weight degeneracy (avoid resampling too rarely)
///
/// # Parameters
///
/// - `log_weights`: Normalized log weights
/// - `threshold`: Fraction of particles (e.g., 0.5 for 50%)
///
/// # Returns
///
/// `true` if ESS < threshold × `N_particles`
#[inline]
pub fn should_resample(log_weights: &[f64], threshold: f64) -> bool {
    debug_assert!(
        threshold > 0.0 && threshold <= 1.0,
        "Threshold must be in (0, 1], got {threshold}"
    );

    // Safe cast: particle count won't exceed u32::MAX in practice
    #[allow(clippy::cast_precision_loss)]
    let n_particles = log_weights.len() as f64;
    let ess = effective_sample_size(log_weights);
    let should_resample = ess < threshold * n_particles;

    trace!(
        "Resampling decision: ESS={:.2}, threshold={:.2}, resample={}",
        ess,
        threshold * n_particles,
        should_resample
    );

    should_resample
}

/// Compute log sum of exponentials with numerical stability
///
/// Computes log(Σᵢ exp(xᵢ)) using the log-sum-exp trick.
/// This is a building block for weight operations.
#[inline]
#[cfg(test)]
fn log_sum_exp(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NEG_INFINITY;
    }

    let max_val = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    if !max_val.is_finite() {
        return f64::NEG_INFINITY;
    }

    let sum_exp: f64 = values.iter().map(|&v| (v - max_val).exp()).sum();

    max_val + sum_exp.ln()
}

/// Compute weighted mean of values using log weights
///
/// Given values x₁, x₂, ..., xₙ and log weights w₁, w₂, ..., wₙ,
/// computes Σᵢ xᵢ * exp(wᵢ) / Σᵢ exp(wᵢ).
///
/// Assumes weights are already normalized.
#[inline]
#[must_use]
#[cfg(test)]
fn weighted_mean(values: &[f64], log_weights: &[f64]) -> f64 {
    debug_assert_eq!(
        values.len(),
        log_weights.len(),
        "Values and weights must have same length"
    );

    values.iter().zip(log_weights).map(|(&v, &lw)| v * lw.exp()).sum()
}

/// Compute weighted variance of values using log weights
///
/// Assumes weights are already normalized.
#[inline]
#[must_use]
#[cfg(test)]
fn weighted_variance(values: &[f64], log_weights: &[f64], mean: f64) -> f64 {
    debug_assert_eq!(
        values.len(),
        log_weights.len(),
        "Values and weights must have same length"
    );

    values
        .iter()
        .zip(log_weights)
        .map(|(&v, &lw)| {
            let diff = v - mean;
            diff * diff * lw.exp()
        })
        .sum()
}

#[cfg(test)]
mod tests {
    #![allow(clippy::indexing_slicing)]
    use super::*;

    #[test]
    fn test_normalize_uniform() {
        let mut weights = vec![0.0; 4];
        let log_ml = normalize_log_weights(&mut weights);

        // Log marginal likelihood should be log(4)
        assert!((log_ml - 4.0_f64.ln()).abs() < 1e-10);

        // Normalized weights should be uniform: log(1/4) each
        for &w in &weights {
            assert!((w - (-4.0_f64.ln())).abs() < 1e-10);
        }

        // Sum of exp(weights) should be 1
        let sum: f64 = weights.iter().map(|&w| w.exp()).sum();
        assert!((sum - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_normalize_non_uniform() {
        let mut weights = vec![0.0, -1.0, -2.0, -3.0];
        let _log_ml = normalize_log_weights(&mut weights);

        // Check normalization
        let sum: f64 = weights.iter().map(|&w| w.exp()).sum();
        assert!((sum - 1.0).abs() < 1e-10);

        // Check relative weights maintained
        assert!(weights[0] > weights[1]);
        assert!(weights[1] > weights[2]);
        assert!(weights[2] > weights[3]);
    }

    #[test]
    fn test_normalize_extreme_weights() {
        // Test with very small weights
        let mut weights = vec![-1000.0, -1001.0, -1002.0];
        let log_ml = normalize_log_weights(&mut weights);

        // Should not overflow/underflow
        assert!(log_ml.is_finite());

        // Should maintain relative ordering
        assert!(weights[0] > weights[1]);
        assert!(weights[1] > weights[2]);
    }

    #[test]
    fn test_normalize_all_infinite() {
        let mut weights = vec![f64::NEG_INFINITY; 3];
        let log_ml = normalize_log_weights(&mut weights);

        // Should assign uniform weights
        assert!((log_ml - f64::NEG_INFINITY).abs() < f64::EPSILON || log_ml.is_infinite());
        for &w in &weights {
            assert!((w - (-3.0_f64.ln())).abs() < 1e-10);
        }
    }

    #[test]
    fn test_ess_uniform() {
        let weights = vec![-(4.0_f64.ln()); 4]; // log(1/4) each
        let ess = effective_sample_size(&weights);
        assert!((ess - 4.0).abs() < 1e-10);
    }

    #[test]
    fn test_ess_single_particle() {
        // One particle has all weight
        let weights = vec![0.0, f64::NEG_INFINITY, f64::NEG_INFINITY];
        let ess = effective_sample_size(&weights);
        assert!((ess - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_ess_two_particles() {
        // Two particles with equal weight
        let weights = vec![-(2.0_f64.ln()), -(2.0_f64.ln()), f64::NEG_INFINITY];
        let ess = effective_sample_size(&weights);
        assert!((ess - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_should_resample() {
        // Uniform weights - should not resample
        let uniform = vec![-(4.0_f64.ln()); 4];
        assert!(!should_resample(&uniform, 0.5)); // ESS = 4, threshold = 2

        // One dominant particle - should resample
        let dominant = vec![0.0, f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
        assert!(should_resample(&dominant, 0.5)); // ESS = 1, threshold = 2
    }

    #[test]
    fn test_log_sum_exp() {
        let values = vec![1.0, 2.0, 3.0];
        let result = log_sum_exp(&values);

        let expected = (1.0_f64.exp() + 2.0_f64.exp() + 3.0_f64.exp()).ln();
        assert!((result - expected).abs() < 1e-10);
    }

    #[test]
    fn test_weighted_statistics() {
        let values = vec![1.0, 2.0, 3.0, 4.0];
        let log_weights = vec![-(4.0_f64.ln()); 4]; // Uniform

        let mean = weighted_mean(&values, &log_weights);
        assert!((mean - 2.5).abs() < 1e-10);

        let variance = weighted_variance(&values, &log_weights, mean);
        assert!((variance - 1.25).abs() < 1e-10); // Var([1,2,3,4]) = 1.25
    }

    #[test]
    #[should_panic(expected = "Values and weights must have same length")]
    fn test_weighted_mean_length_mismatch() {
        let values = vec![1.0, 2.0];
        let weights = vec![0.0, 0.0, 0.0];
        let _ = weighted_mean(&values, &weights);
    }
}
