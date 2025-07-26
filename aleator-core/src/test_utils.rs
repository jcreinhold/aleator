//! Test utilities for statistical and probabilistic testing.
//!
//! This module provides common utilities for testing probability distributions
//! and statistical algorithms in a deterministic and reproducible manner.
//!
//! **Note**: This module is intended for internal testing only.

#![allow(dead_code)] // These utilities may not all be used immediately

use crate::sampling::new_rng_seeded;

/// Standard test RNG using fastrand for reproducibility across platforms.
///
/// # Arguments
/// * `seed` - The seed value for deterministic random number generation
///
/// # Example
/// ```rust,ignore
/// let mut rng = test_rng(12345);
/// let value: f64 = rng.f64();
/// ```
pub fn test_rng(seed: u64) -> fastrand::Rng {
    new_rng_seeded(seed)
}

/// Run a test function with multiple random seeds to ensure robustness.
///
/// This helps catch seed-specific failures and ensures tests are truly
/// testing statistical properties rather than lucky random draws.
///
/// # Arguments
/// * `seeds` - Array of seed values to test with
/// * `test_fn` - Test function that receives a seed and RNG
///
/// # Example
/// ```rust,ignore
/// with_seeds(&[1, 2, 3], |seed, rng| {
///     println!("Testing with seed: {}", seed);
///     // Run test with this RNG
/// });
/// ```
pub fn with_seeds<F>(seeds: &[u64], mut test_fn: F)
where
    F: FnMut(u64, &mut fastrand::Rng),
{
    for &seed in seeds {
        let mut rng = test_rng(seed);
        test_fn(seed, &mut rng);
    }
}

/// Two-sample Kolmogorov-Smirnov test statistic.
///
/// The KS test is a non-parametric test that compares two empirical cumulative
/// distribution functions (ECDFs) to determine if two samples come from the same
/// distribution. It's sensitive to differences in location, scale, and shape.
///
/// # Mathematical Background
///
/// The test statistic is: D_{n,m} = `sup_x` |`F_n(x)` - `G_m(x)`|
/// where:
/// - `F_n(x)` = empirical CDF of sample 1 = (# observations ≤ x) / n
/// - `G_m(x)` = empirical CDF of sample 2 = (# observations ≤ x) / m
/// - The supremum is taken over all x values
///
/// # Key Insight
///
/// The maximum difference between two step functions (ECDFs) can only occur
/// at the jump points (i.e., at the observed sample values). Therefore, we
/// only need to check the difference at each sample point from both arrays.
///
/// # Algorithm
///
/// 1. Sort both samples
/// 2. Use two pointers to traverse both sorted arrays
/// 3. At each step, we're at some x value (the smaller of samples1[i] or samples2[j])
/// 4. Compute both ECDFs at this x value
/// 5. Track the maximum absolute difference
/// 6. Continue until all values from both samples are processed
///
/// # Arguments
///
/// * `samples1` - First sample (will be sorted in-place)
/// * `samples2` - Second sample (will be sorted in-place)
///
/// # Returns
///
/// The KS test statistic D_{n,m} (maximum absolute difference between ECDFs)
///
/// # Panics
///
/// Panics if the comparison of the samples fails.
pub fn ks_statistic(samples1: &mut [f64], samples2: &mut [f64]) -> f64 {
    // Sort both samples to compute ECDFs efficiently
    samples1.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples2.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let n1 = samples1.len() as f64;
    let n2 = samples2.len() as f64;
    let mut i = 0; // Index for samples1
    let mut j = 0; // Index for samples2
    let mut max_diff: f64 = 0.0;

    // Main loop: process values from both arrays in sorted order
    while i < samples1.len() && j < samples2.len() {
        // Current x value is the smaller of the two current values
        let x = if samples1[i] <= samples2[j] {
            samples1[i]
        } else {
            samples2[j]
        };

        // Compute F_n(x): proportion of samples1 <= x
        // Since samples1 is sorted, this is (i + k) / n1 where k is the number
        // of samples1 values equal to x starting at position i
        let mut i_end = i;
        while i_end < samples1.len() && samples1[i_end] <= x {
            i_end += 1;
        }
        let cdf1 = i_end as f64 / n1;

        // Compute G_m(x): proportion of samples2 <= x
        let mut j_end = j;
        while j_end < samples2.len() && samples2[j_end] <= x {
            j_end += 1;
        }
        let cdf2 = j_end as f64 / n2;

        // Update maximum difference
        let diff = (cdf1 - cdf2).abs();
        max_diff = max_diff.max(diff);

        // Move past all values equal to x in both arrays
        i = i_end;
        j = j_end;
    }

    // CRITICAL: Process remaining values in samples1 (if any)
    // At this point, all samples2 values have been processed, so G_m(x) = 1.0
    // for all remaining x values in samples1
    while i < samples1.len() {
        let cdf1 = (i + 1) as f64 / n1; // F_n at samples1[i]
        let cdf2 = 1.0; // G_m = 1.0 (all samples2 <= samples1[i])
        let diff = (cdf1 - cdf2).abs();
        max_diff = max_diff.max(diff);
        i += 1;
    }

    // CRITICAL: Process remaining values in samples2 (if any)
    // At this point, all samples1 values have been processed, so F_n(x) = 1.0
    // for all remaining x values in samples2
    while j < samples2.len() {
        let cdf1 = 1.0; // F_n = 1.0 (all samples1 <= samples2[j])
        let cdf2 = (j + 1) as f64 / n2; // G_m at samples2[j]
        let diff = (cdf1 - cdf2).abs();
        max_diff = max_diff.max(diff);
        j += 1;
    }

    max_diff
}

/// Calculate the critical value for Kolmogorov-Smirnov test with Bonferroni correction.
///
/// The Bonferroni correction adjusts the significance level when performing
/// multiple comparisons to control the family-wise error rate.
///
/// # Arguments
/// * `n_samples` - Number of samples in the test
/// * `alpha` - Desired significance level (typically 0.05)
/// * `n_tests` - Number of tests being performed (for Bonferroni correction)
///
/// # Returns
/// The critical value for the KS test statistic
pub fn ks_critical_value(n_samples: usize, alpha: f64, n_tests: usize) -> f64 {
    let corrected_alpha = alpha / n_tests as f64;
    // KS critical value approximation for large samples
    // Uses the inverse of the Kolmogorov distribution
    let c_alpha = (-0.5 * corrected_alpha.ln()).sqrt();
    c_alpha * (2.0_f64).sqrt() / (n_samples as f64).sqrt()
}

/// Calculate adaptive tolerance based on sample size.
///
/// Larger sample sizes should have tighter tolerances due to the
/// law of large numbers and central limit theorem.
///
/// # Arguments
/// * `n_samples` - Number of samples
/// * `base_tolerance` - Base tolerance for small sample sizes
///
/// # Returns
/// Adjusted tolerance that decreases with sample size
pub fn adaptive_tolerance(n_samples: usize, base_tolerance: f64) -> f64 {
    // Scale tolerance by inverse square root of sample size
    // but ensure we don't get unrealistically tight tolerances
    let scaling_factor = (1000.0 / n_samples as f64).sqrt();
    // Don't reduce tolerance below the base tolerance - statistical tests
    // have inherent variability even with large samples
    base_tolerance * scaling_factor.max(1.0)
}

/// Calculate required sample size for a given statistical power.
///
/// Uses standard power analysis formulas to determine the minimum
/// sample size needed to detect an effect with specified power.
///
/// # Arguments
/// * `effect_size` - Cohen's d or similar standardized effect size
/// * `power` - Desired statistical power (typically 0.8)
/// * `alpha` - Significance level (typically 0.05)
///
/// # Returns
/// Required sample size (rounded up)
///
/// # Panics
/// Panics if the standard normal distribution cannot be created (should never happen).
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn required_sample_size(effect_size: f64, power: f64, alpha: f64) -> usize {
    use statrs::distribution::{ContinuousCDF, Normal};

    let normal = Normal::new(0.0, 1.0).expect("Standard normal should be valid");

    // Critical values for two-tailed test
    let z_alpha = normal.inverse_cdf(1.0 - alpha / 2.0);
    let z_beta = normal.inverse_cdf(power);

    // Standard sample size formula for difference of means
    let n = ((z_alpha + z_beta) / effect_size).powi(2);
    n.ceil() as usize
}

/// Run a statistical test with multiple seeds and retry logic.
///
/// This provides robustness against seed-specific failures while still
/// maintaining high standards for test quality.
///
/// # Arguments
/// * `test_name` - Name of the test for error reporting
/// * `test_fn` - Test function that returns a Result
/// * `max_failures` - Maximum allowed failures before giving up
/// * `seeds_to_try` - Number of different seeds to attempt
///
/// # Returns
/// Ok if test passes with acceptable failure rate, Err with diagnostic info otherwise
///
/// # Errors
/// Returns an error if the test fails more than `max_failures` times with details about
/// which seeds failed and the last error message.
#[allow(unused_assignments)]
pub fn robust_statistical_test<F>(
    test_name: &str,
    mut test_fn: F,
    max_failures: usize,
    seeds_to_try: usize,
) -> Result<(), String>
where
    F: FnMut(u64) -> Result<(), String>,
{
    let mut failures = 0;
    let mut failure_seeds = Vec::new();
    let mut last_error = String::new();

    for seed in 0..seeds_to_try as u64 {
        match test_fn(seed) {
            Ok(()) => {
                // Test passed with this seed
                if failures > 0 {
                    // Some seeds failed but we're under the threshold
                    return Ok(());
                }
            }
            Err(e) => {
                failures += 1;
                failure_seeds.push(seed);
                last_error = e;

                if failures > max_failures {
                    return Err(format!(
                        "Test '{}' failed {} times out of {} attempts.\n\
                         Failed seeds: {:?}\n\
                         Last error: {}",
                        test_name,
                        failures,
                        seed + 1,
                        failure_seeds,
                        last_error
                    ));
                }
            }
        }
    }

    Ok(())
}

/// Standard seeds for reproducible testing across the codebase.
pub const STANDARD_TEST_SEEDS: &[u64] = &[12345, 54321, 98765, 11111, 22222];

/// Minimum sample size for Kolmogorov-Smirnov tests to have adequate power.
pub const MIN_SAMPLES_KS_TEST: usize = 5_000;

/// Recommended sample size for robust statistical conclusions.
pub const RECOMMENDED_SAMPLES_STATISTICAL: usize = 10_000;

/// Significance level for hypothesis tests (before correction).
pub const ALPHA: f64 = 0.05;

/// Desired statistical power for hypothesis tests.
pub const POWER: f64 = 0.80;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_deterministic_rng() {
        // Same seed should produce same sequence
        let mut rng1 = test_rng(42);
        let mut rng2 = test_rng(42);

        for _ in 0..100 {
            let v1 = rng1.f64();
            let v2 = rng2.f64();
            // Deterministic RNG should produce exactly identical values
            assert_eq!(
                v1.to_bits(),
                v2.to_bits(),
                "Same seed should produce identical sequences"
            );
        }
    }

    #[test]
    fn test_different_seeds() {
        // Different seeds should produce different sequences
        let mut rng1 = test_rng(42);
        let mut rng2 = test_rng(43);

        let values1: Vec<f64> = (0..100).map(|_| rng1.f64()).collect();
        let values2: Vec<f64> = (0..100).map(|_| rng2.f64()).collect();

        assert_ne!(values1, values2, "Different seeds should produce different sequences");
    }

    #[test]
    fn test_adaptive_tolerance() {
        // Tolerance should decrease with sample size until reaching the base tolerance
        let tol_small = adaptive_tolerance(100, 0.1);
        let tol_large = adaptive_tolerance(10000, 0.1);

        assert!(tol_small > tol_large, "Tolerance should decrease with larger samples");
        assert!(tol_large >= 0.1, "Tolerance should not go below base tolerance");

        // Check specific values
        assert!((adaptive_tolerance(1000, 0.1) - 0.1).abs() < f64::EPSILON); // scaling factor = 1.0
        assert!((adaptive_tolerance(10000, 0.1) - 0.1).abs() < f64::EPSILON); // scaling factor = 0.316, but min is 1.0

        // For small samples, tolerance should be larger
        assert!(adaptive_tolerance(10, 0.1) > 0.3); // scaling factor = sqrt(100) = 10
    }

    #[test]
    fn test_identical_distributions() {
        let mut s1 = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let mut s2 = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        assert!((ks_statistic(&mut s1, &mut s2) - 0.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_completely_separated() {
        let mut s1 = vec![1.0, 2.0, 3.0];
        let mut s2 = vec![4.0, 5.0, 6.0];
        assert!((ks_statistic(&mut s1, &mut s2) - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_overlapping_distributions() {
        let mut s1 = vec![1.0, 2.0, 3.0, 4.0];
        let mut s2 = vec![2.0, 3.0, 4.0, 5.0];
        // At x=1: F(1)=0.25, G(1)=0.00, diff=0.25
        // At x=2: F(2)=0.50, G(2)=0.25, diff=0.25
        // At x=3: F(3)=0.75, G(3)=0.50, diff=0.25
        // At x=4: F(4)=1.00, G(4)=0.75, diff=0.25
        // At x=5: F(5)=1.00, G(5)=1.00, diff=0.00
        assert!((ks_statistic(&mut s1, &mut s2) - 0.25).abs() < f64::EPSILON);
    }

    #[test]
    fn test_ks_critical_value_bonferroni() {
        // Critical value should increase with multiple comparisons
        let cv_single = ks_critical_value(1000, 0.05, 1);
        let cv_multiple = ks_critical_value(1000, 0.05, 10);

        assert!(
            cv_multiple > cv_single,
            "Bonferroni correction should increase critical value"
        );
    }

    #[test]
    fn test_robust_statistical_test() {
        // Test that passes
        let result = robust_statistical_test("always_passes", |_seed| Ok(()), 2, 5);
        assert!(result.is_ok());

        // Test that fails too many times
        let result = robust_statistical_test("always_fails", |_seed| Err("Test failed".to_string()), 2, 5);
        assert!(result.is_err());

        // Test that fails sometimes but not too much
        let mut counter = 0;
        let result = robust_statistical_test(
            "sometimes_fails",
            |_seed| {
                counter += 1;
                if counter <= 2 {
                    Err("Failed".to_string())
                } else {
                    Ok(())
                }
            },
            2,
            5,
        );
        assert!(result.is_ok());
    }
}
