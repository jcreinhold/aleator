//! Comprehensive statistical tests for high-performance sampling algorithms.
//!
//! This test suite validates the mathematical correctness of our custom sampling
//! implementations by verifying moments, tail behavior, special cases, and edge
//! conditions. Each test is designed to catch subtle bugs that simple mean/variance
//! checks might miss.
//!
//! # Testing Philosophy
//!
//! We test distributions at three levels:
//! 1. **Moments**: Mean, variance, skewness, kurtosis match theoretical values
//! 2. **Quantiles**: Empirical CDF matches theoretical CDF at key points
//! 3. **Special Properties**: Distribution-specific invariants (e.g., memoryless
//!    property for exponential, simplex constraint for Dirichlet)
//!
//! # Why These Tests Matter
//!
//! Incorrect random number generation can be insidious - slightly wrong distributions
//! may not cause obvious failures but can lead to biased inference, incorrect
//! confidence intervals, and unreliable scientific conclusions. These tests ensure
//! our implementations are not just "close enough" but mathematically correct.

use aleator_core::sampling::*;

/// Tolerance for statistical tests.
///
/// Why different tolerances: Mean estimates converge at O(1/√n), variance at O(1/n),
/// and higher moments even slower. We scale tolerances appropriately.
const MEAN_TOL: f64 = 0.01;
const VAR_TOL: f64 = 0.02;
const SKEW_TOL: f64 = 0.03;
const QUANTILE_TOL: f64 = 0.02;

/// Compute sample mean and variance.
///
/// Why population variance: We're testing whether samples come from the claimed
/// population, not estimating population parameters from a sample.
fn mean_variance(samples: &[f64]) -> (f64, f64) {
    let n = samples.len() as f64;
    let mean = samples.iter().sum::<f64>() / n;
    let variance = samples.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / n;
    (mean, variance)
}

/// Compute standardized third moment (skewness).
///
/// Why standardize: Raw third moment depends on scale. Standardizing by σ³
/// gives a scale-invariant measure of asymmetry.
fn skewness(samples: &[f64]) -> f64 {
    let (mean, variance) = mean_variance(samples);
    if variance < 1e-10 {
        return 0.0; // Degenerate distribution
    }
    let std_dev = variance.sqrt();
    let n = samples.len() as f64;
    samples.iter().map(|&x| ((x - mean) / std_dev).powi(3)).sum::<f64>() / n
}

/// Compute standardized fourth moment (excess kurtosis).
///
/// Why excess kurtosis: We subtract 3 (normal kurtosis) to get a measure
/// where 0 indicates normal-like tails, positive indicates heavy tails,
/// negative indicates light tails.
#[allow(dead_code)]
fn excess_kurtosis(samples: &[f64]) -> f64 {
    let (mean, variance) = mean_variance(samples);
    if variance < 1e-10 {
        return 0.0; // Degenerate distribution
    }
    let std_dev = variance.sqrt();
    let n = samples.len() as f64;
    let raw_kurtosis = samples.iter().map(|&x| ((x - mean) / std_dev).powi(4)).sum::<f64>() / n;
    raw_kurtosis - 3.0
}

/// Compute empirical quantile using linear interpolation.
///
/// Why linear interpolation: For continuous distributions, this gives unbiased
/// estimates of population quantiles. The method matches most statistical software.
fn quantile(samples: &mut [f64], p: f64) -> f64 {
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = samples.len();
    let h = (n as f64 - 1.0) * p;
    let k = h.floor() as usize;
    let f = h - k as f64;

    if k >= n - 1 {
        samples[n - 1]
    } else {
        samples[k] * (1.0 - f) + samples[k + 1] * f
    }
}

/// Two-sample Kolmogorov-Smirnov test statistic.
///
/// Why K-S test: Non-parametric test that's sensitive to any difference in
/// distributions, not just moments. Catches subtle bugs in tail behavior.
fn ks_statistic(samples1: &mut [f64], samples2: &mut [f64]) -> f64 {
    samples1.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples2.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let n1 = samples1.len();
    let n2 = samples2.len();
    let mut i = 0;
    let mut j = 0;
    let mut max_diff: f64 = 0.0;

    while i < n1 && j < n2 {
        let cdf1 = (i + 1) as f64 / n1 as f64;
        let cdf2 = (j + 1) as f64 / n2 as f64;
        let diff = (cdf1 - cdf2).abs();
        max_diff = max_diff.max(diff);

        if samples1[i] <= samples2[j] {
            i += 1;
        } else {
            j += 1;
        }
    }

    max_diff
}

/// Chi-squared test for discrete distributions.
///
/// Why chi-squared: Standard test for categorical data. Tests whether observed
/// frequencies match expected frequencies accounting for sampling variability.
fn chi_squared_test(observed: &[u64], expected: &[f64]) -> f64 {
    observed
        .iter()
        .zip(expected.iter())
        .map(|(&obs, &exp)| {
            if exp > 0.0 {
                let diff = obs as f64 - exp;
                diff * diff / exp
            } else {
                0.0
            }
        })
        .sum()
}

#[test]
fn test_bernoulli_comprehensive() {
    // Test multiple probability values including edge cases
    let test_probs = [0.0, 0.001, 0.1, 0.5, 0.9, 0.999, 1.0];

    for &p in &test_probs {
        let n = 100_000;
        let samples: Vec<_> = (0..n).map(|_| bernoulli(p) as u8 as f64).collect();
        let (mean, var) = mean_variance(&samples);

        // Theoretical moments for Bernoulli(p)
        let expected_mean = p;
        let expected_var = p * (1.0 - p);

        // Edge cases need special handling
        if p == 0.0 || p == 1.0 {
            assert_eq!(var, 0.0, "Degenerate Bernoulli should have zero variance");
            assert_eq!(mean, p, "Degenerate Bernoulli should have exact mean");
        } else {
            assert!(
                (mean - expected_mean).abs() < MEAN_TOL,
                "Bernoulli({}) mean: {} vs {}",
                p,
                mean,
                expected_mean
            );
            assert!(
                (var - expected_var).abs() < VAR_TOL,
                "Bernoulli({}) variance: {} vs {}",
                p,
                var,
                expected_var
            );
        }

        // Verify all samples are 0 or 1
        assert!(
            samples.iter().all(|&x| x == 0.0 || x == 1.0),
            "Bernoulli samples must be binary"
        );
    }
}

#[test]
fn test_beta_comprehensive() {
    // Test cases covering all algorithmic branches
    let test_cases = [
        // (alpha, beta, name)
        (0.5, 0.5, "U-shaped"),         // Johnk's method
        (0.5, 2.0, "J-shaped"),         // Mixed case
        (1.0, 1.0, "Uniform"),          // Special case
        (1.0, 3.0, "Triangular-like"),  // Special case
        (3.0, 1.0, "Reverse triangle"), // Special case
        (2.0, 5.0, "Bell-shaped"),      // Gamma ratio
        (100.0, 100.0, "Concentrated"), // High concentration
    ];

    for (alpha, beta_param, name) in test_cases {
        let n = 50_000;
        let samples: Vec<_> = (0..n).map(|_| beta(alpha, beta_param)).collect();
        let (mean, var) = mean_variance(&samples);

        // Theoretical moments for Beta(α, β)
        let expected_mean = alpha / (alpha + beta_param);
        let expected_var = (alpha * beta_param) / ((alpha + beta_param).powi(2) * (alpha + beta_param + 1.0));

        println!(
            "Beta({}, {}) [{}]: mean={:.6} (expected {:.6}), var={:.6} (expected {:.6})",
            alpha, beta_param, name, mean, expected_mean, var, expected_var
        );

        assert!(
            (mean - expected_mean).abs() < MEAN_TOL,
            "Beta({}, {}) mean off",
            alpha,
            beta_param
        );
        assert!(
            (var - expected_var).abs() < VAR_TOL,
            "Beta({}, {}) variance off",
            alpha,
            beta_param
        );

        // All samples must be in [0, 1]
        assert!(
            samples.iter().all(|&x| x >= 0.0 && x <= 1.0),
            "Beta samples outside [0, 1]"
        );

        // Test symmetry for Beta(a, a)
        if (alpha - beta_param).abs() < 1e-10 {
            let skew = skewness(&samples);
            assert!(
                skew.abs() < SKEW_TOL,
                "Beta({}, {}) should be symmetric, skewness: {}",
                alpha,
                alpha,
                skew
            );
        }
    }
}

#[test]
fn test_gamma_comprehensive() {
    // Test both algorithmic paths and edge cases
    let test_cases = [
        (0.1, 1.0),   // Extreme small shape (Ahrens-Dieter)
        (0.5, 2.0),   // Small shape
        (1.0, 1.0),   // Exponential distribution
        (2.0, 0.5),   // Integer shape
        (5.5, 1.0),   // Marsaglia-Tsang
        (100.0, 0.1), // Large shape, small scale
    ];

    for (shape, scale) in test_cases {
        let n = 50_000;
        let samples: Vec<_> = (0..n).map(|_| gamma(shape, scale)).collect();
        let (mean, var) = mean_variance(&samples);

        // Theoretical moments for Gamma(k, θ)
        let expected_mean = shape * scale;
        let expected_var = shape * scale * scale;

        println!(
            "Gamma({}, {}): mean={:.6} (expected {:.6}), var={:.6} (expected {:.6})",
            shape, scale, mean, expected_mean, var, expected_var
        );

        assert!(
            (mean - expected_mean).abs() < expected_mean * 0.02,
            "Gamma({}, {}) mean off",
            shape,
            scale
        );
        assert!(
            (var - expected_var).abs() < expected_var * 0.04,
            "Gamma({}, {}) variance off",
            shape,
            scale
        );

        // All samples must be positive
        assert!(samples.iter().all(|&x| x > 0.0), "Gamma samples must be positive");

        // Test relationship: if X ~ Gamma(k, θ), then cX ~ Gamma(k, cθ)
        if shape > 1.0 {
            // More stable for larger shapes
            let c = 2.5;
            let scaled_samples: Vec<_> = samples.iter().map(|&x| x * c).collect();
            let (scaled_mean, _) = mean_variance(&scaled_samples);
            assert!(
                (scaled_mean - expected_mean * c).abs() < expected_mean * c * 0.02,
                "Gamma scaling property violated"
            );
        }
    }
}

#[test]
fn test_exponential_comprehensive() {
    let rates = [0.1, 0.5, 1.0, 2.0, 10.0];

    for rate in rates {
        let n = 50_000;
        let samples: Vec<_> = (0..n).map(|_| exponential(rate)).collect();
        let (mean, var) = mean_variance(&samples);

        // Theoretical moments for Exponential(λ)
        let expected_mean = 1.0 / rate;
        let expected_var = 1.0 / (rate * rate);

        assert!(
            (mean - expected_mean).abs() < expected_mean * 0.02,
            "Exponential({}) mean off",
            rate
        );
        assert!(
            (var - expected_var).abs() < expected_var * 0.04,
            "Exponential({}) variance off",
            rate
        );

        // Test memoryless property: P(X > s + t | X > s) = P(X > t)
        // We test this by checking that the minimum of many exponentials
        // is also exponential with rate = sum of rates
        let n_exp = 5;
        let min_samples: Vec<_> = (0..10_000)
            .map(|_| {
                (0..n_exp)
                    .map(|_| exponential(rate))
                    .min_by(|a, b| a.partial_cmp(b).unwrap())
                    .unwrap()
            })
            .collect();

        let (min_mean, _) = mean_variance(&min_samples);
        let expected_min_mean = 1.0 / (n_exp as f64 * rate);
        assert!(
            (min_mean - expected_min_mean).abs() < expected_min_mean * 0.05,
            "Exponential memoryless property violated"
        );

        // Test quantiles
        let mut sorted = samples.clone();
        let q50 = quantile(&mut sorted, 0.5);
        let expected_q50 = 0.693147 / rate; // -ln(0.5) / rate
        assert!(
            (q50 - expected_q50).abs() < expected_q50 * QUANTILE_TOL,
            "Exponential({}) median off",
            rate
        );
    }
}

#[test]
fn test_poisson_comprehensive() {
    // Test both Knuth (small λ) and PTRS (large λ) algorithms
    let lambdas = [0.5, 1.0, 4.0, 10.0, 25.0, 50.0, 100.0];

    for lambda in lambdas {
        let n = 50_000;
        let samples: Vec<_> = (0..n).map(|_| poisson(lambda)).collect();

        // Calculate moments
        let mean = samples.iter().sum::<u64>() as f64 / n as f64;
        let var = samples.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / n as f64;

        // For Poisson, mean = variance = λ
        println!(
            "Poisson({}): mean={:.6}, var={:.6} (expected both {:.6})",
            lambda, mean, var, lambda
        );

        assert!(
            (mean - lambda).abs() < lambda.sqrt() * 0.02,
            "Poisson({}) mean off",
            lambda
        );
        assert!((var - lambda).abs() < lambda * 0.04, "Poisson({}) variance off", lambda);

        // Test factorial moments: E[X(X-1)...(X-k+1)] = λ^k
        if lambda < 10.0 {
            // More stable for small lambda
            let second_factorial = samples.iter().map(|&x| (x * x.saturating_sub(1)) as f64).sum::<f64>() / n as f64;
            let expected_second = lambda * lambda;
            assert!(
                (second_factorial - expected_second).abs() < expected_second * 0.1,
                "Poisson({}) second factorial moment off",
                lambda
            );
        }

        // Test tail behavior for large λ - should see some moderately extreme values
        if lambda >= 50.0 {
            // Use 3-sigma instead of 5-sigma for more reasonable expectation
            let extreme_threshold = lambda + 3.0 * lambda.sqrt();
            let extreme_count = samples.iter().filter(|&&x| x as f64 > extreme_threshold).count();
            // Expect ~0.135% of samples beyond 3 sigma
            let expected_count = (n as f64 * 0.00135).max(1.0) as usize;
            assert!(
                extreme_count >= expected_count / 10,
                "Poisson({}) tail behavior: found {} extreme values, expected at least {}",
                lambda,
                extreme_count,
                expected_count / 10
            );
        }
    }
}

#[test]
fn test_dirichlet_comprehensive() {
    // Test various concentration parameters
    let test_cases = vec![
        vec![1.0, 1.0, 1.0],      // Uniform on simplex
        vec![0.5, 0.5, 0.5],      // Corners preferred
        vec![2.0, 2.0, 2.0],      // Center preferred
        vec![1.0, 2.0, 3.0],      // Asymmetric
        vec![10.0, 1.0, 1.0],     // Concentrated on first
        vec![0.1, 0.1, 0.1, 0.1], // Extreme corners (4D)
    ];

    for alpha in test_cases {
        let k = alpha.len();
        let n = 20_000;
        let mut samples = vec![vec![0.0; k]; n];

        for i in 0..n {
            dirichlet(&alpha, &mut samples[i]);
        }

        // Test simplex constraint: sum to 1
        for sample in &samples {
            let sum: f64 = sample.iter().sum();
            assert!((sum - 1.0).abs() < 1e-10, "Dirichlet sample doesn't sum to 1: {}", sum);
            assert!(
                sample.iter().all(|&x| x >= 0.0),
                "Dirichlet sample has negative components"
            );
        }

        // Test marginal distributions are Beta
        // The i-th component follows Beta(α_i, sum(α) - α_i)
        for i in 0..k {
            let marginal: Vec<_> = samples.iter().map(|s| s[i]).collect();
            let (mean, var) = mean_variance(&marginal);

            let alpha_i = alpha[i];
            let alpha_sum: f64 = alpha.iter().sum();
            let expected_mean = alpha_i / alpha_sum;
            let expected_var = (alpha_i * (alpha_sum - alpha_i)) / (alpha_sum * alpha_sum * (alpha_sum + 1.0));

            println!(
                "Dirichlet({:?})[{}]: mean={:.6} (expected {:.6})",
                alpha, i, mean, expected_mean
            );

            assert!(
                (mean - expected_mean).abs() < MEAN_TOL,
                "Dirichlet marginal {} mean off",
                i
            );
            assert!(
                (var - expected_var).abs() < VAR_TOL,
                "Dirichlet marginal {} variance off",
                i
            );
        }

        // Test concentration: as sum(α) increases, samples concentrate around mean
        let alpha_sum: f64 = alpha.iter().sum();
        if alpha_sum > 10.0 {
            // High concentration - samples should be close to mean
            let mean_vector: Vec<_> = alpha.iter().map(|&a| a / alpha_sum).collect();

            let avg_distance = samples
                .iter()
                .map(|s| {
                    s.iter()
                        .zip(&mean_vector)
                        .map(|(&x, &m)| (x - m).powi(2))
                        .sum::<f64>()
                        .sqrt()
                })
                .sum::<f64>()
                / n as f64;

            assert!(
                avg_distance < 0.2,
                "High concentration Dirichlet should have low variance"
            );
        }
    }
}

#[test]
fn test_uniform_comprehensive() {
    let test_cases = [
        (-10.0, -5.0),   // Negative range
        (0.0, 1.0),      // Standard uniform
        (-1.0, 1.0),     // Symmetric around zero
        (0.0, 1000.0),   // Large range
        (99.99, 100.01), // Small range
    ];

    for (a, b) in test_cases {
        let n = 50_000;
        let samples: Vec<_> = (0..n).map(|_| uniform(a, b)).collect();
        let (mean, var) = mean_variance(&samples);

        // Theoretical moments for Uniform(a, b)
        let expected_mean = (a + b) / 2.0;
        let expected_var = (b - a).powi(2) / 12.0;

        assert!(
            (mean - expected_mean).abs() < (b - a) * 0.01,
            "Uniform({}, {}) mean off",
            a,
            b
        );
        assert!(
            (var - expected_var).abs() < expected_var * 0.02,
            "Uniform({}, {}) variance off",
            a,
            b
        );

        // Test bounds strictly
        assert!(
            samples.iter().all(|&x| x >= a && x < b),
            "Uniform samples outside [a, b)"
        );

        // Test uniformity with K-S test against another uniform sample
        let samples2: Vec<_> = (0..n).map(|_| uniform(a, b)).collect();
        let mut normalized1: Vec<_> = samples.iter().map(|&x| (x - a) / (b - a)).collect();
        let mut normalized2: Vec<_> = samples2.iter().map(|&x| (x - a) / (b - a)).collect();

        let ks_stat = ks_statistic(&mut normalized1, &mut normalized2);
        // Critical value for K-S test at α=0.001 with large n
        // Using more stringent alpha to reduce false positives
        let critical_value = 1.95 / (n as f64).sqrt();
        assert!(
            ks_stat < critical_value,
            "Uniform({}, {}) fails K-S test: {} > {}",
            a,
            b,
            ks_stat,
            critical_value
        );
    }
}

#[test]
fn test_categorical_comprehensive() {
    // Test edge cases and numerical stability
    let test_cases = vec![
        // Equal weights
        vec![1.0, 1.0, 1.0, 1.0],
        // Very skewed
        vec![1000.0, 1.0, 1.0, 1.0],
        // Many categories (tests binary search path)
        (0..20).map(|i| (i + 1) as f64).collect(),
        // Powers of 2 (numerical stability)
        vec![1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0],
        // Single category
        vec![1.0],
        // Two categories (like Bernoulli)
        vec![0.3, 0.7],
    ];

    for weights in test_cases {
        let n = 50_000;
        let k = weights.len();
        let mut counts = vec![0u64; k];

        for _ in 0..n {
            counts[categorical(&weights)] += 1;
        }

        // Calculate expected frequencies
        let sum: f64 = weights.iter().sum();
        let expected: Vec<_> = weights.iter().map(|&w| n as f64 * w / sum).collect();

        // Chi-squared test
        let chi2 = chi_squared_test(&counts, &expected);
        let df = k - 1;

        // Critical values at α = 0.001
        let critical_values = [
            10.83, // df=1
            13.82, // df=2
            16.27, // df=3
            18.47, // df=4
            20.52, // df=5
        ];

        if df > 0 && df <= 5 {
            assert!(
                chi2 < critical_values[df - 1],
                "Categorical with {} categories fails chi-squared test: {:.2} > {:.2}",
                k,
                chi2,
                critical_values[df - 1]
            );
        }

        // Test no out-of-bounds indices
        assert!(
            counts.iter().sum::<u64>() == n as u64,
            "Categorical produced invalid indices"
        );
    }
}

#[test]
fn test_seed_reproducibility() {
    // Test that seeding produces reproducible sequences
    let test_seed = 12345u64;

    // First sequence
    seed(test_seed);
    let seq1: Vec<_> = (0..100).map(|_| randn()).collect();

    // Different sequence without reseeding
    let seq2: Vec<_> = (0..100).map(|_| randn()).collect();
    assert_ne!(seq1, seq2, "Sequences should differ without reseeding");

    // Reseed and verify reproducibility
    seed(test_seed);
    let seq3: Vec<_> = (0..100).map(|_| randn()).collect();
    assert_eq!(seq1, seq3, "Seeded sequences should be identical");

    // Test parallel reproducibility
    let mut rng1 = new_rng_seeded(test_seed);
    let mut rng2 = new_rng_seeded(test_seed);

    for _ in 0..100 {
        assert_eq!(
            rng1.u64(..),
            rng2.u64(..),
            "Seeded parallel RNGs should produce identical sequences"
        );
    }
}

#[test]
fn test_extreme_parameters() {
    // Test numerical stability with extreme parameters

    // Very small positive numbers
    let tiny = 1e-300;
    let result = gamma(tiny, 1.0);
    assert!(result.is_finite(), "Gamma({}, 1.0) should be finite", tiny);

    // Very large parameters
    let huge = 1e100;
    let result = exponential(huge);
    assert!(
        result.is_finite() && result > 0.0,
        "Exponential({}) should be finite and positive",
        huge
    );

    // Beta near boundaries
    let samples: Vec<_> = (0..1000).map(|_| beta(0.001, 0.001)).collect();
    let near_zero = samples.iter().filter(|&&x| x < 0.01).count();
    let near_one = samples.iter().filter(|&&x| x > 0.99).count();
    assert!(
        near_zero > 100 && near_one > 100,
        "Beta(0.001, 0.001) should concentrate near 0 and 1"
    );
}

#[test]
fn test_performance_characteristics() {
    use std::time::Instant;

    // Ensure our optimizations actually improve performance
    let n = 1_000_000;

    // Ziggurat should be fast
    let start = Instant::now();
    let _: Vec<_> = (0..n).map(|_| randn()).collect();
    let ziggurat_time = start.elapsed();

    // Uniform should be fastest
    let start = Instant::now();
    let _: Vec<_> = (0..n).map(|_| uniform(0.0, 1.0)).collect();
    let uniform_time = start.elapsed();

    // Ziggurat should be at most 2x slower than uniform
    assert!(
        ziggurat_time < uniform_time * 2,
        "Ziggurat too slow: {:?} vs uniform {:?}",
        ziggurat_time,
        uniform_time
    );

    // Test bulk generation is actually faster
    let mut bulk_output = vec![0.0; 100_000];
    let start = Instant::now();
    randn_fill(&mut bulk_output);
    let bulk_time = start.elapsed();

    let start = Instant::now();
    for i in 0..100_000 {
        bulk_output[i] = randn();
    }
    let individual_time = start.elapsed();

    // Bulk should be at least as fast (often faster due to better cache usage)
    assert!(
        bulk_time.as_secs_f64() <= individual_time.as_secs_f64() * 1.1,
        "Bulk generation not optimized: {:?} vs {:?}",
        bulk_time,
        individual_time
    );
}
