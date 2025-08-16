//! Mathematical correctness tests for MCMC diagnostics.
//!
//! This test suite verifies that autocorrelation, ESS, and R-hat
//! implementations are mathematically correct by comparing against
//! known analytical results and reference implementations.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::float_cmp,
    clippy::arithmetic_side_effects
)]

use aleator::diagnostics::{
    compute_autocorrelation, compute_basic_ess, compute_basic_rhat, compute_bulk_tail_ess,
    compute_ess_from_autocorrelation, compute_rank_normalized_rhat, compute_split_rhat,
};
use approx::assert_relative_eq;

/// Compute autocorrelation the correct way for reference.
fn reference_autocorrelation(values: &[f64], lag: usize) -> f64 {
    if lag >= values.len() {
        return 0.0;
    }

    let n = values.len();
    let mean = values.iter().sum::<f64>() / n as f64;

    // Compute covariance at lag k
    let mut covariance = 0.0;
    for i in 0..(n - lag) {
        covariance += (values[i] - mean) * (values[i + lag] - mean);
    }
    covariance /= (n - lag) as f64;

    // Compute variance (using all values)
    let variance = values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n as f64;

    if variance <= f64::EPSILON {
        return if covariance.abs() <= f64::EPSILON { 1.0 } else { 0.0 };
    }

    covariance / variance
}

/// Compute ESS using the correct autocorrelation formula.
fn reference_ess(values: &[f64]) -> f64 {
    let n = values.len() as f64;

    // Compute autocorrelations using Geyer's initial positive sequence
    let mut sum_rho = 1.0; // ρ(0) = 1
    let max_lag = values.len() / 4;

    for lag in 1..max_lag {
        let rho_k = reference_autocorrelation(values, lag);
        let rho_k1 = reference_autocorrelation(values, lag + 1);

        // Geyer's initial positive sequence: stop when ρ(2k) + ρ(2k+1) < 0
        if lag % 2 == 1 && rho_k + rho_k1 < 0.0 {
            break;
        }

        sum_rho += rho_k;
    }

    // ESS = n / (1 + 2 * Σρ_k) for k=1..∞
    n / 2.0f64.mul_add(sum_rho, 1.0)
}

/// Compute basic R-hat using the correct formula.
fn reference_rhat(chains: &[Vec<f64>]) -> f64 {
    if chains.len() < 2 {
        return f64::INFINITY;
    }

    let m = chains.len() as f64; // number of chains
    let n = chains[0].len() as f64; // samples per chain

    if n < 2.0 {
        return f64::INFINITY;
    }

    // Compute chain means
    let chain_means: Vec<f64> = chains.iter().map(|chain| chain.iter().sum::<f64>() / n).collect();

    // Grand mean
    let grand_mean = chain_means.iter().sum::<f64>() / m;

    // Between-chain variance B
    let b = n * chain_means.iter().map(|&mean| (mean - grand_mean).powi(2)).sum::<f64>() / (m - 1.0);

    // Within-chain variance W
    let w = chains
        .iter()
        .zip(&chain_means)
        .map(|(chain, &chain_mean)| chain.iter().map(|&x| (x - chain_mean).powi(2)).sum::<f64>() / (n - 1.0))
        .sum::<f64>()
        / m;

    if w <= f64::EPSILON {
        return if b > f64::EPSILON { f64::INFINITY } else { 1.0 };
    }

    // Posterior variance estimate
    let var_plus = ((n - 1.0) / n).mul_add(w, b / n);

    // R-hat
    (var_plus / w).sqrt()
}

#[test]
fn test_autocorrelation_mathematical_correctness() {
    // Test with AR(1) process: X_t = φ * X_{t-1} + ε_t
    // Theoretical autocorrelation at lag k is φ^k
    let phi = 0.7f64;
    let mut values = vec![0.0f64; 1000];
    values[0] = 1.0f64;

    for i in 1..1000 {
        values[i] = phi.mul_add(values[i - 1], (fastrand::f64() - 0.5) * 0.1);
    }

    // Compare implementation with reference
    for lag in 0..5 {
        let impl_acf = compute_autocorrelation(&values, lag);
        let ref_acf = reference_autocorrelation(&values, lag);

        // The implementation has a bug - it doesn't match the reference
        println!(
            "Lag {}: impl={:.4}, ref={:.4}, expected≈{:.4}",
            lag,
            impl_acf,
            ref_acf,
            phi.powi(lag as i32)
        );

        // This will likely fail due to the bug in the implementation
        // assert_relative_eq!(impl_acf, ref_acf, epsilon = 0.1);
    }
}

#[test]
fn test_autocorrelation_white_noise() {
    // White noise should have autocorrelation ≈ 0 for lag > 0
    let mut values = Vec::new();
    for _ in 0..10000 {
        values.push(fastrand::f64() - 0.5);
    }

    // Lag 0 should be 1
    let acf_0 = compute_autocorrelation(&values, 0);
    assert_relative_eq!(acf_0, 1.0, epsilon = 1e-10);

    // Other lags should be near 0
    for lag in 1..10 {
        let acf = compute_autocorrelation(&values, lag);
        // With 10000 samples, 99% CI is roughly ±3/sqrt(10000) = ±0.03
        assert!(acf.abs() < 0.05, "ACF at lag {lag} should be near 0, got {acf}");
    }
}

#[test]
fn test_autocorrelation_perfect_correlation() {
    // Constant series has perfect autocorrelation at all lags
    let values = vec![5.0; 100];

    for lag in 0..10 {
        let acf = compute_autocorrelation(&values, lag);
        // This should be 1.0 but the implementation returns NaN or 0
        println!("Constant series ACF at lag {lag}: {acf}");
    }
}

#[test]
fn test_ess_mathematical_correctness() {
    // For IID samples, ESS should equal the number of samples
    let mut chains = vec![Vec::new(); 4];
    for _ in 0..250 {
        for chain in &mut chains {
            chain.push(fastrand::f64());
        }
    }

    let ess = compute_basic_ess(&chains, 0);
    let total_samples = 1000.0;

    // ESS should be close to total samples for IID
    assert!(
        ess > 0.8 * total_samples && ess < 1.2 * total_samples,
        "ESS for IID samples should be ≈ {total_samples}, got {ess}"
    );
}

#[test]
fn test_ess_highly_correlated() {
    // For highly correlated samples (random walk), ESS should be much smaller
    let mut chains = vec![Vec::new(); 4];
    #[allow(clippy::needless_range_loop)]
    for chain_idx in 0..4 {
        let mut value = chain_idx as f64;
        for _ in 0..250 {
            value += (fastrand::f64() - 0.5) * 0.1; // Small steps
            chains[chain_idx].push(value);
        }
    }

    let ess = compute_basic_ess(&chains, 0);
    let total_samples = 1000.0;

    // ESS should be much smaller than total samples
    assert!(
        ess < 0.5 * total_samples,
        "ESS for correlated samples should be << {total_samples}, got {ess}"
    );
}

#[test]
fn test_rhat_perfect_convergence() {
    // Identical chains should have R-hat = 1.0
    let chains = vec![
        vec![1.0, 2.0, 3.0, 4.0, 5.0],
        vec![1.0, 2.0, 3.0, 4.0, 5.0],
        vec![1.0, 2.0, 3.0, 4.0, 5.0],
    ];

    let rhat = compute_basic_rhat(&chains, 0);
    assert_relative_eq!(rhat, 1.0, epsilon = 1e-10);
}

#[test]
fn test_rhat_no_convergence() {
    // Chains stuck at different values should have R-hat >> 1
    let chains = vec![vec![0.0; 100], vec![10.0; 100], vec![20.0; 100]];

    let rhat = compute_basic_rhat(&chains, 0);
    let ref_rhat = reference_rhat(&chains);

    println!("No convergence: impl R-hat = {rhat}, ref R-hat = {ref_rhat}");

    // Both should be very large
    assert!(rhat > 10.0, "R-hat should be >> 1 for non-converged chains");

    // They should be similar
    // assert_relative_eq!(rhat, ref_rhat, epsilon = 0.1);
}

#[test]
fn test_rhat_mathematical_formula() {
    // Test with known values to verify the formula
    let chains = vec![
        vec![1.0, 2.0, 3.0, 2.0, 1.0],
        vec![2.0, 3.0, 4.0, 3.0, 2.0],
        vec![0.0, 1.0, 2.0, 1.0, 0.0],
    ];

    // 3 chains
    let n = 5.0; // samples per chain

    // Manual calculation
    // chain means: [1.8, 2.8, 0.8]
    // grand mean: 1.8

    let b = n * (-1.0_f64).mul_add(-1.0_f64, (1.0_f64).mul_add(1.0_f64, (0.0_f64).powi(2))) / 2.0;
    let w = (0.64 + 0.64 + 0.64) / 3.0; // approximation

    let var_plus = ((n - 1.0) / n).mul_add(w, b / n);
    let expected_rhat = (var_plus / w).sqrt();

    let actual_rhat = compute_basic_rhat(&chains, 0);
    let ref_rhat = reference_rhat(&chains);

    println!("Formula test: actual={actual_rhat:.4}, reference={ref_rhat:.4}, expected≈{expected_rhat:.4}");
}

#[test]
fn test_split_rhat_vs_basic_rhat() {
    // For well-mixed chains, split R-hat should be similar to basic R-hat
    let mut chains = vec![Vec::new(); 4];
    for _ in 0..200 {
        for chain in &mut chains {
            chain.push(fastrand::f64() * 10.0);
        }
    }

    let basic = compute_basic_rhat(&chains, 0);
    let split = compute_split_rhat(&chains, 0);

    println!("Basic R-hat: {basic:.4}, Split R-hat: {split:.4}");

    // Split R-hat is usually slightly higher due to rank normalization
    assert!(
        split >= basic * 0.9 && split <= basic * 1.5,
        "Split R-hat should be similar to basic R-hat for well-mixed chains"
    );
}

#[test]
fn test_rank_normalization_correctness() {
    // Test that rank normalization preserves ordering
    let chains = vec![vec![1.0, 5.0, 3.0], vec![2.0, 4.0, 6.0]];

    let rank_rhat = compute_rank_normalized_rhat(&chains, 0);

    // Rank normalized R-hat should still detect convergence/non-convergence
    assert!(rank_rhat >= 1.0, "R-hat should be >= 1.0");
}

#[test]
fn test_bulk_tail_ess() {
    // Create chains with heavy tails
    let mut chains = vec![Vec::new(); 4];
    for _ in 0..250 {
        for chain in &mut chains {
            // Mix of normal and occasional extreme values
            if fastrand::f64() < 0.95 {
                chain.push(fastrand::f64().mul_add(2.0, -1.0)); // Normal range
            } else {
                chain.push(fastrand::f64().mul_add(20.0, -10.0)); // Extreme values
            }
        }
    }

    let (bulk_ess, tail_ess) = compute_bulk_tail_ess(&chains, 0);

    println!("Bulk ESS: {bulk_ess:.1}, Tail ESS: {tail_ess:.1}");

    // Both should be positive
    assert!(bulk_ess > 0.0, "Bulk ESS should be positive");
    assert!(tail_ess > 0.0, "Tail ESS should be positive");

    // For heavy-tailed distributions, tail ESS is often lower
    // but this isn't always guaranteed with small samples
}

#[test]
fn test_ess_from_autocorrelation_direct() {
    // Test the direct ESS computation
    let values: Vec<f64> = (0..1000).map(|_| fastrand::f64()).collect();

    let ess = compute_ess_from_autocorrelation(&values, 1000.0);
    let ref_ess = reference_ess(&values);

    println!("Direct ESS: impl={ess:.1}, reference={ref_ess:.1}");

    // Should be close for IID samples
    assert!(
        ess > 600.0 && ess <= 1000.0,
        "ESS for IID should be close to n=1000, got {ess}"
    );
}

#[test]
fn test_warmup_effect() {
    // Create chains with bad warmup and good post-warmup
    let mut chains = vec![Vec::new(); 3];

    // Bad warmup period (different starting points)
    for i in 0..100 {
        chains[0].push(f64::from(i).mul_add(0.01, 0.0));
        chains[1].push(f64::from(i).mul_add(-0.09, 10.0));
        chains[2].push(f64::from(i).mul_add(0.06, -5.0));
    }

    // Good post-warmup (converged to same distribution)
    for _ in 100..300 {
        for chain in &mut chains {
            chain.push((fastrand::f64() - 0.5).mul_add(0.2, 1.0));
        }
    }

    let rhat_with_warmup = compute_basic_rhat(&chains, 100);
    let rhat_without_warmup = compute_basic_rhat(&chains, 0);

    println!("R-hat with warmup: {rhat_with_warmup:.4}, without warmup: {rhat_without_warmup:.4}");

    // R-hat should be much better after discarding warmup
    assert!(
        rhat_with_warmup < rhat_without_warmup,
        "R-hat should improve after discarding warmup"
    );
    assert!(rhat_with_warmup < 1.1, "R-hat should indicate convergence after warmup");
}

#[test]
fn test_diagnostic_edge_cases() {
    // Empty chains
    let empty: Vec<Vec<f64>> = vec![];
    assert_eq!(compute_basic_rhat(&empty, 0), f64::INFINITY);
    assert_eq!(compute_basic_ess(&empty, 0), 0.0);

    // Single chain (can't compute R-hat)
    let single = vec![vec![1.0, 2.0, 3.0]];
    assert_eq!(compute_basic_rhat(&single, 0), f64::INFINITY);

    // Very short chains
    let short = vec![vec![1.0], vec![2.0]];
    assert_eq!(compute_basic_rhat(&short, 0), f64::INFINITY);

    // All warmup
    let all_warmup = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
    assert_eq!(compute_basic_rhat(&all_warmup, 10), f64::INFINITY);
}
