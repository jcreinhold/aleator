//! Effective Sample Size (ESS) diagnostics.
//!
//! Implements various ESS calculations for MCMC diagnostics:
//! - Basic ESS using autocorrelation
//! - Bulk ESS (central 90% of distribution)
//! - Tail ESS (5% and 95% quantiles)

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]

use super::autocorrelation::compute_autocorrelation;

/// Compute basic effective sample size.
///
/// Uses autocorrelation to estimate the number of independent samples.
///
/// # Arguments
/// * `chains` - Vector of chains, each containing samples for a single parameter
/// * `warmup` - Number of warmup samples to discard from each chain
///
/// # Returns
/// Estimated number of effective independent samples
pub fn compute_basic_ess(chains: &[Vec<f64>], warmup: usize) -> f64 {
    if chains.is_empty() {
        return 0.0;
    }

    // Extract post-warmup samples
    let post_warmup: Vec<&[f64]> = chains.iter().filter_map(|chain| chain.get(warmup..)).collect();

    if post_warmup.is_empty() {
        return 0.0;
    }

    let n_chains = post_warmup.len() as f64;
    let n_samples = post_warmup[0].len() as f64;

    if n_samples == 0.0 {
        return 0.0;
    }

    let total_samples = n_chains * n_samples;

    // Pool all chains together
    let pooled: Vec<f64> = post_warmup.iter().flat_map(|chain| chain.iter().copied()).collect();

    compute_ess_from_autocorrelation(&pooled, total_samples)
}

/// Compute bulk and tail effective sample sizes.
///
/// Based on Vehtari et al. (2021):
/// - Bulk ESS: For the central 90% of the distribution
/// - Tail ESS: For the 5% and 95% quantiles
///
/// # Returns
/// Tuple of (`bulk_ess`, `tail_ess`)
pub fn compute_bulk_tail_ess(chains: &[Vec<f64>], warmup: usize) -> (f64, f64) {
    if chains.is_empty() {
        return (0.0, 0.0);
    }

    // Extract post-warmup samples
    let post_warmup: Vec<&[f64]> = chains.iter().filter_map(|chain| chain.get(warmup..)).collect();

    if post_warmup.is_empty() {
        return (0.0, 0.0);
    }

    // Rank normalize for bulk ESS
    let ranks = rank_normalize_for_ess(&post_warmup);
    let bulk_ess = compute_ess_from_ranks(&ranks);

    // Transform ranks to emphasize tails
    let tail_ranks = transform_ranks_for_tails(&ranks);
    let tail_ess = compute_ess_from_ranks(&tail_ranks);

    (bulk_ess, tail_ess)
}

/// Compute ESS from autocorrelation function.
///
/// # Arguments
/// * `values` - Pooled samples from all chains
/// * `total_samples` - Total number of samples across all chains
pub fn compute_ess_from_autocorrelation(values: &[f64], total_samples: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }

    // Compute autocorrelations up to lag = n/4
    let max_lag = values.len() / 4;
    let mut sum_autocorr = 1.0; // lag 0

    for lag in 1..=max_lag {
        let autocorr = compute_autocorrelation(values, lag);

        // Stop at first negative autocorrelation (Geyer's initial monotone sequence)
        if autocorr < 0.0 {
            break;
        }

        sum_autocorr += 2.0 * autocorr;
    }

    total_samples / sum_autocorr
}

/// Rank normalize chains for ESS computation.
fn rank_normalize_for_ess(chains: &[&[f64]]) -> Vec<Vec<f64>> {
    if chains.is_empty() {
        return vec![];
    }

    let chain_length = chains[0].len();
    if chain_length == 0 {
        return vec![];
    }

    // Collect all values with chain and position info
    let mut all_values = Vec::new();
    for (chain_idx, chain) in chains.iter().enumerate() {
        for (pos, &value) in chain.iter().enumerate() {
            all_values.push((value, chain_idx, pos));
        }
    }

    // Sort by value
    all_values.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    // Initialize ranks
    let n = all_values.len() as f64;
    let mut ranks = vec![vec![0.0; chain_length]; chains.len()];

    // Assign ranks
    for (i, &(_, chain_idx, pos)) in all_values.iter().enumerate() {
        ranks[chain_idx][pos] = i as f64 / (n - 1.0);
    }

    ranks
}

/// Transform ranks to emphasize tails for tail ESS computation.
fn transform_ranks_for_tails(ranks: &[Vec<f64>]) -> Vec<Vec<f64>> {
    ranks
        .iter()
        .map(|chain| {
            chain
                .iter()
                .map(|&r| {
                    if r <= 0.05 {
                        // Lower tail: map [0, 0.05] to [0, 0.5]
                        r / 0.05 * 0.5
                    } else if r >= 0.95 {
                        // Upper tail: map [0.95, 1] to [0.5, 1]
                        ((r - 0.95) / 0.05).mul_add(0.5, 0.5)
                    } else {
                        // Middle: compress to 0.5
                        0.5
                    }
                })
                .collect()
        })
        .collect()
}

/// Compute ESS from rank-normalized chains.
fn compute_ess_from_ranks(chains: &[Vec<f64>]) -> f64 {
    if chains.is_empty() {
        return 0.0;
    }

    let n_chains = chains.len() as f64;
    let n_samples = chains[0].len() as f64;

    if n_samples == 0.0 {
        return 0.0;
    }

    let total_samples = n_chains * n_samples;

    // Pool chains
    let pooled: Vec<f64> = chains.iter().flat_map(|chain| chain.iter().copied()).collect();

    compute_ess_from_autocorrelation(&pooled, total_samples)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::needless_range_loop)]
    use super::*;

    #[test]
    fn test_basic_ess() {
        // Independent samples should have ESS ≈ total samples
        let chains = vec![vec![1.0, 2.0, 3.0, 4.0, 5.0], vec![6.0, 7.0, 8.0, 9.0, 10.0]];

        let ess = compute_basic_ess(&chains, 0);

        // Should be positive for any valid chains
        assert!(ess > 0.0, "ESS should be positive, got {ess}");
    }

    #[test]
    fn test_bulk_tail_ess() {
        // Create chains with normal-like distribution
        let mut chains = vec![Vec::new(); 3];
        for i in 0..100 {
            for chain in &mut chains {
                // Add some noise to make them different
                chain.push(f64::from(i).mul_add(0.01, fastrand::f64() * 0.1));
            }
        }

        let (bulk_ess, tail_ess) = compute_bulk_tail_ess(&chains, 0);

        // Both should be positive
        assert!(bulk_ess > 0.0, "Bulk ESS should be positive");
        assert!(tail_ess > 0.0, "Tail ESS should be positive");

        // Note: Bulk ESS is not always >= tail ESS for small samples
        // Just check they're both reasonable
    }

    #[test]
    fn test_ess_with_warmup() {
        let chains = vec![
            vec![0.0; 50], // warmup
            vec![0.0; 50], // warmup
        ];

        // Append actual samples
        let mut chains = chains;
        for chain in &mut chains {
            for i in 0..50 {
                chain.push(f64::from(i));
            }
        }

        let ess_with_warmup = compute_basic_ess(&chains, 50);
        let ess_without_warmup = compute_basic_ess(&chains, 0);

        // ESS should be different with/without warmup
        assert!((ess_with_warmup - ess_without_warmup).abs() > 0.1);
    }
}
