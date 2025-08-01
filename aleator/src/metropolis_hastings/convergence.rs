//! Convergence diagnostics for MCMC chains.
//!
//! This module implements state-of-the-art convergence diagnostics based on
//! Vehtari et al. (2021) including rank-normalized split R̂ and bulk/tail ESS.
//!
//! # Design Philosophy
//!
//! Following the principle of simplicity, this module provides pure functions
//! for analyzing MCMC chains. It does not implement early stopping or modify
//! the sampling process. Users can compose these diagnostics with sampling
//! as needed (see `examples/adaptive_sampling.rs`).
//!
//! The implementation prioritizes:
//! 1. **Mathematical Correctness**: Proper rank normalization handles heavy tails
//! 2. **Simplicity**: Pure functions with no side effects or state
//! 3. **Composability**: Easy to use with any MCMC implementation
//!
//! # References
//!
//! Vehtari, A., Gelman, A., Simpson, D., Carpenter, B., & Bürkner, P. C. (2021).
//! Rank-normalization, folding, and localization: An improved R̂ for assessing
//! convergence of MCMC. Bayesian Analysis, 16(2), 667-718.

use tracing::trace;

/// Compute rank-normalized split R̂ statistic.
///
/// This is the state-of-the-art convergence diagnostic that handles
/// heavy-tailed distributions and detects lack of mixing.
pub fn compute_split_rhat(chains: &[Vec<f64>], warmup: usize) -> f64 {
    if chains.is_empty() {
        return f64::INFINITY;
    }

    let first_chain_len = chains.first().map_or(0, Vec::len);
    if first_chain_len <= warmup {
        return f64::INFINITY;
    }

    // Extract post-warmup samples
    let post_warmup_chains: Vec<Vec<f64>> = chains
        .iter()
        .filter_map(|chain| chain.get(warmup..).map(<[f64]>::to_vec))
        .collect();

    // Split each chain in half
    let mut split_chains = Vec::new();
    for chain in &post_warmup_chains {
        let mid = chain.len() / 2;
        if mid == 0 {
            return f64::INFINITY;
        }
        if let (Some(first_half), Some(second_half)) = (chain.get(..mid), chain.get(mid..)) {
            split_chains.push(first_half);
            split_chains.push(second_half);
        }
    }

    // Rank normalize across all split chains
    let ranks = rank_normalize_chains(&split_chains);

    // Compute regular R̂
    let regular_rhat = compute_rhat_from_ranks(&ranks);

    // Compute folded R̂ (for detecting chains stuck in different modes)
    let folded_ranks = fold_ranks(&ranks);
    let folded_rhat = compute_rhat_from_ranks(&folded_ranks);

    trace!(
        regular_rhat = regular_rhat,
        folded_rhat = folded_rhat,
        "Split R-hat components"
    );

    // Return maximum of regular and folded
    regular_rhat.max(folded_rhat)
}

/// Rank normalize a set of chains.
///
/// Converts values to fractional ranks in [0, 1], handling ties properly.
/// This transformation makes the diagnostic robust to heavy-tailed distributions.
fn rank_normalize_chains(chains: &[&[f64]]) -> Vec<Vec<f64>> {
    if chains.is_empty() {
        return vec![];
    }

    let first_chain_len = chains.first().map_or(0, |c| c.len());
    if first_chain_len == 0 {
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

    // Assign ranks, handling ties
    let n = all_values.len() as f64;
    let mut ranks = vec![vec![0.0; first_chain_len]; chains.len()];

    let mut i = 0;
    while i < all_values.len() {
        let Some(&(value, _, _)) = all_values.get(i) else {
            break;
        };

        // Find all ties
        let mut j = i;
        while j < all_values.len() {
            if let Some(&(val, _, _)) = all_values.get(j) {
                if (val - value).abs() < f64::EPSILON {
                    j = j.saturating_add(1);
                } else {
                    break;
                }
            } else {
                break;
            }
        }

        // Average rank for ties
        // Calculate average rank safely
        let sum = i.saturating_add(j).saturating_sub(1) as f64;
        let avg_rank = sum / 2.0 / (n - 1.0);

        // Assign ranks
        for item in all_values.iter().take(j).skip(i) {
            let (_, chain_idx, pos) = *item;
            if let Some(chain_ranks) = ranks.get_mut(chain_idx) {
                if let Some(rank_slot) = chain_ranks.get_mut(pos) {
                    *rank_slot = avg_rank;
                }
            }
        }

        i = j;
    }

    ranks
}

/// Fold ranks around 0.5 to detect chains stuck in different modes.
fn fold_ranks(ranks: &[Vec<f64>]) -> Vec<Vec<f64>> {
    ranks
        .iter()
        .map(|chain| chain.iter().map(|&r| (r - 0.5).abs()).collect())
        .collect()
}

/// Compute R̂ from rank-normalized chains.
fn compute_rhat_from_ranks(chains: &[Vec<f64>]) -> f64 {
    let n_chains = chains.len();

    if n_chains < 2 {
        return f64::INFINITY;
    }

    let n_samples = chains.first().map_or(0, Vec::len);
    if n_samples < 2 {
        return f64::INFINITY;
    }

    // Chain means
    let chain_means: Vec<f64> = chains
        .iter()
        .map(|chain| chain.iter().sum::<f64>() / n_samples as f64)
        .collect();

    // Overall mean
    let overall_mean = chain_means.iter().sum::<f64>() / n_chains as f64;

    // Between-chain variance
    let b = n_samples as f64
        * chain_means
            .iter()
            .map(|&mean| (mean - overall_mean).powi(2))
            .sum::<f64>()
        / (n_chains.saturating_sub(1)) as f64;

    // Within-chain variance
    let w = chains
        .iter()
        .zip(&chain_means)
        .map(|(chain, &chain_mean)| {
            chain.iter().map(|&x| (x - chain_mean).powi(2)).sum::<f64>() / (n_samples.saturating_sub(1)) as f64
        })
        .sum::<f64>()
        / n_chains as f64;

    if w <= f64::EPSILON {
        // If within-chain variance is zero but between-chain variance is not,
        // chains are stuck at different values - not converged!
        if b > f64::EPSILON {
            return f64::INFINITY;
        }
        return 1.0;
    }

    // Pooled variance estimate
    let var_plus = ((n_samples.saturating_sub(1)) as f64).mul_add(w, b) / n_samples as f64;

    // R̂
    (var_plus / w).sqrt().max(1.0)
}

/// Compute bulk and tail effective sample sizes.
///
/// - Bulk ESS: For the central 90% of the distribution
/// - Tail ESS: For the 5% and 95% quantiles
pub fn compute_bulk_tail_ess(chains: &[Vec<f64>], warmup: usize) -> (f64, f64) {
    if chains.is_empty() {
        return (0.0, 0.0);
    }

    let first_chain_len = chains.first().map_or(0, Vec::len);
    if first_chain_len <= warmup {
        return (0.0, 0.0);
    }

    // Extract post-warmup samples
    let post_warmup_chains: Vec<&[f64]> = chains.iter().filter_map(|chain| chain.get(warmup..)).collect();

    // Rank normalize for bulk ESS
    let ranks = rank_normalize_chains(&post_warmup_chains);
    let bulk_ess = compute_ess_from_ranks(&ranks);

    // For tail ESS, transform ranks to emphasize tails
    let tail_ranks: Vec<Vec<f64>> = ranks
        .iter()
        .map(|chain| {
            chain
                .iter()
                .map(|&r| {
                    // Transform to emphasize tails
                    if r <= 0.05 {
                        r / 0.05 * 0.5
                    } else if r >= 0.95 {
                        ((r - 0.95) / 0.05).mul_add(0.5, 0.5)
                    } else {
                        0.5
                    }
                })
                .collect()
        })
        .collect();

    let tail_ess = compute_ess_from_ranks(&tail_ranks);

    (bulk_ess, tail_ess)
}

/// Compute ESS from rank-normalized chains using autocorrelation.
fn compute_ess_from_ranks(chains: &[Vec<f64>]) -> f64 {
    if chains.is_empty() {
        return 0.0;
    }

    let n_chains = chains.len() as f64;
    let n_samples = chains.first().map_or(0, Vec::len) as f64;
    if n_samples == 0.0 {
        return 0.0;
    }

    let total_samples = n_chains * n_samples;

    // Pool chains for autocorrelation estimation
    let pooled: Vec<f64> = chains.iter().flatten().copied().collect();

    // Compute autocorrelations up to lag = n_samples / 4
    let max_lag = (n_samples / 4.0) as usize;
    let mut sum_autocorr = 1.0; // lag 0

    for lag in 1..=max_lag {
        let autocorr = compute_autocorrelation(&pooled, lag);

        // Stop at first negative autocorrelation
        if autocorr < 0.0 {
            break;
        }

        sum_autocorr += 2.0 * autocorr;
    }

    total_samples / sum_autocorr
}

/// Compute autocorrelation at given lag.
fn compute_autocorrelation(values: &[f64], lag: usize) -> f64 {
    if lag >= values.len() {
        return 0.0;
    }

    let n = values.len().saturating_sub(lag);
    let mean = values.iter().sum::<f64>() / values.len() as f64;

    let mut cov = 0.0;
    let mut var = 0.0;

    for i in 0..n {
        let Some(&val1) = values.get(i) else {
            continue;
        };
        let Some(&val2) = values.get(i.saturating_add(lag)) else {
            continue;
        };
        let x1 = val1 - mean;
        let x2 = val2 - mean;
        cov += x1 * x2;
        var += x1 * x1;
    }

    cov / var
}

#[cfg(test)]
mod tests {
    #![allow(clippy::indexing_slicing)]

    use super::*;

    #[test]
    fn test_rank_normalization() {
        let chains = [vec![1.0, 2.0, 3.0, 4.0], vec![1.5, 2.5, 3.5, 4.5]];

        let chain_refs: Vec<&[f64]> = chains.iter().map(std::vec::Vec::as_slice).collect();
        let ranks = rank_normalize_chains(&chain_refs);

        // Check that ranks are in [0, 1]
        for chain_ranks in &ranks {
            for &rank in chain_ranks {
                assert!((0.0..=1.0).contains(&rank));
            }
        }

        // Check that lowest value has rank 0 and highest has rank 1
        assert!((ranks[0][0] - 0.0).abs() < 1e-10);
        assert!((ranks[1][3] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_split_rhat_converged() {
        // Well-mixed chains
        let chains = vec![vec![1.0; 1000], vec![1.0; 1000], vec![1.0; 1000], vec![1.0; 1000]];

        let rhat = compute_split_rhat(&chains, 0);
        assert!(rhat <= 1.01);
    }

    #[test]
    fn test_split_rhat_not_converged() {
        // Chains stuck in different values
        let chains = vec![vec![0.0; 1000], vec![1.0; 1000], vec![0.0; 1000], vec![1.0; 1000]];

        let rhat = compute_split_rhat(&chains, 0);
        assert!(rhat > 1.1, "R-hat was {rhat} but expected > 1.1");
    }
}
