//! R-hat convergence diagnostics.
//!
//! Implements various R-hat statistics for assessing MCMC convergence:
//! - Basic R-hat (Gelman-Rubin)
//! - Split R-hat
//! - Rank-normalized R-hat (Vehtari et al. 2021)

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::needless_range_loop)]

use tracing::trace;

/// Compute basic R̂ statistic (Gelman-Rubin).
///
/// This is the classical convergence diagnostic that compares
/// within-chain and between-chain variance.
///
/// # Arguments
/// * `chains` - Vector of chains, each containing samples for a single parameter
/// * `warmup` - Number of warmup samples to discard from each chain
///
/// # Returns
/// R̂ value where:
/// - R̂ ≈ 1.0 indicates convergence
/// - R̂ > 1.1 suggests more sampling needed
/// - R̂ = ∞ for invalid input
pub fn compute_basic_rhat(chains: &[Vec<f64>], warmup: usize) -> f64 {
    if chains.len() < 2 {
        return f64::INFINITY;
    }

    // Extract post-warmup samples
    let post_warmup: Vec<&[f64]> = chains.iter().filter_map(|chain| chain.get(warmup..)).collect();

    if post_warmup.len() < 2 {
        return f64::INFINITY;
    }

    let n_chains = post_warmup.len();
    let n_samples = post_warmup[0].len();

    if n_samples < 2 {
        return f64::INFINITY;
    }

    // Compute chain means
    let chain_means: Vec<f64> = post_warmup
        .iter()
        .map(|chain| chain.iter().sum::<f64>() / n_samples as f64)
        .collect();

    // Overall mean
    let overall_mean = chain_means.iter().sum::<f64>() / n_chains as f64;

    // Between-chain variance
    let between_variance = n_samples as f64
        * chain_means
            .iter()
            .map(|&mean| (mean - overall_mean).powi(2))
            .sum::<f64>()
        / (n_chains - 1) as f64;

    // Within-chain variance
    let within_variance = post_warmup
        .iter()
        .zip(&chain_means)
        .map(|(chain, &chain_mean)| {
            chain.iter().map(|&x| (x - chain_mean).powi(2)).sum::<f64>() / (n_samples - 1) as f64
        })
        .sum::<f64>()
        / n_chains as f64;

    if within_variance <= f64::EPSILON {
        return if between_variance > f64::EPSILON {
            f64::INFINITY
        } else {
            1.0
        };
    }

    // Pooled variance estimate
    let var_plus = ((n_samples - 1) as f64).mul_add(within_variance, between_variance) / n_samples as f64;

    // R̂
    (var_plus / within_variance).sqrt().max(1.0)
}

/// Compute rank-normalized split R̂ statistic.
///
/// This is the state-of-the-art convergence diagnostic that handles
/// heavy-tailed distributions and detects lack of mixing.
///
/// Based on Vehtari et al. (2021).
pub fn compute_split_rhat(chains: &[Vec<f64>], warmup: usize) -> f64 {
    if chains.is_empty() {
        return f64::INFINITY;
    }

    // Extract post-warmup samples
    let post_warmup: Vec<Vec<f64>> = chains
        .iter()
        .filter_map(|chain| chain.get(warmup..).map(<[f64]>::to_vec))
        .collect();

    if post_warmup.len() < 2 {
        return f64::INFINITY;
    }

    // Split each chain in half
    let mut split_chains = Vec::new();
    for chain in &post_warmup {
        let mid = chain.len() / 2;
        if mid == 0 {
            return f64::INFINITY;
        }
        split_chains.push(&chain[..mid]);
        split_chains.push(&chain[mid..]);
    }

    // Rank normalize and compute R̂
    let ranks = rank_normalize_chains(&split_chains);
    let regular_rhat = compute_rhat_from_ranks(&ranks);

    // Compute folded R̂ for detecting multimodality
    let folded_ranks = fold_ranks(&ranks);
    let folded_rhat = compute_rhat_from_ranks(&folded_ranks);

    trace!("Split R-hat: regular={:.3}, folded={:.3}", regular_rhat, folded_rhat);

    // Return maximum
    regular_rhat.max(folded_rhat)
}

/// Compute rank-normalized R̂ without splitting chains.
///
/// Useful when chains are already short or when you want
/// to preserve chain structure.
pub fn compute_rank_normalized_rhat(chains: &[Vec<f64>], warmup: usize) -> f64 {
    // Extract post-warmup samples
    let post_warmup: Vec<&[f64]> = chains.iter().filter_map(|chain| chain.get(warmup..)).collect();

    if post_warmup.len() < 2 {
        return f64::INFINITY;
    }

    let ranks = rank_normalize_chains(&post_warmup);
    compute_rhat_from_ranks(&ranks)
}

/// Rank normalize a set of chains.
///
/// Converts values to fractional ranks in [0, 1], handling ties properly.
fn rank_normalize_chains(chains: &[&[f64]]) -> Vec<Vec<f64>> {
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

    // Assign ranks, handling ties
    let mut i = 0;
    while i < all_values.len() {
        let value = all_values[i].0;

        // Find all ties
        let mut j = i;
        while j < all_values.len() && (all_values[j].0 - value).abs() < f64::EPSILON {
            j += 1;
        }

        // Average rank for ties
        let avg_rank = (i + j - 1) as f64 / 2.0 / (n - 1.0);

        // Assign ranks
        for k in i..j {
            let (_, chain_idx, pos) = all_values[k];
            ranks[chain_idx][pos] = avg_rank;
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

    let n_samples = chains[0].len();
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
        / (n_chains - 1) as f64;

    // Within-chain variance
    let w = chains
        .iter()
        .zip(&chain_means)
        .map(|(chain, &chain_mean)| {
            chain.iter().map(|&x| (x - chain_mean).powi(2)).sum::<f64>() / (n_samples - 1) as f64
        })
        .sum::<f64>()
        / n_chains as f64;

    if w <= f64::EPSILON {
        return if b > f64::EPSILON { f64::INFINITY } else { 1.0 };
    }

    // Pooled variance estimate
    let var_plus = ((n_samples - 1) as f64).mul_add(w, b) / n_samples as f64;

    // R̂
    (var_plus / w).sqrt().max(1.0)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::needless_range_loop)]
    use super::*;

    #[test]
    fn test_basic_rhat_converged() {
        // Well-mixed chains with same distribution
        let chains = vec![
            vec![1.0, 1.1, 0.9, 1.0, 1.05, 0.95],
            vec![0.95, 1.05, 1.0, 0.9, 1.1, 1.0],
            vec![1.05, 0.95, 1.0, 1.1, 0.9, 1.0],
        ];

        let rhat = compute_basic_rhat(&chains, 0);
        assert!(rhat < 1.1, "Expected R-hat < 1.1, got {rhat}");
    }

    #[test]
    fn test_basic_rhat_not_converged() {
        // Chains stuck at different values
        let chains = vec![vec![0.0; 100], vec![1.0; 100], vec![2.0; 100]];

        let rhat = compute_basic_rhat(&chains, 0);
        assert!(rhat > 1.5, "Expected R-hat > 1.5, got {rhat}");
    }

    #[test]
    fn test_rank_normalization() {
        let chains: Vec<&[f64]> = vec![&[1.0, 2.0, 3.0], &[1.5, 2.5, 3.5]];

        let ranks = rank_normalize_chains(&chains);

        // Check ranks are in [0, 1]
        for chain in &ranks {
            for &rank in chain {
                assert!((0.0..=1.0).contains(&rank));
            }
        }

        // Lowest value should have rank 0
        assert!((ranks[0][0] - 0.0).abs() < 1e-10);
        // Highest value should have rank 1
        assert!((ranks[1][2] - 1.0).abs() < 1e-10);
    }
}
