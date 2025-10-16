//! # Aleator Diagnostics: MCMC Convergence Analysis
//!
//! This crate provides unified convergence diagnostics for MCMC algorithms
//! that can be used by any MCMC sampler (Metropolis-Hastings, NUTS, HMC, etc.).
//!
//! Based on state-of-the-art methods from:
//! - Vehtari et al. (2021): Rank-normalized split R̂ and bulk/tail ESS
//! - Gelman & Rubin (1992): Original R̂ statistic
//!
//! # Design Philosophy
//!
//! Following the principle of simplicity, this crate provides pure functions
//! for analyzing MCMC chains. The diagnostics are:
//! - **Stateless**: No internal state or configuration
//! - **Pure**: No side effects, only computations
//! - **Composable**: Easy to integrate with any sampler
//! - **Robust**: Handle edge cases and numerical issues gracefully

mod autocorrelation;
mod ess;
mod rhat;

pub use autocorrelation::{compute_autocorrelation, compute_autocorrelation_fft};
pub use ess::{compute_basic_ess, compute_bulk_tail_ess, compute_ess_from_autocorrelation};
pub use rhat::{compute_basic_rhat, compute_rank_normalized_rhat, compute_split_rhat};

use aleator_linalg::ParameterVector;

/// Compute all standard convergence diagnostics for a set of chains.
///
/// Returns a struct containing:
/// - R̂ statistics (basic and rank-normalized)
/// - ESS (basic, bulk, and tail)
/// - Per-parameter diagnostics
#[allow(clippy::arithmetic_side_effects)]
#[allow(clippy::indexing_slicing)]
pub fn compute_all_diagnostics(chain_samples: &[Vec<ParameterVector>], warmup: usize) -> ChainDiagnostics {
    if chain_samples.is_empty() || chain_samples[0].is_empty() {
        return ChainDiagnostics::default();
    }

    let dimension = chain_samples[0][0].dim();
    let mut param_diagnostics = Vec::with_capacity(dimension);

    // Compute diagnostics for each parameter
    for param_idx in 0..dimension {
        // Extract parameter traces across all chains
        let param_chains: Vec<Vec<f64>> = chain_samples
            .iter()
            .map(|chain| {
                chain
                    .iter()
                    .filter_map(|sample| sample.as_slice().get(param_idx).copied())
                    .collect()
            })
            .collect();

        // Compute R̂ statistics
        let basic_rhat = compute_basic_rhat(&param_chains, warmup);
        let split_rhat = compute_split_rhat(&param_chains, warmup);

        // Compute ESS statistics
        let basic_ess = compute_basic_ess(&param_chains, warmup);
        let (bulk_ess, tail_ess) = compute_bulk_tail_ess(&param_chains, warmup);

        // Compute mean and std from post-warmup samples
        let all_samples: Vec<f64> = param_chains
            .iter()
            .flat_map(|chain| chain.iter().skip(warmup).copied())
            .collect();
        let mean = if all_samples.is_empty() {
            0.0
        } else {
            all_samples.iter().sum::<f64>() / all_samples.len() as f64
        };
        let std = if all_samples.len() <= 1 {
            0.0
        } else {
            let variance = all_samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (all_samples.len() - 1) as f64;
            variance.sqrt()
        };

        param_diagnostics.push(ParameterDiagnostics {
            parameter_index: param_idx,
            basic_rhat,
            split_rhat,
            basic_ess,
            bulk_ess,
            tail_ess,
            mean,
            std,
        });
    }

    // Compute summary statistics
    let max_rhat = param_diagnostics.iter().map(|d| d.split_rhat).fold(0.0, f64::max);

    let min_bulk_ess = param_diagnostics
        .iter()
        .map(|d| d.bulk_ess)
        .fold(f64::INFINITY, f64::min);

    let min_tail_ess = param_diagnostics
        .iter()
        .map(|d| d.tail_ess)
        .fold(f64::INFINITY, f64::min);

    // For single-parameter compatibility, use first parameter's values
    let (r_hat, ess) = if let Some(first) = param_diagnostics.first() {
        (first.split_rhat, first.bulk_ess)
    } else {
        (1.0, 0.0)
    };

    ChainDiagnostics {
        param_diagnostics,
        max_rhat,
        min_bulk_ess,
        min_tail_ess,
        num_chains: chain_samples.len(),
        samples_per_chain: chain_samples[0].len().saturating_sub(warmup),
        acceptance_rate: 0.0, // To be set by algorithm
        ess_per_second: 0.0,  // To be set if timing available
        divergences: 0,       // To be set by HMC/NUTS
        r_hat,
        ess,
    }
}

/// Complete diagnostics for a set of MCMC chains.
#[derive(Debug, Clone)]
pub struct ChainDiagnostics {
    /// Per-parameter diagnostics
    pub param_diagnostics: Vec<ParameterDiagnostics>,
    /// Maximum R̂ across all parameters (for quick convergence check)
    pub max_rhat: f64,
    /// Minimum bulk ESS across all parameters
    pub min_bulk_ess: f64,
    /// Minimum tail ESS across all parameters
    pub min_tail_ess: f64,
    /// Number of chains
    pub num_chains: usize,
    /// Number of post-warmup samples per chain
    pub samples_per_chain: usize,

    // Algorithm-specific fields (optional)
    /// Acceptance rate for Metropolis-Hastings
    pub acceptance_rate: f64,
    /// Effective samples per second (if timing info available)
    pub ess_per_second: f64,
    /// Number of divergent transitions (for HMC/NUTS)
    pub divergences: usize,

    // Simplified versions for single-parameter models
    /// Basic R-hat (for backward compatibility with MH)
    pub r_hat: f64,
    /// Basic ESS (for backward compatibility with MH)
    pub ess: f64,
}

impl Default for ChainDiagnostics {
    fn default() -> Self {
        Self {
            param_diagnostics: Vec::new(),
            max_rhat: f64::INFINITY,
            min_bulk_ess: 0.0,
            min_tail_ess: 0.0,
            num_chains: 0,
            samples_per_chain: 0,
            acceptance_rate: 0.0,
            ess_per_second: 0.0,
            divergences: 0,
            r_hat: 1.0,
            ess: 0.0,
        }
    }
}

impl ChainDiagnostics {
    /// Get mean ESS across all parameters.
    pub fn mean_ess(&self) -> f64 {
        if self.param_diagnostics.is_empty() {
            self.ess // Fall back to single-parameter value
        } else {
            self.param_diagnostics.iter().map(|d| d.bulk_ess).sum::<f64>() / self.param_diagnostics.len() as f64
        }
    }

    /// Get maximum R-hat across all parameters.
    pub fn max_rhat(&self) -> f64 {
        self.max_rhat
    }

    /// Check if chains have converged (R̂ < threshold).
    pub fn is_converged(&self, threshold: f64) -> bool {
        self.max_rhat < threshold
    }
    /// Compute diagnostics from simple f64 chains (single parameter).
    ///
    /// This is for backward compatibility with algorithms that track
    /// a single scalar value per sample.
    #[allow(clippy::arithmetic_side_effects)]
    #[allow(clippy::indexing_slicing)] // Bounds checked above
    pub fn compute(chains: &[Vec<f64>]) -> Self {
        let first_chain = chains.first();
        if first_chain.is_none() || first_chain.is_none_or(Vec::is_empty) {
            return Self::default();
        }

        // Compute split R-hat and ESS
        let r_hat = compute_split_rhat(chains, 0);
        let (bulk_ess, tail_ess) = compute_bulk_tail_ess(chains, 0);

        // Compute mean and std
        let all_samples: Vec<f64> = chains.iter().flatten().copied().collect();
        let mean = if all_samples.is_empty() {
            0.0
        } else {
            all_samples.iter().sum::<f64>() / all_samples.len() as f64
        };
        let std = if all_samples.len() <= 1 {
            0.0
        } else {
            let variance = all_samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (all_samples.len() - 1) as f64;
            variance.sqrt()
        };

        Self {
            param_diagnostics: vec![ParameterDiagnostics {
                parameter_index: 0,
                basic_rhat: compute_basic_rhat(chains, 0),
                split_rhat: r_hat,
                basic_ess: compute_basic_ess(chains, 0),
                bulk_ess,
                tail_ess,
                mean,
                std,
            }],
            max_rhat: r_hat,
            min_bulk_ess: bulk_ess,
            min_tail_ess: tail_ess,
            num_chains: chains.len(),
            samples_per_chain: first_chain.map_or(0, Vec::len),
            acceptance_rate: 0.0, // To be set by algorithm
            ess_per_second: 0.0,  // To be set if timing available
            divergences: 0,       // To be set by HMC/NUTS
            r_hat,
            ess: bulk_ess,
        }
    }

    /// Check if chains have converged based on standard thresholds.
    ///
    /// Default thresholds:
    /// - R̂ < 1.01 (very strict)
    /// - Bulk ESS > 100 * `num_chains`
    /// - Tail ESS > 100 * `num_chains`
    pub fn has_converged(&self) -> bool {
        self.has_converged_with_thresholds(1.01, 100.0, 100.0)
    }

    /// Check convergence with custom thresholds.
    pub fn has_converged_with_thresholds(
        &self,
        max_rhat: f64,
        min_ess_per_chain: f64,
        min_tail_ess_per_chain: f64,
    ) -> bool {
        let min_bulk_ess = min_ess_per_chain * self.num_chains as f64;
        let min_tail_ess = min_tail_ess_per_chain * self.num_chains as f64;

        self.max_rhat <= max_rhat && self.min_bulk_ess >= min_bulk_ess && self.min_tail_ess >= min_tail_ess
    }

    /// Get a summary string of the diagnostics.
    pub fn summary(&self) -> String {
        format!(
            "Chains: {}, Samples/chain: {}, Max R̂: {:.3}, Min Bulk ESS: {:.0}, Min Tail ESS: {:.0}",
            self.num_chains, self.samples_per_chain, self.max_rhat, self.min_bulk_ess, self.min_tail_ess
        )
    }
}

/// Diagnostics for a single parameter.
#[derive(Debug, Clone)]
pub struct ParameterDiagnostics {
    /// Index of the parameter
    pub parameter_index: usize,
    /// Basic R̂ statistic (Gelman-Rubin)
    pub basic_rhat: f64,
    /// Split rank-normalized R̂ (Vehtari et al. 2021)
    pub split_rhat: f64,
    /// Basic effective sample size
    pub basic_ess: f64,
    /// Bulk ESS (central 90% of distribution)
    pub bulk_ess: f64,
    /// Tail ESS (5% and 95% quantiles)
    pub tail_ess: f64,
    /// Posterior mean
    pub mean: f64,
    /// Posterior standard deviation
    pub std: f64,
}

impl ParameterDiagnostics {
    /// Check if this parameter has converged.
    pub fn has_converged(&self) -> bool {
        self.split_rhat <= 1.01 && self.bulk_ess >= 400.0 && self.tail_ess >= 400.0
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used, clippy::indexing_slicing)]
    use super::*;

    #[test]
    fn test_compute_all_diagnostics() {
        // Create test chains with known properties
        let chain1: Vec<ParameterVector> = (0..1000)
            .map(|i| ParameterVector::from_slice(&[f64::from(i) * 0.001, 1.0]))
            .collect();

        let chain2: Vec<ParameterVector> = (0..1000)
            .map(|i| ParameterVector::from_slice(&[f64::from(i).mul_add(0.001, 0.5), 1.0]))
            .collect();

        let chains = vec![chain1, chain2];
        let diagnostics = compute_all_diagnostics(&chains, 100);

        // Check that we get diagnostics for 2 parameters
        assert_eq!(diagnostics.param_diagnostics.len(), 2);
        assert_eq!(diagnostics.num_chains, 2);
        assert_eq!(diagnostics.samples_per_chain, 900);

        // Parameter 1 should have poor convergence (different chains)
        assert!(diagnostics.param_diagnostics[0].split_rhat > 1.0);

        // Parameter 2 should have good convergence (identical values)
        assert!(diagnostics.param_diagnostics[1].split_rhat <= 1.01);
    }

    #[test]
    fn test_convergence_check() {
        let mut diagnostics = ChainDiagnostics {
            max_rhat: 1.005,
            min_bulk_ess: 500.0,
            min_tail_ess: 450.0,
            num_chains: 4,
            ..Default::default()
        };

        assert!(diagnostics.has_converged());

        // Test with poor convergence
        diagnostics.max_rhat = 1.5;
        assert!(!diagnostics.has_converged());
    }
}
