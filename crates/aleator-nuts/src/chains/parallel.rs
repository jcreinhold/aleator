//! Parallel chain execution for NUTS sampling.
//!
//! This module provides efficient parallel execution of multiple NUTS chains
//! for improved exploration and convergence diagnostics.
//!
//! # Design Rationale
//!
//! We chose thread-based parallelism over async/await because:
//! - NUTS sampling is CPU-bound, not I/O-bound
//! - Thread-scoped execution provides safe borrowing without Arc overhead
//! - Direct OS thread mapping gives predictable performance
//!
//! The dispersed initialization strategy improves exploration by starting
//! chains from different regions of parameter space, reducing the chance
//! of missing important modes.

#![allow(clippy::arithmetic_side_effects)]

use crate::{
    config::NutsConfig,
    dynamics::LogProbabilityModel,
    error::NutsResult,
    trajectory::{NutsSampler, NutsSamplingResults},
};
use aleator_diagnostics::{compute_bulk_tail_ess, compute_split_rhat};
use aleator_linalg::ParameterVector;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use tracing::{debug, info};

/// Configuration for parallel NUTS chains.
#[derive(Clone, Debug)]
pub struct ParallelNutsConfig {
    /// Number of parallel chains to run
    pub num_chains: usize,
    /// Configuration for each NUTS sampler
    pub nuts_config: NutsConfig,
    /// Number of warmup iterations per chain
    pub num_warmup: usize,
    /// Number of samples per chain after warmup
    pub num_samples: usize,
    /// Whether to use different initial positions for each chain
    pub dispersed_initialization: bool,
}

impl Default for ParallelNutsConfig {
    fn default() -> Self {
        Self {
            num_chains: 4,
            nuts_config: NutsConfig::default(),
            num_warmup: 1000,
            num_samples: 1000,
            dispersed_initialization: true,
        }
    }
}

/// Results from parallel NUTS sampling.
#[derive(Debug)]
pub struct ParallelNutsResults {
    /// Results from each chain
    pub chain_results: Vec<NutsSamplingResults>,
    /// R-hat statistics for convergence diagnostics
    pub rhat_statistics: Option<Vec<f64>>,
    /// Effective sample sizes across chains
    pub effective_sample_sizes: Option<Vec<f64>>,
}

/// Run multiple NUTS chains in parallel.
///
/// This function executes multiple NUTS chains concurrently using thread-level
/// parallelism. Each chain runs independently with its own random seed and
/// (optionally) different initial positions.
///
/// # Arguments
///
/// * `model` - The log probability model to sample from
/// * `initial_position` - Starting position (will be perturbed for each chain if dispersed)
/// * `config` - Parallel chain configuration
///
/// # Returns
///
/// Combined results from all chains with convergence diagnostics
///
/// # Errors
///
/// Returns an error if:
/// - Any of the NUTS chains fail during sampling
/// - The model evaluation returns invalid values
/// - Thread spawning or joining fails
#[allow(clippy::needless_pass_by_value)]
pub fn run_parallel_nuts(
    model: Arc<dyn LogProbabilityModel + Send + Sync>,
    initial_position: ParameterVector,
    config: ParallelNutsConfig,
) -> NutsResult<ParallelNutsResults> {
    info!(
        "Starting {} parallel NUTS chains with {} warmup and {} samples each",
        config.num_chains, config.num_warmup, config.num_samples
    );

    let progress = Arc::new(AtomicUsize::new(0));
    let total_iterations = config.num_chains * (config.num_warmup + config.num_samples);
    let dimension = initial_position.dim();

    // Generate initial positions for each chain
    let initial_positions = if config.dispersed_initialization {
        generate_dispersed_positions(&initial_position, config.num_chains, config.nuts_config.seed)
    } else {
        vec![initial_position; config.num_chains]
    };

    // Run chains in parallel using scoped threads
    let chain_results = thread::scope(|s| -> NutsResult<Vec<_>> {
        let mut handles = Vec::with_capacity(config.num_chains);

        // Spawn a thread for each chain
        for (chain_id, init_pos) in initial_positions.into_iter().enumerate() {
            let config_clone = config.clone();
            let progress_clone = Arc::clone(&progress);
            let model_clone = Arc::clone(&model);

            let handle = s.spawn(move || -> NutsResult<NutsSamplingResults> {
                debug!("Starting chain {}", chain_id);

                // Create chain-specific configuration with different step sizes
                let mut chain_config = config_clone.nuts_config.clone();

                // Derive chain-specific seed from base seed to ensure different but reproducible chains
                if let Some(base_seed) = chain_config.seed {
                    chain_config.seed = Some(base_seed.wrapping_add(chain_id as u64));
                }

                // Vary initial step size slightly between chains for better exploration
                let step_size_multiplier = 1.0
                    + 0.2 * ((chain_id as f64) - (config_clone.num_chains as f64 / 2.0))
                        / (config_clone.num_chains as f64);
                chain_config.initial_step_size *= step_size_multiplier;

                // Create and run sampler
                let mut sampler = NutsSampler::new(dimension, chain_config)?;

                // Use callback to update progress
                let result = sampler.run(
                    init_pos,
                    config_clone.num_warmup,
                    config_clone.num_samples,
                    model_clone.as_ref(),
                )?;

                // Update progress counter
                let completed =
                    progress_clone.fetch_add(config_clone.num_warmup + config_clone.num_samples, Ordering::Relaxed);

                let progress_pct = (completed as f64 / total_iterations as f64) * 100.0;
                debug!("Chain {} completed. Overall progress: {:.1}%", chain_id, progress_pct);

                Ok(result)
            });

            handles.push(handle);
        }

        // Collect results from all threads
        let mut results = Vec::with_capacity(config.num_chains);
        for (i, handle) in handles.into_iter().enumerate() {
            match handle.join() {
                Ok(Ok(result)) => results.push(result),
                Ok(Err(e)) => {
                    return Err(e);
                }
                Err(_) => {
                    return Err(crate::error::NutsError::ModelEvaluationError {
                        message: format!("Chain {i} panicked during execution"),
                    });
                }
            }
        }

        Ok(results)
    })?;

    // Compute convergence diagnostics
    let rhat_statistics = compute_rhat(&chain_results);
    let effective_sample_sizes = compute_ess(&chain_results);

    info!(
        "Parallel NUTS sampling completed. Mean R-hat: {:.3}",
        rhat_statistics
            .as_ref()
            .map_or(0.0, |r| r.iter().sum::<f64>() / r.len() as f64)
    );

    Ok(ParallelNutsResults {
        chain_results,
        rhat_statistics,
        effective_sample_sizes,
    })
}

/// Generate dispersed initial positions for chains.
///
/// Creates initial positions that are slightly perturbed from the base position
/// to ensure chains start from different regions of the parameter space.
fn generate_dispersed_positions(
    base_position: &ParameterVector,
    num_chains: usize,
    seed: Option<u64>,
) -> Vec<ParameterVector> {
    let mut positions = Vec::with_capacity(num_chains);
    let mut rng = if let Some(seed) = seed {
        fastrand::Rng::with_seed(seed)
    } else {
        fastrand::Rng::new()
    };
    let dimension = base_position.dim();

    for i in 0..num_chains {
        if i == 0 {
            // First chain uses the exact initial position
            positions.push(base_position.clone());
        } else {
            // Other chains get perturbed positions
            let mut perturbed = base_position.clone();
            let perturbation_scale = 0.1; // 10% perturbation

            for j in 0..dimension {
                if let Some(elem) = perturbed.as_mut_slice().get_mut(j) {
                    // Add random perturbation
                    let perturbation = (rng.f64() - 0.5) * 2.0 * perturbation_scale;
                    *elem *= 1.0 + perturbation;
                }
            }

            positions.push(perturbed);
        }
    }

    positions
}

/// Compute R-hat (potential scale reduction factor) for convergence assessment.
///
/// Uses the state-of-the-art rank-normalized split R̂ from Vehtari et al. (2021)
/// which is robust to heavy-tailed distributions and detects lack of mixing.
#[allow(clippy::indexing_slicing)]
fn compute_rhat(chain_results: &[NutsSamplingResults]) -> Option<Vec<f64>> {
    if chain_results.len() < 2 {
        return None;
    }

    let dimension = if let Some(first_sample) = chain_results[0].samples.first() {
        first_sample.dim()
    } else {
        return None;
    };

    let mut rhat_values = Vec::with_capacity(dimension);

    // Compute R-hat for each parameter
    for param_idx in 0..dimension {
        // Extract parameter traces across all chains
        let param_chains: Vec<Vec<f64>> = chain_results
            .iter()
            .map(|chain| {
                chain
                    .samples
                    .iter()
                    .filter_map(|s| s.as_slice().get(param_idx).copied())
                    .collect()
            })
            .collect();

        // Use the common diagnostics module for split R-hat
        let rhat = compute_split_rhat(&param_chains, 0);
        rhat_values.push(rhat);
    }

    Some(rhat_values)
}

/// Compute effective sample size across chains.
///
/// Uses bulk and tail ESS from Vehtari et al. (2021) which provide
/// better estimates of sampling efficiency for different parts of the distribution.
#[allow(clippy::indexing_slicing)]
fn compute_ess(chain_results: &[NutsSamplingResults]) -> Option<Vec<f64>> {
    if chain_results.is_empty() {
        return None;
    }

    let dimension = chain_results[0].samples.first()?.dim();
    let mut ess_values = Vec::with_capacity(dimension);

    // Compute bulk ESS for each parameter
    for param_idx in 0..dimension {
        // Extract parameter traces across all chains
        let param_chains: Vec<Vec<f64>> = chain_results
            .iter()
            .map(|chain| {
                chain
                    .samples
                    .iter()
                    .filter_map(|s| s.as_slice().get(param_idx).copied())
                    .collect()
            })
            .collect();

        // Use the common diagnostics module for bulk ESS
        let (bulk_ess, _tail_ess) = compute_bulk_tail_ess(&param_chains, 0);
        ess_values.push(bulk_ess);
    }

    Some(ess_values)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing, clippy::arithmetic_side_effects)]
    use super::*;

    #[test]
    fn test_dispersed_positions() {
        let base = ParameterVector::from_slice(&[1.0, 2.0, 3.0]);
        let positions = generate_dispersed_positions(&base, 4, Some(1u64));

        assert_eq!(positions.len(), 4);

        // First position should be exactly the base
        assert_eq!(positions[0].as_slice(), base.as_slice());

        // Other positions should be different
        #[allow(clippy::needless_range_loop)]
        for i in 1..4 {
            let diff: f64 = positions[i]
                .as_slice()
                .iter()
                .zip(base.as_slice())
                .map(|(a, b)| (a - b).abs())
                .sum();
            assert!(diff > 1e-10, "Position {i} should be perturbed");
        }
    }

    #[test]
    fn test_parallel_config_default() {
        let config = ParallelNutsConfig::default();
        assert_eq!(config.num_chains, 4);
        assert_eq!(config.num_warmup, 1000);
        assert_eq!(config.num_samples, 1000);
        assert!(config.dispersed_initialization);
    }
}
