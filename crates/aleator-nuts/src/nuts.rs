//! NUTS algorithm implementation with consistent API.
//!
//! This module provides the main NUTS sampler interface that follows
//! the same design patterns as `MetropolisHastings` and `SMC`.

use crate::integration::program_recorder::record_program_with_dimension;
use crate::integration::{AutodiffStrategy, NUTSAutodiffAdapter};
use crate::{
    config::NutsConfig,
    trajectory::{NutsDiagnostics, NutsSampler, NutsSamplingResults},
};
use aleator_autodiff::GradientContext;
use aleator_core::Program;
use aleator_linalg::ParameterVector;
use std::sync::Arc;
use std::thread;
use std::time::Instant;
use tracing::{debug, info};

// NutsConfig is now in config.rs

// Re-export for backward compatibility if needed
pub use crate::config::NutsConfig as NutsAlgorithmConfig;

/// Result from NUTS sampling.
#[derive(Debug, Clone)]
pub struct NutsResult<T> {
    /// Combined samples from all chains
    pub samples: Vec<T>,
    /// Individual chain samples
    pub chains: Vec<Vec<T>>,
    /// Convergence and efficiency diagnostics
    pub diagnostics: NutsDiagnostics,
    /// Elapsed time in seconds
    pub elapsed_secs: f64,
}

/// Error type for NUTS sampling.
#[derive(Debug, thiserror::Error)]
pub enum NutsError {
    /// Invalid configuration
    #[error("Invalid configuration: {0}")]
    Configuration(String),

    /// Sampling failed
    #[error("Sampling failed in chain {chain}: {message}")]
    SamplingFailed {
        /// Chain ID where failure occurred
        chain: usize,
        /// Error message
        message: String,
    },

    /// Program execution error
    #[error("Program execution failed: {0}")]
    ProgramExecution(String),

    /// Thread panicked
    #[error("Chain {0} panicked")]
    ChainPanicked(usize),
}

/// NUTS sampler implementation.
///
/// Provides a consistent API similar to `MetropolisHastings` and `SMC`,
/// making it easy to switch between inference algorithms.
pub struct Nuts {
    /// Default step size
    #[allow(dead_code)]
    default_step_size: f64,
}

impl Default for Nuts {
    fn default() -> Self {
        // Safe: 0.1 is always a valid positive step size
        #[allow(clippy::expect_used)]
        Self::new(0.1).expect("default step size 0.1 is always valid")
    }
}

impl Nuts {
    /// Create a new NUTS sampler with default step size.
    ///
    /// # Arguments
    /// * `step_size` - Initial step size for leapfrog integration
    ///
    /// # Errors
    /// Returns error if `step_size` is not positive.
    pub fn new(step_size: f64) -> Result<Self, NutsError> {
        if step_size <= 0.0 {
            return Err(NutsError::Configuration("step_size must be positive".to_string()));
        }

        Ok(Self {
            default_step_size: step_size,
        })
    }

    /// Sample from a probabilistic program using NUTS.
    ///
    /// This follows the same pattern as `MetropolisHastings::sample` and provides
    /// a consistent interface for users familiar with other algorithms.
    ///
    /// # Arguments
    /// * `program` - The probabilistic program to sample from
    /// * `config` - NUTS configuration
    ///
    /// # Type Parameters
    /// * `P` - Program type that implements `Program<GradientContext>`
    ///
    /// # Returns
    /// `NutsResult` containing samples and diagnostics
    ///
    /// # Errors
    /// Returns error if:
    /// - Configuration is invalid
    /// - Program execution fails during dimension determination
    /// - Chain execution fails
    ///
    /// # Example
    /// ```ignore
    /// let nuts = Nuts::new(0.1)?;
    /// let config = NutsConfig::new()
    ///     .chains(4)
    ///     .warmup(1000)
    ///     .samples(2000);
    ///
    /// let result = nuts.sample(my_program, config)?;
    /// println!("Collected {} samples", result.samples.len());
    /// ```
    pub fn sample<P, O>(&self, program: &P, config: &NutsConfig) -> Result<NutsResult<f64>, NutsError>
    where
        P: Program<GradientContext, Output = O> + Clone + Send + Sync + 'static,
        O: 'static,
    {
        let start = Instant::now();

        // Validate configuration
        config.validate().map_err(NutsError::Configuration)?;

        // Determine dimension from the program
        let ((), dimension) = record_program_with_dimension(program, 0)
            .map_err(|e| NutsError::Configuration(format!("Failed to record program: {e}")))?;

        info!(
            "Starting NUTS with {} chains, {} warmup, {} samples, dimension {}",
            config.chains, config.warmup, config.samples, dimension
        );

        // Create NUTS autodiff adapter - defaults to reverse mode
        let adapter = NUTSAutodiffAdapter::with_strategy(program.clone(), dimension, AutodiffStrategy::ReverseMode)
            .map_err(|e| NutsError::Configuration(format!("Failed to create gradient adapter: {e}")))?;
        let adapter_arc = Arc::new(adapter);

        // Run chains
        let chain_results = if config.chains > 1 && !config.sequential {
            run_parallel_chains_safe(&adapter_arc, config, dimension)?
        } else {
            run_sequential_chains_safe(&adapter_arc, config, dimension)?
        };

        // Combine results
        let mut all_samples = Vec::new();
        let mut chains = Vec::new();
        let mut all_diagnostics = Vec::new();

        #[allow(clippy::indexing_slicing)]
        for result in chain_results {
            // Use the constrained samples that were already computed during sampling
            // Extract primary parameter from each constrained sample
            let constrained_chain: Vec<f64> = result.constrained_samples.iter().map(|v| v[0]).collect();

            all_samples.extend(&constrained_chain);
            chains.push(constrained_chain);
            all_diagnostics.push(result.diagnostics);
        }

        // Aggregate diagnostics
        let diagnostics = aggregate_diagnostics(&all_diagnostics);
        let elapsed_secs = start.elapsed().as_secs_f64();

        Ok(NutsResult {
            samples: all_samples,
            chains,
            diagnostics,
            elapsed_secs,
        })
    }
}

/// Run chains in parallel using autodiff adapter.
fn run_parallel_chains_safe<P>(
    adapter: &Arc<NUTSAutodiffAdapter<P>>,
    config: &NutsConfig,
    dimension: usize,
) -> Result<Vec<NutsSamplingResults>, NutsError>
where
    P: Program<GradientContext> + Clone + Send + Sync + 'static,
{
    let handles = (0..config.chains).map(|chain_id| {
        let adapter = Arc::clone(adapter);
        let config = config.clone();

        thread::spawn(move || run_single_chain_safe(&adapter, &config, dimension, chain_id))
    });

    handles
        .enumerate()
        .map(|(i, h)| h.join().map_err(|_| NutsError::ChainPanicked(i))?)
        .collect()
}

/// Run chains sequentially using autodiff adapter.
fn run_sequential_chains_safe<P>(
    adapter: &Arc<NUTSAutodiffAdapter<P>>,
    config: &NutsConfig,
    dimension: usize,
) -> Result<Vec<NutsSamplingResults>, NutsError>
where
    P: Program<GradientContext> + Clone + Send + Sync + 'static,
{
    (0..config.chains)
        .map(|chain_id| run_single_chain_safe(adapter, config, dimension, chain_id))
        .collect()
}

/// Run a single NUTS chain using autodiff adapter.
fn run_single_chain_safe<P>(
    adapter: &Arc<NUTSAutodiffAdapter<P>>,
    config: &NutsConfig,
    dimension: usize,
    chain_id: usize,
) -> Result<NutsSamplingResults, NutsError>
where
    P: Program<GradientContext> + Clone + Send + Sync + 'static,
{
    debug!("Starting NUTS chain {}", chain_id);

    // The adapter already implements LogProbabilityModel
    let model = adapter.as_ref();

    // Create sampler with unified config
    let mut sampler = NutsSampler::new(dimension, config.clone())
        .map_err(|e| NutsError::Configuration(format!("Failed to create sampler: {e}")))?;

    // Initial position
    let initial_position = ParameterVector::zeros(dimension);

    // Run sampling
    sampler
        .run(initial_position, config.warmup, config.samples, model)
        .map_err(|e| NutsError::SamplingFailed {
            chain: chain_id,
            message: e.to_string(),
        })
}

/// Aggregate diagnostics from multiple chains.
fn aggregate_diagnostics(diagnostics: &[NutsDiagnostics]) -> NutsDiagnostics {
    if diagnostics.is_empty() {
        return NutsDiagnostics::default();
    }

    let n = diagnostics.len() as f64;

    NutsDiagnostics {
        mean_accept_stat: diagnostics.iter().map(|d| d.mean_accept_stat).sum::<f64>() / n,
        n_divergent: diagnostics.iter().map(|d| d.n_divergent).sum(),
        mean_tree_depth: diagnostics.iter().map(|d| d.mean_tree_depth).sum::<f64>() / n,
        n_max_tree_depth: diagnostics.iter().map(|d| d.n_max_tree_depth).max().unwrap_or(0),
        mean_step_size: diagnostics.iter().map(|d| d.mean_step_size).sum::<f64>() / n,
        mean_energy: diagnostics.iter().map(|d| d.mean_energy).sum::<f64>() / n,
        e_bfmi: diagnostics.iter().map(|d| d.e_bfmi).sum::<f64>() / n,
        diagonal_preconditioning_iters_used: diagnostics
            .iter()
            .map(|d| d.diagonal_preconditioning_iters_used)
            .max()
            .unwrap_or(0),
        divergence_recoveries_attempted: diagnostics.iter().map(|d| d.divergence_recoveries_attempted).sum(),
        divergence_recoveries_succeeded: diagnostics.iter().map(|d| d.divergence_recoveries_succeeded).sum(),
        initialization_chains_run: diagnostics
            .iter()
            .map(|d| d.initialization_chains_run)
            .max()
            .unwrap_or(0),
        initial_step_size_found: diagnostics.iter().map(|d| d.initial_step_size_found).sum::<f64>() / n,
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing, clippy::arithmetic_side_effects)]
    use super::*;
    use aleator_autodiff::api::distributions::normal;
    use aleator_autodiff::api::values::TrackedValue;
    use aleator_core::ContextError;

    #[derive(Clone)]
    #[allow(dead_code)]
    struct SimpleModel;

    impl Program<GradientContext> for SimpleModel {
        type Output = TrackedValue;

        fn run(&self, ctx: &mut GradientContext) -> Result<TrackedValue, ContextError> {
            let mu = ctx.sample("mu", &normal(0.0, 1.0))?;
            ctx.observe("x", &normal(mu, 1.0), 2.0)?;
            Ok(mu)
        }
    }

    #[test]
    fn test_unified_interface() {
        let _nuts = Nuts::new(0.1).unwrap();

        let config = NutsConfig::new(1).with_warmup(10).with_samples(10).with_seed(42);

        // This test demonstrates the unified interface pattern
        // In practice, the dimension determination would be more sophisticated
        let config_validated = config.validate();
        assert!(config_validated.is_ok());
    }
}
