//! Parallel chain execution for MCMC.
//!
//! This module provides a deep interface for running multiple MCMC chains
//! in parallel. We chose `thread::scope` over async/await because:
//! - MCMC chains are CPU-bound, not I/O-bound
//! - Scoped threads allow safe borrowing of the program function
//! - No runtime overhead from async machinery
//!
//! The module hides all threading complexity behind a simple function interface,
//! following the deep modules philosophy.

use crate::adaptation::{AdaptiveMode, run_adaptive_chain};
use crate::api::config::MCMCConfig;
use crate::api::error::InferenceError;
use crate::chains::single::{ChainResult, run_random_scan_chain};
use aleator_model::ContextError;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::thread;
use tracing::info;

/// Run multiple MCMC chains in parallel.
///
/// This is the main entry point for parallel chain execution. It handles:
/// - Thread spawning and management
/// - Progress tracking across chains
/// - Error propagation from worker threads
/// - Result collection and aggregation
///
/// We use scoped threads instead of a thread pool because:
/// - Chains run for the entire sampling duration (no task switching benefit)
/// - Scoped threads allow borrowing the program function safely
/// - Thread creation overhead is negligible compared to MCMC runtime
///
/// # Arguments
///
/// * `program` - The probabilistic program to sample from
/// * `config` - MCMC configuration including chain count
/// * `step_size` - Base step size for proposals
/// * `adaptive_mode` - Optional adaptive sampling configuration
///
/// # Returns
///
/// A vector of `ChainResult` tuples, one per chain, containing:
/// - Samples from the chain
/// - Parameter samples indexed by address
/// - Acceptance rate for the chain
///
/// # Errors
///
/// Returns `InferenceError` if:
/// - Any chain fails during execution
/// - A thread panics (caught and converted to error)
/// - The program function returns an error
pub fn run_parallel_chains<F>(
    program: F,
    config: &MCMCConfig,
    step_size: f64,
    adaptive_mode: Option<&AdaptiveMode>,
) -> Result<Vec<ChainResult>, InferenceError>
where
    F: Fn(&mut crate::sampling::context::MCMCContext) -> Result<f64, ContextError> + Send + Sync,
{
    // Fast path: single chain doesn't need threading
    if config.chains == 1 {
        return run_single_chain(&program, config, step_size, adaptive_mode);
    }

    // Create shared progress tracker
    let progress = Arc::new(AtomicUsize::new(0));
    #[allow(clippy::arithmetic_side_effects)] // Arithmetic is unlikely to overflow for total iterations
    let total_iterations = config.chains * (config.warmup + config.samples);

    info!(
        chains = config.chains,
        total_iterations = total_iterations,
        "Starting parallel chain execution"
    );

    // Choose between adaptive and random scan execution
    if let Some(mode) = adaptive_mode {
        spawn_adaptive_chains(&program, config, step_size, mode, &progress)
    } else {
        spawn_random_scan_chains(&program, config, step_size, &progress)
    }
}

/// Run a single chain without threading overhead.
///
/// This avoids thread creation when only one chain is requested,
/// which is common during development and testing.
fn run_single_chain<F>(
    program: &F,
    config: &MCMCConfig,
    step_size: f64,
    adaptive_mode: Option<&AdaptiveMode>,
) -> Result<Vec<ChainResult>, InferenceError>
where
    F: Fn(&mut crate::sampling::context::MCMCContext) -> Result<f64, ContextError> + Send + Sync,
{
    let result = if let Some(mode) = adaptive_mode {
        run_adaptive_chain(program, config, step_size, 0, None, mode)?
    } else {
        run_random_scan_chain(program, config, step_size, 0, None)?
    };

    Ok(vec![result])
}

/// Spawn and manage adaptive chains in parallel.
///
/// We separate adaptive from random scan because they have different
/// initialization requirements and progress patterns. This keeps each
/// function focused on a single concern.
fn spawn_adaptive_chains<F>(
    program: &F,
    config: &MCMCConfig,
    step_size: f64,
    adaptive_mode: &AdaptiveMode,
    progress: &Arc<AtomicUsize>,
) -> Result<Vec<ChainResult>, InferenceError>
where
    F: Fn(&mut crate::sampling::context::MCMCContext) -> Result<f64, ContextError> + Send + Sync,
{
    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(config.chains);

        // Spawn a thread for each chain
        for chain_id in 0..config.chains {
            let config_clone = config.clone();
            let progress_clone = Arc::clone(progress);
            let adaptive_mode_clone = adaptive_mode.clone();

            let handle = scope.spawn(move || {
                run_adaptive_chain(
                    program,
                    &config_clone,
                    step_size,
                    chain_id,
                    Some(&progress_clone),
                    &adaptive_mode_clone,
                )
            });

            handles.push(handle);
        }

        // Collect results from all threads
        collect_chain_results(handles)
    })
}

/// Spawn and manage random scan chains in parallel.
///
/// Random scan chains are simpler than adaptive chains but still
/// benefit from parallel execution for better exploration of the
/// posterior distribution.
fn spawn_random_scan_chains<F>(
    program: &F,
    config: &MCMCConfig,
    step_size: f64,
    progress: &Arc<AtomicUsize>,
) -> Result<Vec<ChainResult>, InferenceError>
where
    F: Fn(&mut crate::sampling::context::MCMCContext) -> Result<f64, ContextError> + Send + Sync,
{
    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(config.chains);

        // Spawn a thread for each chain
        for chain_id in 0..config.chains {
            let config_clone = config.clone();
            let progress_clone = Arc::clone(progress);

            let handle = scope.spawn(move || {
                run_random_scan_chain(program, &config_clone, step_size, chain_id, Some(&progress_clone))
            });

            handles.push(handle);
        }

        // Collect results from all threads
        collect_chain_results(handles)
    })
}

/// Collect results from spawned chain threads.
///
/// This function handles:
/// - Joining all thread handles
/// - Converting thread panics to errors
/// - Propagating chain execution errors
///
/// We chose to fail fast on any error rather than partial results
/// because MCMC diagnostics require all chains to be valid.
fn collect_chain_results<T>(
    handles: Vec<thread::ScopedJoinHandle<'_, Result<T, InferenceError>>>,
) -> Result<Vec<T>, InferenceError> {
    let mut results = Vec::with_capacity(handles.len());

    for (chain_id, handle) in handles.into_iter().enumerate() {
        match handle.join() {
            Ok(chain_result) => results.push(chain_result?),
            Err(_) => {
                // Thread panicked - convert to error
                // We don't have access to the panic payload here,
                // so we provide a generic error message
                return Err(InferenceError::Algorithm(
                    format!("Chain {chain_id} panicked during execution").into(),
                ));
            }
        }
    }

    Ok(results)
}
