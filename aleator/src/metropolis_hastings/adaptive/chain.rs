//! Adaptive multivariate MCMC chain implementation.
//!
//! This module implements the adaptive chain runner using optimized linear algebra
//! operations, eliminating unnecessary heap allocations and improving
//! performance.
//!
//! ## Performance Optimizations
//!
//! This implementation provides:
//! - Zero heap allocations for < 32 parameters
//! - Direct operations on parameter vectors
//! - Better cache locality from compact representation

use super::config::AdaptiveMode;
use super::ram::RobustAdaptiveMetropolis;
use crate::metropolis_hastings::config::MCMCConfig;
use crate::metropolis_hastings::context::MCMCContext;
use crate::metropolis_hastings::error::{InferenceError, ProgramExecutionError};
use crate::metropolis_hastings::exact_conditional::CompactDistribution;
use crate::metropolis_hastings::linalg::vector::{ParameterVector, ParameterVectorView};
use crate::metropolis_hastings::trace::ExecutionTrace;
use crate::metropolis_hastings::transforms::{transform_from_unconstrained, transform_to_unconstrained};
use crate::metropolis_hastings::types::ProposalDelta;
use aleator_core::sampling::new_rng_seeded;
use aleator_core::{Address, ContextError};
use fxhash::FxHashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use tracing::{debug, info, instrument, trace, warn};

/// Result type for adaptive chain execution
type AdaptiveChainResult = (Vec<f64>, FxHashMap<Address, Vec<f64>>, f64);

/// Extract parameter values from trace into a vector in consistent order.
///
/// Why return ParameterVector? Avoids allocation for small problems.
/// Why transform to unconstrained? Multivariate normal proposals need R^d.
#[instrument(level = "trace", skip_all, fields(n_params = addresses.len()))]
fn extract_parameters(
    trace: &ExecutionTrace,
    addresses: &[Address],
) -> Result<(ParameterVector, Vec<CompactDistribution>), InferenceError> {
    let n = addresses.len();
    let mut values = ParameterVector::zeros(n);
    let mut distributions = Vec::with_capacity(n);

    trace!("Extracting {} parameters", n);

    for (i, addr) in addresses.iter().enumerate() {
        let site = trace
            .get(addr)
            .ok_or_else(|| InferenceError::Algorithm("Parameter not found in trace".into()))?;

        distributions.push(site.distribution);

        // Transform to unconstrained space
        if let Some(elem) = values.get_mut(i) {
            *elem = transform_to_unconstrained(site.value, &site.distribution);
        }
    }

    Ok((values, distributions))
}

/// Update all parameters in trace with new values.
///
/// Why take slice instead of `ParameterVector`? More flexible, avoids conversion.
fn update_all_parameters(
    trace: &mut ExecutionTrace,
    addresses: &[Address],
    values: &[f64],
    distributions: &[CompactDistribution],
) -> Result<Vec<ProposalDelta>, InferenceError> {
    if addresses.len() != values.len() {
        return Err(InferenceError::Algorithm("Parameter count mismatch".into()));
    }

    let mut deltas = Vec::with_capacity(addresses.len());

    for ((addr, &unconstrained_value), dist) in addresses.iter().zip(values).zip(distributions) {
        // Transform back to constrained space
        let constrained_value = transform_from_unconstrained(unconstrained_value, dist);

        // Create and apply delta
        let delta = trace
            .create_proposal_delta(addr)
            .ok_or_else(|| InferenceError::Algorithm("Failed to create proposal delta".into()))?;
        trace.apply_proposal(&delta, constrained_value, 0.0)?;

        deltas.push(delta);
    }

    Ok(deltas)
}

/// Run adaptive multivariate MCMC chain.
///
/// Why separate function? Keeps algorithm logic separate from the main sampler.
#[instrument(level = "info", skip_all, fields(
    warmup = config.warmup,
    samples = config.samples,
    seed = config.seed,
    chain_id = chain_id
))]
/// # Errors
///
/// Returns `InferenceError` if:
/// - The initial program execution fails
/// - No parameters are found in the model
/// - RAM initialization fails
/// - Parameter extraction or updates fail
pub fn run_adaptive_chain<F>(
    program: &F,
    config: &MCMCConfig,
    _base_step_size: f64,
    chain_id: usize,
    progress: Option<&AtomicUsize>,
    adaptive_mode: &AdaptiveMode,
) -> Result<AdaptiveChainResult, InferenceError>
where
    F: Fn(&mut MCMCContext) -> Result<f64, ContextError> + Send + Sync,
{
    info!("Starting adaptive MCMC chain {}", chain_id);

    let total_iterations = config.warmup.saturating_add(config.samples);
    let mut rng = new_rng_seeded(config.seed.unwrap_or(0).saturating_add(chain_id as u64));

    // Initial run to discover parameters
    let mut context = MCMCContext::with_seed(config.seed.unwrap_or(0).saturating_add(chain_id as u64));
    let initial_value = program(&mut context).map_err(|e| ProgramExecutionError {
        context: "Failed to run initial program",
        source: Box::new(e),
    })?;
    let mut current_trace = context.trace().clone();
    let mut current_log_prob = current_trace.total_log_prob();

    // Get parameter addresses (sorted for consistency)
    let mut parameter_addresses: Vec<_> = current_trace
        .iter()
        .filter(|site| !site.is_observed)
        .map(|site| site.address)
        .collect();
    parameter_addresses.sort_by_key(std::string::ToString::to_string);
    let dim = parameter_addresses.len();

    if dim == 0 {
        warn!("No parameters found in model");
        return Ok((vec![initial_value], FxHashMap::default(), 0.0));
    }

    info!(
        n_parameters = dim,
        warmup = config.warmup,
        samples = config.samples,
        "Adaptive chain configuration"
    );

    // Initialize RAM with configuration from adaptive_mode
    let ram_config = match adaptive_mode {
        AdaptiveMode::RAM(config) => config.as_ref(),
        AdaptiveMode::None => None, // This shouldn't happen, but handle gracefully
    };
    let mut ram = RobustAdaptiveMetropolis::new(dim, ram_config)?;

    // Storage for results
    let mut output_samples = Vec::with_capacity(config.samples);
    let mut parameter_samples: FxHashMap<Address, Vec<f64>> = FxHashMap::default();
    for addr in &parameter_addresses {
        parameter_samples.insert(*addr, Vec::with_capacity(config.samples));
    }

    // Acceptance tracking
    let mut accepted_count: usize = 0;

    // Extract initial parameters
    let (mut current_params, distributions) = extract_parameters(&current_trace, &parameter_addresses)?;

    // Main MCMC loop
    for iteration in 0..total_iterations {
        if let Some(p) = progress {
            p.store(iteration, Ordering::Relaxed);
        }

        // Propose new parameters
        let current_view = ParameterVectorView::new(&current_params);
        let proposed_params = ram.propose(&current_view, &mut rng)?;

        // Create new trace with proposed values
        let mut proposed_trace = current_trace.clone();

        let _deltas = update_all_parameters(
            &mut proposed_trace,
            &parameter_addresses,
            &proposed_params,
            &distributions,
        )?;

        // Re-evaluate model with proposed parameters
        let mut eval_context = MCMCContext::with_seed(config.seed.unwrap_or(0).saturating_add(chain_id as u64));
        eval_context.set_replay_trace(proposed_trace);
        match program(&mut eval_context) {
            Ok(proposed_value) => {
                let proposed_trace = eval_context.trace().clone();
                let proposed_log_prob = proposed_trace.total_log_prob();

                // Metropolis-Hastings acceptance
                let log_alpha = proposed_log_prob - current_log_prob;
                let accept = log_alpha >= 0.0 || rng.f64() < log_alpha.exp();

                // Debug: Why are all proposals being rejected?
                if iteration < 5 || iteration % 100 == 0 {
                    println!(
                        "Iter {iteration}: current_lp={current_log_prob:.3}, proposed_lp={proposed_log_prob:.3}, log_alpha={log_alpha:.3}, accept={accept}"
                    );
                }

                trace!(
                    iteration,
                    current_log_prob, proposed_log_prob, log_alpha, accept, "MH step"
                );

                if accept {
                    // Accept proposal
                    current_trace = proposed_trace;
                    current_log_prob = proposed_log_prob;
                    current_params.clone_from_slice(&proposed_params);
                    accepted_count = accepted_count.saturating_add(1);
                } else {
                    // Reject - rollback happens automatically via clone pattern
                }

                // Adapt during warmup
                if iteration < config.warmup {
                    // Create new views for adaptation to avoid borrowing issues
                    let current_view_adapt = ParameterVectorView::new(&current_params);
                    let proposed_view = ParameterVectorView::new(&proposed_params);
                    ram.adapt(&current_view_adapt, &proposed_view, accept);
                }

                // Store samples after warmup
                if iteration >= config.warmup {
                    let value = if accept {
                        proposed_value
                    } else {
                        // Re-evaluate current to get output
                        let mut ctx = MCMCContext::with_seed(config.seed.unwrap_or(0).saturating_add(chain_id as u64));
                        ctx.set_replay_trace(current_trace.clone());
                        program(&mut ctx).map_err(|e| ProgramExecutionError {
                            context: "Failed to re-evaluate current state",
                            source: Box::new(e),
                        })?
                    };

                    output_samples.push(value);

                    // Store parameter values
                    for (i, addr) in parameter_addresses.iter().enumerate() {
                        if let Some(samples) = parameter_samples.get_mut(addr) {
                            // Transform back to constrained space for storage
                            if let (Some(&unconstrained_val), Some(dist)) =
                                (current_params.get(i), distributions.get(i))
                            {
                                let constrained = transform_from_unconstrained(unconstrained_val, dist);
                                samples.push(constrained);
                            }
                        }
                    }
                }
            }
            Err(e) => {
                debug!(error = %e, "Model evaluation failed, rejecting proposal");
                // Reject on evaluation failure
            }
        }

        // Progress logging
        if iteration > 0 && iteration % 100 == 0 {
            let acceptance_rate = accepted_count as f64 / iteration as f64;
            debug!(
                iteration,
                acceptance_rate,
                log_prob = current_log_prob,
                "Adaptive chain progress"
            );
        }
    }

    if let Some(p) = progress {
        p.store(total_iterations, Ordering::Relaxed);
    }

    let final_acceptance = accepted_count as f64 / total_iterations as f64;
    info!(
        total_iterations,
        accepted = accepted_count,
        acceptance_rate = final_acceptance,
        n_parameters = dim,
        "Adaptive chain completed"
    );

    Ok((output_samples, parameter_samples, final_acceptance))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::indexing_slicing, clippy::unwrap_used)]
    use super::*;
    use aleator_core::distributions::normal;

    #[test]
    fn test_parameter_extraction() {
        let mut ctx = MCMCContext::new();
        let x = ctx.sample("x", &normal(0.0, 1.0)).unwrap();
        let _y = ctx.sample("y", &normal(x, 1.0)).unwrap();

        let trace = ctx.trace();
        let addresses: Vec<_> = trace
            .iter()
            .filter(|site| !site.is_observed)
            .map(|site| site.address)
            .collect();

        let (params, dists) = extract_parameters(trace, &addresses).unwrap();
        assert_eq!(params.dim(), 2);
        assert_eq!(dists.len(), 2);
    }
}
