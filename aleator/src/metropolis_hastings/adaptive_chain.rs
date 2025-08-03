//! Adaptive multivariate MCMC chain implementation.
//!
//! This module implements the adaptive chain runner that uses multivariate
//! proposals to efficiently sample from correlated posteriors.

use super::config::MCMCConfig;
use super::context::MCMCContext;
use super::error::{InferenceError, ProgramExecutionError};
use super::multivariate::RobustAdaptiveMetropolis;
use super::trace::ExecutionTrace;
use super::transforms::{transform_from_unconstrained, transform_to_unconstrained};
use super::types::ProposalDelta;
use aleator_core::distributions::{Distribution, uniform};
use aleator_core::sampling::new_rng_seeded;
use aleator_core::{Address, ContextError};
use fxhash::FxHashMap;
use nalgebra::DVector;
use std::sync::atomic::{AtomicUsize, Ordering};
use tracing::{debug, info, instrument};

/// Result type for adaptive chain execution
type AdaptiveChainResult = (Vec<f64>, FxHashMap<Address, Vec<f64>>, f64);

/// Extract parameter values from trace into a vector in consistent order.
/// Values are transformed to unconstrained space for proposing.
fn extract_parameters(
    trace: &ExecutionTrace,
    addresses: &[Address],
) -> Result<(DVector<f64>, Vec<super::exact_conditional::CompactDistribution>), InferenceError> {
    let mut values = DVector::zeros(addresses.len());
    let mut distributions = Vec::with_capacity(addresses.len());

    for (i, addr) in addresses.iter().enumerate() {
        let site = trace
            .get(addr)
            .ok_or_else(|| InferenceError::Algorithm("Parameter not found in trace".into()))?;

        // Store the distribution for later use
        distributions.push(site.distribution);

        // Transform to unconstrained space
        values[i] = transform_to_unconstrained(site.value, &site.distribution);
    }
    Ok((values, distributions))
}

/// Update all parameters in the trace with new values.
/// Values are in unconstrained space and need to be transformed back.
fn update_all_parameters(
    trace: &mut ExecutionTrace,
    addresses: &[Address],
    values: &DVector<f64>,
    distributions: &[super::exact_conditional::CompactDistribution],
) -> Result<Vec<ProposalDelta>, InferenceError> {
    if addresses.len() != values.len() {
        return Err(InferenceError::Algorithm("Parameter count mismatch".into()));
    }

    let mut deltas = Vec::with_capacity(addresses.len());

    for (i, addr) in addresses.iter().enumerate() {
        // Get current value and distribution
        let (_current_site, _compact_dist, delta) = trace
            .get_parameter_mcmc_info(addr)
            .ok_or_else(|| InferenceError::Algorithm("Parameter not found".into()))?;

        // Store old value for potential rollback
        deltas.push(delta);

        // Transform from unconstrained space back to constrained
        let constrained_value = transform_from_unconstrained(values[i], &distributions[i]);

        // Update to new value (use 0.0 for log_prob temporarily, will be recomputed)
        trace
            .update_value(addr, constrained_value, 0.0)
            .map_err(|_| InferenceError::Algorithm("Failed to update parameter".into()))?;
    }

    Ok(deltas)
}

/// Rollback all parameters to their previous values.
fn rollback_all_parameters(trace: &mut ExecutionTrace, deltas: &[ProposalDelta]) -> Result<(), InferenceError> {
    for delta in deltas {
        trace
            .rollback_proposal(delta)
            .map_err(|_| InferenceError::Algorithm("Failed to rollback proposal".into()))?;
    }
    Ok(())
}

/// Run a single adaptive Metropolis-Hastings chain.
///
/// This implements the Robust Adaptive Metropolis algorithm with joint updates
/// for all parameters, dramatically improving efficiency for correlated posteriors.
#[instrument(skip(program, progress), fields(chain_id))]
pub fn run_adaptive_chain<F>(
    program: F,
    config: &MCMCConfig,
    base_step_size: f64,
    chain_id: usize,
    progress: Option<&AtomicUsize>,
) -> Result<AdaptiveChainResult, InferenceError>
where
    F: Fn(&mut MCMCContext) -> Result<f64, ContextError> + Send + Sync,
{
    let mut rng = new_rng_seeded(config.seed.unwrap_or(0).saturating_add(chain_id as u64));

    // Initialize by running the program once
    let mut ctx = MCMCContext::new();
    let output_value = program(&mut ctx).map_err(|e| {
        InferenceError::ProgramExecution(ProgramExecutionError {
            context: "Initial program execution",
            source: Box::new(e),
        })
    })?;

    let mut current_trace = ctx.clone_trace();
    let mut current_log_prob = current_trace.total_log_prob();

    // Get all parameter addresses in consistent order
    let parameter_addresses: Vec<Address> = current_trace
        .sites()
        .into_iter()
        .filter(|site| !site.is_observed)
        .map(|site| site.address)
        .collect();

    let dim = parameter_addresses.len();
    if dim == 0 {
        return Err(InferenceError::Algorithm("No parameters found in model".into()));
    }

    debug!(
        "Found {} parameters: {:?}",
        dim,
        parameter_addresses
            .iter()
            .map(std::string::ToString::to_string)
            .collect::<Vec<_>>()
    );

    info!(
        chain_id = chain_id,
        num_parameters = dim,
        initial_log_prob = current_log_prob,
        "Starting adaptive MCMC chain"
    );

    // Initialize RAM sampler
    let mut ram = RobustAdaptiveMetropolis::new(dim)?;

    // Storage for samples
    let thinned_samples = config.samples.div_ceil(config.thin);
    let mut samples = Vec::with_capacity(thinned_samples);
    let mut parameter_samples: FxHashMap<Address, Vec<f64>> = FxHashMap::default();

    for addr in &parameter_addresses {
        parameter_samples.insert(*addr, Vec::with_capacity(thinned_samples));
    }

    // Find which parameter is the output
    let output_addr = parameter_addresses
        .iter()
        .position(|addr| {
            current_trace
                .get(addr)
                .is_some_and(|site| (site.value - output_value).abs() < 1e-10)
        })
        .ok_or_else(|| InferenceError::Algorithm("Output parameter not found".into()))?;

    // Statistics
    let mut accepts = 0usize;
    let total_iterations = config.warmup.saturating_add(config.samples);

    // Main MCMC loop
    for i in 0..total_iterations {
        crate::profile_zone!("adaptive_mcmc_iter", {
            // Extract current parameter values and distributions
            let (current_values, distributions) = extract_parameters(&current_trace, &parameter_addresses)?;

            if i < 5 {
                debug!("Iteration {}: current values (transformed) = {:?}", i, current_values);
            }

            // Propose new values for ALL parameters jointly
            let proposed_values = ram.propose(&current_values, &mut rng)?;

            if i < 5 {
                debug!("Iteration {}: proposed values = {:?}", i, proposed_values);
            }

            // Update all parameters in the trace
            let deltas = update_all_parameters(
                &mut current_trace,
                &parameter_addresses,
                &proposed_values,
                &distributions,
            )?;

            // Re-run the program with new parameter values
            // Create a new context with the modified trace
            let mut eval_ctx = MCMCContext::new();
            eval_ctx.set_trace(current_trace.clone());
            eval_ctx.set_replay_trace(current_trace.clone());

            // Run the program to compute new log probability
            let _proposed_value = match program(&mut eval_ctx) {
                Ok(val) => val,
                Err(_) => {
                    // Numerical error - reject and rollback
                    rollback_all_parameters(&mut current_trace, &deltas)?;
                    continue;
                }
            };

            let proposed_log_prob = eval_ctx.log_prob();

            // Compute acceptance ratio
            let log_ratio = proposed_log_prob - current_log_prob;
            let accept_prob = log_ratio.min(0.0).exp();

            if i < 5 || i % 100 == 0 {
                debug!(
                    "Iteration {}: current_log_prob = {}, proposed_log_prob = {}, accept_prob = {}",
                    i, current_log_prob, proposed_log_prob, accept_prob
                );
            }

            // Accept or reject
            let u = uniform(0.0, 1.0).sample(&mut rng);
            let accepted = u < accept_prob;

            if accepted {
                // Accept: update state
                current_log_prob = proposed_log_prob;
                accepts += 1;
            } else {
                // Reject: rollback changes
                rollback_all_parameters(&mut current_trace, &deltas)?;
            }

            // Adapt proposal distribution
            ram.adapt(&current_values, &proposed_values, accepted);

            // Store samples after warmup (with thinning)
            if i >= config.warmup {
                let post_warmup_iter = i.saturating_sub(config.warmup);
                if config.thin > 0 && (post_warmup_iter.checked_rem(config.thin) == Some(0)) {
                    // Store output parameter value
                    let output_site = current_trace
                        .get(&parameter_addresses[output_addr])
                        .ok_or_else(|| InferenceError::Algorithm("Output parameter lost".into()))?;
                    samples.push(output_site.value);

                    // Store all parameter values
                    for addr in &parameter_addresses {
                        let site = current_trace
                            .get(addr)
                            .ok_or_else(|| InferenceError::Algorithm("Parameter not found".into()))?;
                        parameter_samples.get_mut(addr).unwrap().push(site.value);
                    }
                }
            }

            // Log progress
            if i > 0 && i % 100 == 0 {
                let acceptance_rate = accepts as f64 / i as f64;
                debug!(
                    iteration = i,
                    chain_id = chain_id,
                    acceptance_rate = format!("{:.1}%", acceptance_rate * 100.0),
                    log_prob = current_log_prob,
                    "Adaptive chain progress"
                );
            }

            // Update progress
            if let Some(p) = progress {
                p.fetch_add(1, Ordering::Relaxed);
            }

            crate::profile_frame!();
        });
    }

    let acceptance_rate = accepts as f64 / total_iterations as f64;

    info!(
        chain_id = chain_id,
        acceptance_rate = format!("{:.1}%", acceptance_rate * 100.0),
        stored_samples = samples.len(),
        "Adaptive chain completed"
    );

    Ok((samples, parameter_samples, acceptance_rate))
}
