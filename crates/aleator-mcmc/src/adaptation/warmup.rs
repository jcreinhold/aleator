//! Tuned adaptive MCMC implementation with automatic optimization.
//!
//! This module provides an enhanced version of adaptive MCMC that automatically
//! tunes all parameters for optimal performance without user intervention.

use super::ram::RobustAdaptiveMetropolis;
use crate::adaptation::step_size::{AutoTuningConfig, StepSizeAdapter, find_optimal_step_size};
use crate::api::config::MCMCConfig;
use crate::api::error::{InferenceError, ProgramExecutionError};
use crate::distributions::compact::CompactDistribution;
use crate::distributions::transforms::{transform_from_unconstrained, transform_to_unconstrained};
use crate::parameters::trace::ExecutionTrace;
use crate::sampling::context::MCMCContext;
use aleator_address::Address;
use aleator_distributions::sampling::new_rng_seeded;
use aleator_distributions::{Distribution, uniform};
use aleator_math::{ParameterVector, ParameterVectorView};
use aleator_model::ContextError;
use fxhash::FxHashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use tracing::{debug, info, warn};

/// Result type for tuned adaptive chain execution.
#[allow(dead_code)] // Type alias for complex return type
type TunedChainResult = Result<(Vec<f64>, FxHashMap<Address, Vec<f64>>, f64), InferenceError>;

/// Run a fully tuned adaptive chain with automatic optimization.
///
/// This enhanced version includes:
/// - Automatic step size tuning
/// - Robbins-Monro for continuous step size adaptation
/// - Extended warmup if needed
/// - Better initial covariance estimates
///
/// # Errors
///
/// Returns `InferenceError` if:
/// - The initial program execution fails
/// - No parameters are found in the model
/// - Step size optimization fails
/// - RAM initialization fails
/// - Parameter extraction or updates fail
/// # Errors
///
/// Returns `InferenceError` if:
/// - The initial program execution fails
/// - No parameters are found in the model
/// - Step size optimization fails
/// - RAM initialization fails
/// - Parameter extraction or updates fail
#[allow(dead_code)] // Advanced adaptive chain with automatic tuning
pub fn run_tuned_adaptive_chain<F>(
    program: &F,
    config: &MCMCConfig,
    chain_id: usize,
    progress: Option<&AtomicUsize>,
) -> TunedChainResult
where
    F: Fn(&mut MCMCContext) -> Result<f64, ContextError> + Send + Sync,
{
    let mut rng = new_rng_seeded(config.seed.unwrap_or(0).saturating_add(chain_id as u64));

    // Step 1: Quick initialization run
    info!("Initializing tuned adaptive chain {}", chain_id);
    let mut ctx = MCMCContext::new();
    let output_value = program(&mut ctx).map_err(|e| {
        InferenceError::ProgramExecution(ProgramExecutionError {
            context: "Initial program execution",
            source: Box::new(e),
        })
    })?;

    let mut current_trace = ctx.clone_trace();
    let mut current_log_prob = current_trace.total_log_prob();

    // Get parameter addresses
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

    // Step 2: Smart step size initialization
    info!("Finding optimal initial step size");
    let tuning_config = AutoTuningConfig {
        pilot_iterations: 50.min(config.warmup / 10),
        ..Default::default()
    };

    let initial_step_size = find_optimal_step_size(&program, config, &tuning_config)?;

    // Dimension-aware adjustment
    let base_step = initial_step_size * (2.38 / (dim as f64).sqrt());
    info!(
        "Initial step size: {:.6}, dimension-adjusted: {:.6}",
        initial_step_size, base_step
    );

    // Step 3: Initialize RAM with smarter defaults
    let mut ram = RobustAdaptiveMetropolis::new(dim, base_step, None)?;

    // Step 4: Robbins-Monro step size adaptation
    let mut step_adapter = StepSizeAdapter::new(base_step, &tuning_config);

    // Storage
    let thinned_samples = config.samples.div_ceil(config.thin);
    let mut samples = Vec::with_capacity(thinned_samples);
    let mut parameter_samples: FxHashMap<Address, Vec<f64>> = FxHashMap::default();

    for addr in &parameter_addresses {
        parameter_samples.insert(*addr, Vec::with_capacity(thinned_samples));
    }

    // Find output parameter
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
    let mut warmup_extended = false;
    let mut actual_warmup = config.warmup;
    let mut acceptance_history = Vec::with_capacity(100);

    // Main loop with potential warmup extension
    let mut i: usize = 0;
    loop {
        // Check if we should extend warmup
        if i == actual_warmup && !warmup_extended && i > 0 {
            // Check adaptation stability
            if acceptance_history.len() >= 50 {
                let recent_50: Vec<f64> = acceptance_history.iter().rev().take(50).copied().collect();
                let mean_acc = recent_50.iter().sum::<f64>() / 50.0;
                let variance = recent_50.iter().map(|&x| (x - mean_acc).powi(2)).sum::<f64>() / 49.0;
                let std_dev = variance.sqrt();

                // If acceptance rate is unstable, extend warmup
                if std_dev > 0.05 || (mean_acc - 0.234).abs() > 0.1 {
                    let extension = config.warmup / 2;
                    actual_warmup = actual_warmup.saturating_add(extension);
                    warmup_extended = true;
                    warn!(
                        "Extending warmup by {} iterations (acceptance rate: {:.3} ± {:.3})",
                        extension, mean_acc, std_dev
                    );
                }
            }
        }

        // Stop if we've done warmup + samples
        if i >= actual_warmup.saturating_add(config.samples) {
            break;
        }

        // Extract current values
        let (mut current_values, distributions) = extract_parameters(&current_trace, &parameter_addresses)?;

        // Get current step size from step adapter
        let current_step_size = if i < actual_warmup {
            step_adapter.step_size()
        } else {
            step_adapter.final_step_size()
        };

        // Scale RAM proposal by current step size
        let scale_factor = current_step_size / base_step;
        let current_view = ParameterVectorView::new(&current_values);
        let proposed_from_ram = ram.propose(&current_view, &mut rng)?;
        let mut proposed_vec = ParameterVector::from_slice(&proposed_from_ram);

        // Apply scaling: proposed = scale_factor * proposed + current
        proposed_vec.scale(scale_factor);
        let current_vec = ParameterVector::from_slice(&current_values);
        proposed_vec.add_assign(&current_vec);
        let proposed_values = proposed_vec.as_slice().to_vec();

        // Update trace
        let mut proposed_trace = current_trace.clone();
        update_all_parameters(
            &mut proposed_trace,
            &parameter_addresses,
            &proposed_values,
            &distributions,
        )?;

        // Evaluate
        let mut eval_ctx = MCMCContext::new();
        let Ok((updated_trace, _)) = eval_ctx.replay_with_trace_inplace(proposed_trace.clone(), |ctx| program(ctx))
        else {
            continue;
        };

        let proposed_log_prob = updated_trace.total_log_prob();

        // MH ratio
        let log_ratio = proposed_log_prob - current_log_prob;
        let accept_prob = log_ratio.min(0.0).exp();

        // Update step size adapter during warmup
        if i < actual_warmup {
            step_adapter.update(accept_prob);
            acceptance_history.push(accept_prob);
            if acceptance_history.len() > 100 {
                acceptance_history.remove(0);
            }
        }

        // Accept/reject
        let u = uniform(0.0, 1.0).sample(&mut rng);
        let accepted = u < accept_prob;

        if accepted {
            current_trace = eval_ctx.clone_trace();
            current_log_prob = proposed_log_prob;
            current_values.clone_from_slice(&proposed_values);
            accepts = accepts.saturating_add(1);
        }

        // Adapt RAM
        let current_view_adapt = ParameterVectorView::new(&current_values);
        let proposed_view_adapt = ParameterVectorView::new(&proposed_values);
        ram.adapt(&current_view_adapt, &proposed_view_adapt, accepted);

        // Store samples after warmup
        let post_warmup = i.saturating_sub(actual_warmup);
        #[allow(clippy::arithmetic_side_effects)] // Safe: modulo cannot overflow
        let should_store = i >= actual_warmup && post_warmup % config.thin == 0;
        if should_store {
            // Store output
            let output_address = parameter_addresses
                .get(output_addr)
                .ok_or_else(|| InferenceError::Algorithm("Output address index out of bounds".into()))?;
            let output_site = current_trace
                .get(output_address)
                .ok_or_else(|| InferenceError::Algorithm("Output parameter lost".into()))?;
            samples.push(output_site.value);

            // Store all parameters
            for addr in &parameter_addresses {
                let site = current_trace
                    .get(addr)
                    .ok_or_else(|| InferenceError::Algorithm("Parameter not found".into()))?;
                parameter_samples
                    .get_mut(addr)
                    .ok_or_else(|| InferenceError::Algorithm("Parameter samples missing".into()))?
                    .push(site.value);
            }
        }

        // Progress
        if i > 0 && i % 100 == 0 {
            let acceptance_rate = accepts as f64 / i as f64;
            debug!(
                "Chain {} iteration {}: acceptance rate {:.1}%, step size {:.6}",
                chain_id,
                i,
                acceptance_rate * 100.0,
                current_step_size
            );
        }

        if let Some(p) = progress {
            p.fetch_add(1, Ordering::Relaxed);
        }

        i = i.saturating_add(1);
    }

    let total_iterations = i;
    let acceptance_rate = accepts as f64 / total_iterations as f64;

    info!(
        "Tuned adaptive chain {} completed: {} iterations, {:.1}% acceptance rate",
        chain_id,
        total_iterations,
        acceptance_rate * 100.0
    );

    Ok((samples, parameter_samples, acceptance_rate))
}

/// Helper functions (same as in `adaptive_chain.rs` but included for completeness)
#[allow(dead_code)] // Helper for run_tuned_adaptive_chain
fn extract_parameters(
    trace: &ExecutionTrace,
    addresses: &[Address],
) -> Result<(ParameterVector, Vec<CompactDistribution>), InferenceError> {
    let n = addresses.len();
    let mut values = ParameterVector::zeros(n);
    let mut distributions = Vec::with_capacity(n);

    for (i, addr) in addresses.iter().enumerate() {
        let site = trace
            .get(addr)
            .ok_or_else(|| InferenceError::Algorithm("Parameter not found in trace".into()))?;

        distributions.push(site.distribution);
        if let Some(elem) = values.get_mut(i) {
            *elem = transform_to_unconstrained(site.value, &site.distribution);
        }
    }
    Ok((values, distributions))
}

#[allow(dead_code)] // Helper for run_tuned_adaptive_chain
fn update_all_parameters(
    trace: &mut ExecutionTrace,
    addresses: &[Address],
    values: &[f64],
    distributions: &[CompactDistribution],
) -> Result<(), InferenceError> {
    for (i, addr) in addresses.iter().enumerate() {
        let dist = distributions
            .get(i)
            .ok_or_else(|| InferenceError::Algorithm("Distribution index out of bounds".into()))?;
        let value = values
            .get(i)
            .ok_or_else(|| InferenceError::Algorithm("Values index out of bounds".into()))?;
        let constrained_value = transform_from_unconstrained(*value, dist);

        trace
            .update_value(addr, constrained_value, 0.0)
            .map_err(|_| InferenceError::Algorithm("Failed to update parameter".into()))?;
    }
    Ok(())
}
