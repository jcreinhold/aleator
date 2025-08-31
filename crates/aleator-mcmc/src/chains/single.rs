//! Chain execution logic for MCMC sampling.
//!
//! This module contains the core chain execution logic for Random Scan
//! Metropolis-Hastings, including initialization and the main sampling loop.

use crate::api::config::{InitMethod, MCMCConfig};
use crate::api::error::{InferenceError, ParameterNotFoundError, ProgramExecutionError};
use crate::parameters::parameter::ParameterInfo;
use crate::parameters::trace::ExecutionTrace;
use crate::sampling::acceptance::sample_discrete_exact;
use crate::sampling::context::MCMCContext;
use crate::sampling::proposal::{clamp_to_distribution_bounds, evaluate_at_parameter_with_delta};
use aleator_address::Address;
use aleator_distributions::sampling::new_rng_seeded;
use aleator_distributions::{Distribution, uniform};
use aleator_model::ContextError;
use fxhash::FxHashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use tracing::{debug, info, instrument, trace, warn};

/// Result type for chain execution
pub type ChainResult = (Vec<f64>, FxHashMap<Address, Vec<f64>>, f64);

/// Run a Random Scan Metropolis-Hastings chain.
///
/// This is the core MCMC sampling loop that:
/// 1. Initializes all parameters
/// 2. Runs warmup iterations
/// 3. Collects samples with thinning
/// 4. Tracks acceptance rates
///
/// # Returns
///
/// Returns (samples, `parameter_samples`, `acceptance_rate`) where:
/// - samples: The output parameter values
/// - `parameter_samples`: All parameter values indexed by address
/// - `acceptance_rate`: Overall chain acceptance rate
///
/// # Errors
///
/// Returns `InferenceError` if:
/// - The program execution fails
/// - No parameters are found in the model
/// - Parameter addresses are not found in the trace
/// - Numerical instabilities occur
#[allow(clippy::cognitive_complexity)]
#[instrument(skip(program, progress), fields(chain_id))]
pub fn run_random_scan_chain<F>(
    program: F,
    config: &MCMCConfig,
    base_step_size: f64,
    chain_id: usize,
    progress: Option<&AtomicUsize>,
) -> Result<ChainResult, InferenceError>
where
    F: Fn(&mut MCMCContext) -> Result<f64, ContextError> + Send + Sync,
{
    let mut rng = new_rng_seeded(config.seed.unwrap_or(0).saturating_add(chain_id as u64));

    // Calculate actual number of samples after thinning
    let thinned_samples = config.samples.div_ceil(config.thin); // Round up
    let mut samples = Vec::with_capacity(thinned_samples);
    let total_iterations = config.warmup.saturating_add(config.samples);

    // Calculate rough capacity estimate for arena-like allocation optimization
    // We estimate based on typical model sizes since we don't know parameter count yet
    // This will be refined after parameter discovery
    let rough_capacity_hint = total_iterations.saturating_mul(10); // Assume ~10 parameters initially

    // Initialize chain by extracting ALL parameters
    // Use chain-specific seed for deterministic initialization
    let init_seed = config.seed.unwrap_or(0).saturating_add(chain_id as u64);
    let (mut parameters, template_trace, output_param_idx) = initialize_all_parameters(
        &program,
        init_seed,
        &config.init_method,
        base_step_size,
        Some(rough_capacity_hint),
    )?;

    // Calculate refined capacity estimate now that we know parameter count
    // Each iteration does: 1 sample lookup + 1 proposal evaluation (trace clone + modify)
    // Formula: parameters × iterations × operations_per_iteration
    let estimated_trace_sites = parameters.len().saturating_mul(total_iterations) << 1;
    let refined_capacity_hint = (estimated_trace_sites as f64 * 1.2) as usize; // 20% buffer

    tracing::info!(
        chain_id = chain_id,
        parameters = parameters.len(),
        total_iterations = total_iterations,
        estimated_sites = estimated_trace_sites,
        initial_capacity_hint = rough_capacity_hint,
        refined_capacity_hint = refined_capacity_hint,
        memory_estimate_kb = refined_capacity_hint.saturating_mul(std::mem::size_of::<ExecutionTrace>()) / 1024,
        "Refined trace capacity estimate for arena-like allocation optimization"
    );

    if parameters.is_empty() {
        return Err(InferenceError::Algorithm("No parameters found in model".into()));
    }

    // Verify arena allocation effectiveness
    let init_stats = template_trace.allocation_stats();
    info!(
        chain_id = chain_id,
        parameter_count = parameters.len(),
        total_iterations = total_iterations,
        warmup = config.warmup,
        samples = config.samples,
        thinning = config.thin,
        samples_to_store = thinned_samples,
        initial_trace_capacity = init_stats.sites_capacity,
        initial_trace_length = init_stats.sites_length,
        expected_peak_usage = estimated_trace_sites,
        arena_efficiency = if init_stats.sites_capacity > 0 {
            format!(
                "{:.1}%",
                (estimated_trace_sites as f64 / init_stats.sites_capacity as f64) * 100.0
            )
        } else {
            "N/A".to_string()
        },
        "Initialized random scan chain with arena-like allocation optimization"
    );

    // Pre-allocate parameter sample storage with exact capacity to avoid reallocation.
    // This is a critical performance optimization: each parameter will have exactly
    // thinned_samples values after thinning, so we allocate that capacity upfront. This prevents
    // the underlying Vec from needing to grow (and thus reallocate/copy) during sampling.
    let mut parameter_samples: FxHashMap<Address, Vec<f64>> = FxHashMap::default();
    parameter_samples.reserve(parameters.len()); // Pre-size the HashMap too

    for param in &parameters {
        parameter_samples.insert(param.address, Vec::with_capacity(thinned_samples));
    }

    // Current state tracks all parameter values in unconstrained space
    let mut current_trace = template_trace;
    let mut current_log_prob = current_trace.total_log_prob();

    // Log initial state for debugging stuck chains
    info!(
        chain_id = chain_id,
        initial_log_prob = current_log_prob,
        num_parameters = parameters.len(),
        total_iterations = total_iterations,
        warmup = config.warmup,
        "Starting MCMC chain"
    );

    // Log initial parameter values
    for param in &parameters {
        if let Some(site) = current_trace.get(&param.address) {
            debug!(
                chain_id = chain_id,
                parameter = %param.address,
                initial_value = site.value,
                step_size = param.step_size,
                "Initial parameter state"
            );
        }
    }

    for i in 0..total_iterations {
        aleator_tracy::profile_zone!("mcmc_iter", {
            // Store sample after warmup (current state, regardless of whether we update)
            // Apply thinning: only store every nth sample
            if i >= config.warmup {
                let post_warmup_iter = i.saturating_sub(config.warmup);
                if config.thin > 0 && (post_warmup_iter.checked_rem(config.thin) == Some(0)) {
                    let output_param = parameters
                        .get(output_param_idx)
                        .ok_or_else(|| InferenceError::Algorithm("Invalid output parameter index".into()))?;
                    let output_site = current_trace
                        .get(&output_param.address)
                        .ok_or_else(|| InferenceError::Algorithm("Output parameter not found".into()))?;
                    samples.push(output_site.value);

                    // Log stored samples to diagnose stuck chains
                    if post_warmup_iter < config.thin.saturating_mul(5) {
                        debug!(
                            iteration = i,
                            chain_id = chain_id,
                            sample_index = post_warmup_iter.checked_div(config.thin).unwrap_or(0),
                            stored_value = output_site.value,
                            parameter = %output_param.address,
                            "Stored sample after warmup"
                        );
                    }

                    // Store all parameter values. We iterate through our known parameters
                    // rather than the trace to maintain consistent ordering and avoid the
                    // overhead of dynamic address lookups. This is safe because we know
                    // all parameters exist in the trace (established during initialization).
                    for param in &parameters {
                        // Get the parameter value from the trace. This should always succeed
                        // because we initialized the parameter list from the trace, but we handle
                        // the error case for robustness.
                        let site = current_trace.get(&param.address).ok_or_else(|| {
                            InferenceError::ParameterNotFound(ParameterNotFoundError {
                                parameter: param.address.to_string(),
                                context: "in trace during sampling",
                            })
                        })?;
                        let param_samples = parameter_samples.get_mut(&param.address).ok_or_else(|| {
                            InferenceError::ParameterNotFound(ParameterNotFoundError {
                                parameter: param.address.to_string(),
                                context: "in samples map",
                            })
                        })?;
                        param_samples.push(site.value);
                    }
                }
            }

            // Randomly select parameter to update (uniform selection for detailed balance)
            let param_idx = uniform(0.0, parameters.len() as f64).sample(&mut rng) as usize;
            let param = parameters
                .get_mut(param_idx)
                .ok_or_else(|| InferenceError::Algorithm("Invalid parameter index".into()))?;

            // **PERFORMANCE OPTIMIZATION**: Single lookup eliminates 2-3 redundant hash operations
            // Previous approach: separate calls to get(), get_compact_distribution(), and create_proposal_delta()
            // New approach: single call returning all required information
            let (current_site, compact_dist, precomputed_delta) = current_trace
                .get_parameter_mcmc_info(&param.address)
                .ok_or_else(|| InferenceError::Algorithm("Parameter not found in trace".into()))?;

            // Debug: log distribution info
            if i < 10 || i % 1000 == 0 || param.address.to_string() == "z" {
                debug!(
                    parameter = %param.address,
                    distribution = compact_dist.type_name(),
                    is_discrete = compact_dist.is_discrete_tractable(),
                    current_value = current_site.value,
                    "Checking parameter type"
                );
            }

            // Check if this is a discrete parameter with tractable support
            if compact_dist.is_discrete_tractable() {
                // Use exact conditional sampling for discrete parameters
                let support = compact_dist
                    .discrete_support()
                    .ok_or_else(|| InferenceError::Algorithm("Failed to get discrete support".into()))?;

                // Always log when we use exact sampling for debugging
                info!(
                    parameter = %param.address,
                    distribution = compact_dist.type_name(),
                    support_size = support.len(),
                    iteration = i,
                    "Using exact conditional sampling for discrete parameter"
                );

                // Sample from exact conditional distribution
                match sample_discrete_exact(&program, param, support, &mut current_trace, &mut rng) {
                    Ok((new_value, new_log_prob)) => {
                        current_log_prob = new_log_prob;
                        param.accepts = param.accepts.saturating_add(1); // Exact sampling always "accepts"
                        param.proposals = param.proposals.saturating_add(1);

                        debug!(
                            parameter = %param.address,
                            new_value = new_value,
                            "Sampled from exact conditional (100% efficiency)"
                        );
                    }
                    Err(e) => {
                        warn!(
                            parameter = %param.address,
                            error = %e,
                            "Failed exact sampling, skipping update"
                        );
                    }
                }
            } else {
                // Use standard Metropolis-Hastings for continuous parameters
                param.proposals = param.proposals.saturating_add(1);

                let proposal = compact_dist.propose(current_site.value, param.step_size, &mut rng);

                // Log all proposals during warmup to diagnose stuck chains
                if i < 20 || i % 100 == 0 {
                    debug!(
                        iteration = i,
                        chain_id = chain_id,
                        parameter = %param.address,
                        proposed_value = proposal,
                        current_value = current_site.value,
                        step_size = param.step_size,
                        "Random scan proposal"
                    );
                }

                // **PERFORMANCE OPTIMIZATION**: Use pre-computed delta to avoid redundant hash lookup
                // The delta was already computed during the optimized parameter info retrieval above
                let proposed_state_result =
                    evaluate_at_parameter_with_delta(&program, proposal, &mut current_trace, precomputed_delta);

                // Handle acceptance/rejection with rollback capability
                match proposed_state_result {
                    Ok((proposed_state, delta)) => {
                        // Compute Metropolis-Hastings acceptance ratio
                        // For transformed proposals (Beta, Gamma), we need Jacobian adjustment:
                        // log(α) = log(p(θ'|x)) - log(p(θ|x)) + log(q(θ|θ')) - log(q(θ'|θ))
                        // The proposal ratio term comes from the Jacobian of the transformation
                        let log_jacobian = compact_dist.log_jacobian_adjustment(current_site.value, proposal);
                        let log_ratio = proposed_state.log_prob - current_log_prob + log_jacobian;
                        let accept_prob = log_ratio.min(0.0).exp();

                        // Enhanced logging for stuck chain diagnosis
                        if i < 20 || i % 100 == 0 || accept_prob < 0.01 {
                            debug!(
                                iteration = i,
                                chain_id = chain_id,
                                parameter = %param.address,
                                current_log_prob = current_log_prob,
                                proposed_log_prob = proposed_state.log_prob,
                                log_jacobian = log_jacobian,
                                log_ratio = log_ratio,
                                accept_prob = accept_prob,
                                "Metropolis-Hastings ratio calculation"
                            );
                        }

                        // Log Jacobian adjustment for debugging (only for transformed proposals)
                        if log_jacobian != 0.0 && (i < 5 || i % 1000 == 0) {
                            trace!(
                                parameter = %param.address,
                                distribution = compact_dist.type_name(),
                                log_jacobian = log_jacobian,
                                "Applied Jacobian adjustment for transformed proposal"
                            );
                        }

                        // Simple multiplicative step size adaptation during warmup
                        // Only adapt every 50 iterations for efficiency (following old implementation)
                        if i < config.warmup && i > 0 && i % 50 == 0 {
                            param.adapt_step_size();
                        }

                        // Accept or reject based on MH criterion
                        let u = uniform(0.0, 1.0).sample(&mut rng);
                        if u < accept_prob {
                            // ACCEPT: The trace has already been modified in-place
                            // No need to update_value - it's already done!
                            current_log_prob = proposed_state.log_prob;
                            param.accepts = param.accepts.saturating_add(1);

                            if i < 20 || i % 100 == 0 {
                                debug!(
                                    iteration = i,
                                    chain_id = chain_id,
                                    parameter = %param.address,
                                    old_value = delta.old_value,
                                    new_value = proposal,
                                    accept_prob = accept_prob,
                                    uniform_draw = u,
                                    "ACCEPTED proposal (trace updated)"
                                );
                            }
                        } else {
                            // REJECT: Rollback the trace to its original state
                            current_trace.rollback_proposal(&delta).map_err(|_| {
                                InferenceError::Algorithm(
                                    "Failed to rollback rejected proposal - trace corrupted".into(),
                                )
                            })?;

                            if i < 20 || i % 100 == 0 {
                                debug!(
                                    iteration = i,
                                    chain_id = chain_id,
                                    parameter = %param.address,
                                    proposed_value = proposal,
                                    current_value = delta.old_value,
                                    accept_prob = accept_prob,
                                    uniform_draw = u,
                                    "REJECTED proposal (trace rolled back)"
                                );
                            }
                        }
                    }
                    Err(InferenceError::NumericalInstability(_)) => {
                        // Auto-reject numerical instabilities
                        // No rollback needed as evaluate_at_parameter would have failed
                        // before modifying the trace
                        tracing::trace!(
                            parameter = %param.address,
                            proposed_value = proposal,
                            "Auto-rejected due to numerical instability"
                        );
                    }
                    Err(e) => return Err(e),
                }
            }

            // Log adaptation progress during warmup (matches old implementation pattern)
            if i < config.warmup && i > 0 && i % 200 == 0 {
                debug!(
                    parameter = %param.address,
                    acceptance_rate = format!("{:.1}%", param.acceptance_rate() * 100.0),
                    step_size = param.step_size,
                    target_accept = param.state.target_accept,
                    "Warmup adaptation progress"
                );
            }

            // Update progress
            if let Some(p) = progress {
                p.fetch_add(1, Ordering::Relaxed);
            }

            // No step size finalization needed - using fixed step sizes throughout

            // Mark frame boundary for tracy iteration timing
            aleator_tracy::profile_frame!();
        }); // End mcmc_iter zone
    }

    // Compute overall acceptance rate
    let total_accepts: usize = parameters.iter().map(|p| p.accepts).sum();
    let total_proposals: usize = parameters.iter().map(|p| p.proposals).sum();
    let acceptance_rate = if total_proposals > 0 {
        total_accepts as f64 / total_proposals as f64
    } else {
        0.0
    };

    info!(
        chain_id = chain_id,
        acceptance_rate = format!("{:.1}%", 100.0 * acceptance_rate),
        thinning = config.thin,
        stored_samples = samples.len(),
        total_post_warmup_iters = config.samples,
        "Random scan chain completed"
    );

    // Log per-parameter statistics
    for param in &parameters {
        debug!(
            parameter = %param.address,
            acceptance_rate = format!("{:.1}%", param.acceptance_rate() * 100.0),
            final_step_size = param.step_size,
            "Parameter statistics"
        );
    }

    // Log allocation statistics to verify arena-like behavior effectiveness
    let allocation_stats = current_trace.allocation_stats();
    tracing::info!(
        chain_id = chain_id,
        sites_capacity = allocation_stats.sites_capacity,
        sites_used = allocation_stats.sites_length,
        utilization_percent = format!("{:.1}%", allocation_stats.sites_utilization * 100.0),
        wasted_capacity = allocation_stats.wasted_sites_capacity,
        memory_used_kb = allocation_stats.estimated_memory_bytes / 1024,
        "Arena allocation performance statistics"
    );

    // Warn if utilization is poor (suggests capacity estimation issues)
    if allocation_stats.sites_capacity > 0 {
        let utilization = allocation_stats.sites_utilization;
        if utilization < 0.5 {
            tracing::warn!(
                utilization_percent = format!("{:.1}%", utilization * 100.0),
                wasted_sites = allocation_stats.wasted_sites_capacity,
                "Low arena utilization - consider reducing capacity estimate"
            );
        } else if utilization > 0.95 {
            tracing::warn!(
                utilization_percent = format!("{:.1}%", utilization * 100.0),
                "High arena utilization - trace may have grown beyond initial capacity"
            );
        }
    }

    Ok((samples, parameter_samples, acceptance_rate))
}

/// Initialize all parameters by running the program once.
///
/// Returns (parameters, trace, `output_param_idx`) where `output_param_idx`
/// is the index of the parameter returned by the model (for sampling).
///
/// Takes a seed to ensure deterministic initialization and optional capacity
/// hint for arena-like trace allocation optimization.
///
/// # Initialization Methods
///
/// - `FromPrior`: Sample initial values from the prior distributions (default)
/// - `Fixed(value)`: Initialize all parameters to a fixed value
/// - `Dispersed{center, scale}`: Initialize with random dispersion around center
///
/// # Errors
///
/// Returns `InferenceError` if:
/// - The program execution fails
/// - No sampled parameters are found in the trace
/// - Failed to update parameter values during initialization
pub fn initialize_all_parameters<F>(
    program: &F,
    seed: u64,
    init_method: &InitMethod,
    base_step_size: f64,
    capacity_hint: Option<usize>,
) -> Result<(Vec<ParameterInfo>, ExecutionTrace, usize), InferenceError>
where
    F: Fn(&mut MCMCContext) -> Result<f64, ContextError>,
{
    // Create context with capacity hint if provided for arena-like allocation
    let mut ctx = if let Some(hint) = capacity_hint {
        tracing::debug!(
            seed = seed,
            capacity_hint = hint,
            "Initializing parameters with arena-like trace pre-allocation"
        );
        MCMCContext::with_seed_and_capacity(seed, hint)
    } else {
        MCMCContext::with_seed(seed)
    };
    let output_value = program(&mut ctx).map_err(|e| {
        InferenceError::ProgramExecution(ProgramExecutionError {
            context: "Failed to run initial program",
            source: Box::new(e),
        })
    })?;

    let trace = ctx.trace();

    // Extract all sampled (non-observed) parameters
    let all_params: Vec<_> = trace.iter().filter(|site| !site.is_observed).collect();

    if all_params.is_empty() {
        return Err(InferenceError::Algorithm("No sampled parameters found in trace".into()));
    }

    info!(
        parameter_count = all_params.len(),
        init_method = ?init_method,
        "Found parameters in model, applying initialization method"
    );

    // Apply initialization method if not FromPrior
    let (final_trace, final_output_value) = match init_method {
        InitMethod::FromPrior => {
            // Use the values sampled from the prior
            (trace.clone(), output_value)
        }
        InitMethod::Fixed(fixed_value) => {
            // Initialize all parameters to a fixed value
            debug!(fixed_value = fixed_value, "Applying Fixed initialization");

            // Clone trace for modification
            let mut modified_trace = trace.clone();

            // Update all parameter values with the fixed value
            for param_site in &all_params {
                // Clamp value to valid range based on distribution type
                let bounded_value = clamp_to_distribution_bounds(
                    *fixed_value,
                    param_site.distribution.type_name(),
                    &param_site.distribution,
                );

                debug!(
                    address = %param_site.address,
                    distribution = param_site.distribution.type_name(),
                    original_value = fixed_value,
                    bounded_value = bounded_value,
                    "Setting fixed parameter value"
                );

                modified_trace
                    .update_value(&param_site.address, bounded_value, 0.0)
                    .map_err(|e| InferenceError::Algorithm(format!("Failed to update parameter value: {e}").into()))?;
            }

            // Re-run program to compute correct log probabilities
            let mut replay_ctx = MCMCContext::with_seed(seed);
            let (updated_trace, new_output) = replay_ctx
                .replay_with_trace_inplace(modified_trace, |ctx| program(ctx))
                .map_err(|e| {
                    InferenceError::ProgramExecution(ProgramExecutionError {
                        context: "Failed to re-run program with fixed initialization",
                        source: Box::new(e),
                    })
                })?;

            (updated_trace, new_output)
        }
        InitMethod::Dispersed { center, scale } => {
            // Initialize with random dispersion around center
            debug!(center = center, scale = scale, "Applying Dispersed initialization");

            // Clone trace for modification
            let mut modified_trace = trace.clone();

            // Create RNG for dispersed initialization
            let mut rng = new_rng_seeded(seed.wrapping_add(42)); // Different seed for dispersion
            use aleator_distributions::normal;

            // Update all parameter values with dispersed values
            for param_site in &all_params {
                let init_value = normal(*center, *scale).sample(&mut rng);

                // Clamp value to valid range based on distribution type
                let bounded_value = clamp_to_distribution_bounds(
                    init_value,
                    param_site.distribution.type_name(),
                    &param_site.distribution,
                );

                debug!(
                    address = %param_site.address,
                    distribution = param_site.distribution.type_name(),
                    original_value = init_value,
                    bounded_value = bounded_value,
                    "Setting dispersed parameter value"
                );

                modified_trace
                    .update_value(&param_site.address, bounded_value, 0.0)
                    .map_err(|e| InferenceError::Algorithm(format!("Failed to update parameter value: {e}").into()))?;
            }

            // Re-run program to compute correct log probabilities
            let mut replay_ctx = MCMCContext::with_seed(seed);
            let (updated_trace, new_output) = replay_ctx
                .replay_with_trace_inplace(modified_trace, |ctx| program(ctx))
                .map_err(|e| {
                    InferenceError::ProgramExecution(ProgramExecutionError {
                        context: "Failed to re-run program with dispersed initialization",
                        source: Box::new(e),
                    })
                })?;

            (updated_trace, new_output)
        }
    };

    // Create ParameterInfo for each parameter
    let mut parameters = Vec::with_capacity(all_params.len());
    let mut output_idx = 0;

    for (i, param_site) in all_params.iter().enumerate() {
        debug!(
            index = i,
            address = %param_site.address,
            value = param_site.value,
            distribution = %param_site.distribution.type_name(),
            "Parameter details"
        );

        parameters.push(ParameterInfo::from_site(param_site, base_step_size));

        // Find which parameter corresponds to the output
        if (param_site.value - final_output_value).abs() < 1e-10 {
            output_idx = i;
        }
    }

    Ok((parameters, final_trace, output_idx))
}
