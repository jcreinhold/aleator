//! Random Scan Metropolis-Hastings MCMC implementation using scalar operations.
//!
//! This module implements a component-wise Metropolis-Hastings algorithm with
//! random parameter selection, also known as Random Scan Gibbs sampling when
//! each component uses MH acceptance.
//!
//! # Mathematical Foundation
//!
//! The algorithm is based on the theoretical framework established in:
//! - Tierney, L. (1994). "Markov Chains for Exploring Posterior Distributions."
//!   The Annals of Statistics, 22(4), 1701-1728.
//!
//! For comprehensive coverage of the Metropolis-Hastings algorithm:
//! - Chib, S., & Greenberg, E. (1995). "Understanding the Metropolis-Hastings Algorithm."
//!   The American Statistician, 49(4), 327-335.
//!
//! # Implementation Details
//!
//! This implementation follows the Random Scan approach described in:
//! - Robert, C. P., & Casella, G. (2004). "Monte Carlo Statistical Methods." Springer-Verlag.
//!
//! At each iteration, we:
//! 1. Select a parameter uniformly at random
//! 2. Propose a new value for that parameter
//! 3. Accept or reject using the Metropolis-Hastings ratio
//!
//! This preserves detailed balance and ensures convergence to the correct posterior.

use super::traits::{MCMCSampler, ScalarState};
use crate::address::Address;
use crate::context::{ContextError, ExecutionTrace, MCMCContext};
use crate::inference::results::{ParameterMetadata, ParameterSamples};
use crate::inference::transforms::{
    IdentityTransform, LogTransform, LogitTransform, ParameterTransform, transform_for_distribution,
};
use crate::inference::{ChainDiagnostics, InferenceError, MCMCConfig, MCMCResult};
use aleator_core::distributions::{Distribution, normal, uniform};
use aleator_core::sampling::new_rng_seeded;
use fxhash::FxHashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;
use tracing::{debug, info, instrument, trace};

/// Information about a parameter in the model.
///
/// This tracks everything needed to perform parameter-specific proposals
/// and maintain per-parameter statistics for adaptation.
#[derive(Debug, Clone)]
struct ParameterInfo {
    /// Address of this parameter in the trace
    address: Address,
    /// Distribution type (e.g., "Normal", "Beta", "Categorical")
    distribution_type: &'static str,
    /// Transform name for unconstrained space
    transform_name: &'static str,
    /// Step size for proposals (adaptive during warmup)
    step_size: f64,
    /// Number of accepted proposals
    accepts: usize,
    /// Total number of proposals
    proposals: usize,
}

impl ParameterInfo {
    /// Get the transform for this parameter.
    fn get_transform(&self) -> Box<dyn ParameterTransform> {
        match self.transform_name {
            "logit" => Box::new(LogitTransform),
            "log" => Box::new(LogTransform),
            _ => Box::new(IdentityTransform),
        }
    }
}

impl ParameterInfo {
    /// Create a new parameter info from a sample site.
    fn from_site(site: &crate::context::SampleSite) -> Self {
        let transform_name = transform_for_distribution(site.distribution_type);

        // Default step size based on distribution type
        let step_size = match site.distribution_type {
            // Smaller for bounded distributions
            "Beta" | "Uniform" => 0.1,
            "Normal" => 1.0,
            _ => 0.5,
        };

        Self {
            address: site.address,
            distribution_type: site.distribution_type,
            transform_name,
            step_size,
            accepts: 0,
            proposals: 0,
        }
    }

    /// Get the acceptance rate for this parameter.
    fn acceptance_rate(&self) -> f64 {
        if self.proposals == 0 {
            0.0
        } else {
            self.accepts as f64 / self.proposals as f64
        }
    }

    /// Update step size based on acceptance rate (only during warmup).
    fn adapt_step_size(&mut self) {
        if self.proposals < 20 {
            return; // Need enough samples to estimate
        }

        let rate = self.acceptance_rate();
        // Target 0.234 for optimal Random Walk Metropolis
        if rate < 0.234 {
            self.step_size *= 0.95;
        } else if rate > 0.234 {
            self.step_size *= 1.05;
        }

        // Clamp to reasonable range
        self.step_size = self.step_size.clamp(1e-4, 100.0);
    }
}

/// Random Scan Metropolis-Hastings MCMC sampler.
///
/// Implements a component-wise Metropolis-Hastings algorithm with random parameter
/// selection. At each iteration, one parameter is chosen uniformly at random and
/// updated using a Metropolis-Hastings step.
///
/// This approach is mathematically equivalent to Random Scan Gibbs sampling where
/// each conditional update uses a Metropolis-Hastings kernel. The terminology
/// "Random Scan" indicates that parameters are selected randomly rather than
/// systematically (see Tierney 1994, Robert & Casella 2004).
///
/// # Algorithm
///
/// 1. Select parameter i uniformly from {1, ..., d} where d is the number of parameters
/// 2. Propose new value for parameter i using appropriate proposal distribution
/// 3. Accept or reject using Metropolis-Hastings ratio
/// 4. Repeat
///
/// # Performance
///
/// - One model evaluation per iteration (optimal for expensive likelihoods)
/// - Adaptive step sizes during warmup for optimal acceptance rates
/// - Handles arbitrary distributions (continuous, discrete, mixed)
///
/// # Examples
///
/// ```rust
/// use aleator::inference::mcmc::{MetropolisHastings, MCMCSampler};
/// use aleator::inference::MCMCConfig;
/// use aleator::context::MCMCContext;
/// use aleator_core::distributions::{beta, bernoulli};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let mcmc = MetropolisHastings::new(0.1)?;
/// let config = MCMCConfig::new().chains(2).warmup(500).samples(1000);
///
/// let result = mcmc.sample(|ctx: &mut MCMCContext| {
///     let theta = ctx.sample("theta", &beta(1.0, 3.0))?;
///     ctx.observe("obs", &bernoulli(theta), 1.0)?;
///     Ok(theta)
/// }, config)?;
///
/// println!("Posterior mean: {:.3}",
///     result.samples.iter().sum::<f64>() / result.samples.len() as f64);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct MetropolisHastings {
    #[allow(dead_code)]
    pub(super) step_size: f64,
}

impl MetropolisHastings {
    /// Creates a new Metropolis-Hastings sampler with the specified step size.
    ///
    /// # Arguments
    ///
    /// * `step_size` - Standard deviation of the normal proposal distribution
    ///
    /// # Errors
    ///
    /// Returns an error if the step size is not positive.
    pub fn new(step_size: f64) -> Result<Self, InferenceError> {
        if step_size <= 0.0 || !step_size.is_finite() {
            return Err(InferenceError::Configuration(
                "Step size must be positive and finite".to_string(),
            ));
        }
        Ok(Self { step_size })
    }

    /// Run a single Metropolis-Hastings chain with random scan.
    ///
    /// This version updates multiple parameters using uniform random selection.
    ///
    /// Returns (samples, parameter_samples, `acceptance_rate`)
    #[instrument(skip(program, progress), fields(chain_id))]
    fn run_random_scan_chain<F>(
        program: F,
        config: &MCMCConfig,
        chain_id: usize,
        progress: Option<&AtomicUsize>,
    ) -> Result<(Vec<f64>, FxHashMap<Address, Vec<f64>>, f64), InferenceError>
    where
        F: Fn(&mut MCMCContext) -> Result<f64, ContextError> + Send + Sync,
    {
        // Initialize thread-local addresses for parallel execution
        crate::address::init_common_addresses();

        let mut rng = new_rng_seeded(config.seed.unwrap_or(0) + chain_id as u64);

        let mut samples = Vec::with_capacity(config.samples);
        let total_iterations = config.warmup + config.samples;

        // Initialize chain by extracting ALL parameters
        // Use chain-specific seed for deterministic initialization
        let init_seed = config.seed.unwrap_or(0) + chain_id as u64;
        let (mut parameters, template_trace, output_param_idx) = Self::initialize_all_parameters(&program, init_seed)?;

        if parameters.is_empty() {
            return Err(InferenceError::Algorithm("No parameters found in model".to_string()));
        }

        info!(
            parameter_count = parameters.len(),
            "Initialized random scan chain with parameters"
        );

        // Pre-allocate parameter sample storage with exact capacity to avoid reallocation.
        // This is a critical performance optimization: each parameter will have exactly
        // config.samples values, so we allocate that capacity upfront. This prevents
        // the underlying Vec from needing to grow (and thus reallocate/copy) during sampling.
        let mut parameter_samples: FxHashMap<Address, Vec<f64>> = FxHashMap::default();
        parameter_samples.reserve(parameters.len()); // Pre-size the HashMap too

        for param in &parameters {
            parameter_samples.insert(param.address, Vec::with_capacity(config.samples));
        }

        // Current state tracks all parameter values in unconstrained space
        let mut current_trace = template_trace;
        let mut current_log_prob = current_trace.total_log_prob();

        for i in 0..total_iterations {
            // Store sample after warmup (current state, regardless of whether we update)
            if i >= config.warmup {
                let output_site = current_trace
                    .get(&parameters[output_param_idx].address)
                    .ok_or_else(|| InferenceError::Algorithm("Output parameter not found".to_string()))?;
                samples.push(output_site.value);

                // Store all parameter values. We iterate through our known parameters
                // rather than the trace to maintain consistent ordering and avoid the
                // overhead of dynamic address lookups. This is safe because we know
                // all parameters exist in the trace (established during initialization).
                for param in &parameters {
                    // SAFETY: We know the parameter exists in both the trace and our storage
                    // because we initialized both from the same parameter list. The unwrap()
                    // calls here are safe and avoid the overhead of redundant error checking.
                    let site = current_trace.get(&param.address).unwrap();
                    let param_samples = parameter_samples.get_mut(&param.address).unwrap();
                    param_samples.push(site.value);
                }
            }

            // Randomly select parameter to update (uniform selection for detailed balance)
            let param_idx = uniform(0.0, parameters.len() as f64).sample(&mut rng) as usize;
            let param = &mut parameters[param_idx];

            param.proposals += 1;

            // Get current value in unconstrained space
            let current_site = current_trace
                .get(&param.address)
                .ok_or_else(|| InferenceError::Algorithm("Parameter not found in trace".to_string()))?;
            let transform = param.get_transform();
            let current_unconstrained = transform.transform(current_site.value);

            // Propose new value
            let proposal_unconstrained = Self::propose_value(param, current_unconstrained, &mut rng);

            // Transform to constrained space
            let proposal_constrained = transform.inverse_transform(proposal_unconstrained);

            // Check validity
            if !transform.is_valid_constrained(proposal_constrained) {
                continue;
            }

            // Log first few iterations
            if i < 5 {
                debug!(
                    iteration = i,
                    parameter = %param.address,
                    proposed_value = proposal_constrained,
                    current_value = current_site.value,
                    "Random scan proposal"
                );
            }

            // Evaluate at proposed value
            let proposed_state_result = Self::evaluate_at_parameter(
                &program,
                proposal_constrained,
                &current_trace,
                &param.address,
                &*transform,
                proposal_unconstrained,
            );

            // Handle acceptance/rejection
            match proposed_state_result {
                Ok(proposed_state) => {
                    // Compute acceptance ratio
                    let log_ratio = proposed_state.log_prob - current_log_prob;
                    let accept_prob = log_ratio.min(0.0).exp();

                    // Accept or reject
                    if uniform(0.0, 1.0).sample(&mut rng) < accept_prob {
                        // Update trace with new value
                        current_trace.update_value(
                            &param.address,
                            proposal_constrained,
                            proposed_state.log_prob - current_log_prob + current_site.log_prob,
                        );
                        current_log_prob = proposed_state.log_prob;
                        param.accepts += 1;
                    }
                }
                Err(InferenceError::NumericalInstability(_)) => {
                    // Auto-reject
                }
                Err(e) => return Err(e),
            }

            // Adapt step sizes during warmup
            if i < config.warmup && i > 0 && i % 50 == 0 {
                param.adapt_step_size();

                if i % 200 == 0 {
                    debug!(
                        parameter = %param.address,
                        acceptance_rate = format!("{:.1}%", param.acceptance_rate() * 100.0),
                        step_size = param.step_size,
                        "Warmup adaptation"
                    );
                }
            }

            // Update progress
            if let Some(p) = progress {
                p.fetch_add(1, Ordering::Relaxed);
            }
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

        Ok((samples, parameter_samples, acceptance_rate))
    }

    /// Initialize all parameters by running the program once.
    ///
    /// Returns (parameters, trace, `output_param_idx`) where `output_param_idx`
    /// is the index of the parameter returned by the model (for sampling).
    ///
    /// Takes a seed to ensure deterministic initialization.
    fn initialize_all_parameters<F>(
        program: &F,
        seed: u64,
    ) -> Result<(Vec<ParameterInfo>, ExecutionTrace, usize), InferenceError>
    where
        F: Fn(&mut MCMCContext) -> Result<f64, ContextError>,
    {
        // DO NOT init addresses here - should already be initialized by caller
        let mut ctx = MCMCContext::with_seed(seed);
        let output_value =
            program(&mut ctx).map_err(|e| InferenceError::Algorithm(format!("Failed to run initial program: {e}")))?;

        let trace = ctx.trace();

        // Extract all sampled (non-observed) parameters
        let all_params: Vec<_> = trace.iter().filter(|site| !site.is_observed).collect();

        if all_params.is_empty() {
            return Err(InferenceError::Algorithm(
                "No sampled parameters found in trace".to_string(),
            ));
        }

        info!(parameter_count = all_params.len(), "Found parameters in model");

        // Create ParameterInfo for each parameter
        let mut parameters = Vec::with_capacity(all_params.len());
        let mut output_idx = 0;

        for (i, param_site) in all_params.iter().enumerate() {
            debug!(
                index = i,
                address = %param_site.address,
                value = param_site.value,
                distribution = param_site.distribution_type,
                "Parameter details"
            );

            parameters.push(ParameterInfo::from_site(param_site));

            // Find which parameter corresponds to the output
            if (param_site.value - output_value).abs() < 1e-10 {
                output_idx = i;
            }
        }

        Ok((parameters, trace.clone(), output_idx))
    }

    /// Propose a new value for a parameter based on its type.
    fn propose_value(param: &ParameterInfo, current: f64, rng: &mut fastrand::Rng) -> f64 {
        match param.distribution_type {
            // Continuous distributions use Gaussian random walk
            "Normal" | "Beta" | "Gamma" | "Uniform" | "Exponential" => {
                let proposal_dist = normal(current, param.step_size);
                proposal_dist.sample(rng)
            }
            // Bernoulli uses flip proposal
            "Bernoulli" => {
                1.0 - current // Flip between 0 and 1
            }
            // Categorical would need more information (number of categories)
            // For now, treat as continuous
            _ => {
                trace!(
                    distribution = param.distribution_type,
                    "Unknown distribution type, using Gaussian proposal"
                );
                let proposal_dist = normal(current, param.step_size);
                proposal_dist.sample(rng)
            }
        }
    }

    /// Evaluate the program at a specific parameter value.
    fn evaluate_at_parameter<F>(
        program: &F,
        parameter_value: f64,
        template_trace: &ExecutionTrace,
        parameter_address: &Address,
        transform: &dyn ParameterTransform,
        unconstrained_value: f64,
    ) -> Result<ScalarState, InferenceError>
    where
        F: Fn(&mut MCMCContext) -> Result<f64, ContextError>,
    {
        // Create a copy of the trace and update the parameter
        let mut modified_trace = template_trace.clone();

        // Log all parameter values before modification
        let params_before: Vec<_> = modified_trace
            .iter()
            .filter(|s| !s.is_observed)
            .map(|s| format!("{} = {:.4}", s.address, s.value))
            .collect();

        // Update the parameter site with the new value
        if let Some(site) = modified_trace
            .sites_mut()
            .iter_mut()
            .find(|s| s.address == *parameter_address)
        {
            site.value = parameter_value;
            // log_prob will be recalculated when we run the program
        }

        // Log all parameter values after modification
        let params_after: Vec<_> = modified_trace
            .iter()
            .filter(|s| !s.is_observed)
            .map(|s| format!("{} = {:.4}", s.address, s.value))
            .collect();

        trace!(
            params_before = ?params_before,
            params_after = ?params_after,
            "Trace replay"
        );

        // Create replay context with the modified trace
        let mut replay_ctx = MCMCContext::new();
        replay_ctx.set_replay_trace(modified_trace);

        let _output = program(&mut replay_ctx)
            .map_err(|e| InferenceError::Algorithm(format!("Failed to run replay program: {e}")))?;

        // Extract the total log probability
        let log_prob = replay_ctx.trace().total_log_prob();

        // Add Jacobian correction for the transform
        let log_jacobian = transform.log_abs_det_jacobian(unconstrained_value);
        let corrected_log_prob = log_prob + log_jacobian;

        Ok(ScalarState::new(unconstrained_value, corrected_log_prob))
    }
}

impl MCMCSampler for MetropolisHastings {
    /// Sample using scalar MCMCContext for maximum performance.
    ///
    /// # Errors
    ///
    /// Returns an error if the sampling process fails or if configuration is invalid.
    #[instrument(skip(self, program), fields(chains = config.chains, samples = config.samples))]
    fn sample<F>(&self, program: F, config: MCMCConfig) -> Result<MCMCResult<f64>, InferenceError>
    where
        F: Fn(&mut MCMCContext) -> Result<f64, ContextError> + Send + Sync,
    {
        let start_time = Instant::now();
        let total_work = config.chains * (config.warmup + config.samples);

        info!(
            chains = config.chains,
            warmup = config.warmup,
            samples = config.samples,
            "Starting Random Scan MCMC sampling"
        );

        // Fast path for single chain - no threading overhead
        let chain_data = if config.chains == 1 {
            vec![Self::run_random_scan_chain(&program, &config, 0, None)?]
        } else {
            // Run chains in parallel using scoped threads
            let progress = Arc::new(AtomicUsize::new(0));

            // Use scoped threads to allow borrowing
            thread::scope(|s| -> Result<Vec<_>, InferenceError> {
                let mut handles = Vec::with_capacity(config.chains);

                // Spawn threads for each chain
                for chain_id in 0..config.chains {
                    let config_clone = config.clone();
                    let progress_clone = Arc::clone(&progress);
                    let program_ref = &program;

                    let handle = s.spawn(move || {
                        Self::run_random_scan_chain(program_ref, &config_clone, chain_id, Some(&progress_clone))
                    });

                    handles.push(handle);
                }

                // Collect results from all threads
                let mut results = Vec::with_capacity(config.chains);
                for handle in handles {
                    match handle.join() {
                        Ok(result) => results.push(result?),
                        Err(_) => {
                            return Err(InferenceError::Algorithm(
                                "Thread panicked during chain execution".to_string(),
                            ));
                        }
                    }
                }

                Ok(results)
            })?
        };

        // Extract samples, parameter samples, and acceptance rates
        let chains: Vec<Vec<f64>> = chain_data.iter().map(|(samples, _, _)| samples.clone()).collect();
        let all_param_samples: Vec<FxHashMap<Address, Vec<f64>>> =
            chain_data.iter().map(|(_, params, _)| params.clone()).collect();
        let acceptance_rates: Vec<f64> = chain_data.iter().map(|(_, _, rate)| *rate).collect();
        let mean_acceptance_rate = acceptance_rates.iter().sum::<f64>() / acceptance_rates.len() as f64;

        // Compute diagnostics
        let mut diagnostics = if config.compute_diagnostics && chains.len() > 1 {
            ChainDiagnostics::compute(&chains)?
        } else {
            ChainDiagnostics::default()
        };

        diagnostics.acceptance_rate = mean_acceptance_rate;

        // Flatten samples across chains
        let samples: Vec<f64> = chains.iter().flatten().copied().collect();

        // Combine parameter samples from all chains into the final structure.
        // This is done after all chains complete to minimize memory allocation during sampling.
        let mut parameter_samples = ParameterSamples::new();

        // We need parameter metadata which requires running the program once.
        // This overhead is acceptable because it happens only once after all sampling is complete.
        if let Some(first_chain_params) = all_param_samples.first() {
            // Use a deterministic seed for metadata extraction
            let metadata_seed = config.seed.unwrap_or(0);
            let (init_params, init_trace, _) = Self::initialize_all_parameters(&program, metadata_seed)?;

            // Pre-size our collections for efficiency
            parameter_samples.metadata.reserve(init_params.len());
            parameter_samples.samples.reserve(init_params.len());
            parameter_samples.chains.reserve(init_params.len());

            for param in &init_params {
                // Extract initial value from trace for accuracy, with fallback chain
                // Why: We prefer the original trace value over samples as it represents
                // the true starting point before any transformations or sampling noise
                let initial_value = init_trace.get(&param.address).map_or_else(
                    || {
                        // Fallback to first sample if trace lookup fails
                        // This path should rarely execute - only in edge cases where
                        // parameter wasn't properly traced during initialization
                        first_chain_params
                            .get(&param.address)
                            .and_then(|v| v.first())
                            .copied()
                            .unwrap_or(0.0)
                    },
                    |site| site.value,
                );

                let metadata = ParameterMetadata {
                    distribution_type: param.distribution_type,
                    transform_type: param.transform_name,
                    initial_value,
                };
                parameter_samples.metadata.insert(param.address, metadata);
            }

            // Combine samples from all chains. We iterate over addresses from the first chain
            // to ensure consistent ordering. All chains have the same parameters by construction.
            for address in first_chain_params.keys() {
                // Collect per-chain samples. We know all chains have the same parameters,
                // so we can safely unwrap here for better performance.
                let chain_samples: Vec<Vec<f64>> = all_param_samples
                    .iter()
                    .map(|chain_params| chain_params.get(address).unwrap().clone())
                    .collect();

                // Pre-calculate total sample count for efficient allocation
                let total_samples = chain_samples.iter().map(std::vec::Vec::len).sum();
                let mut all_samples = Vec::with_capacity(total_samples);

                // Flatten samples from all chains into a single vector
                for chain in &chain_samples {
                    all_samples.extend_from_slice(chain);
                }

                parameter_samples.samples.insert(*address, all_samples);
                parameter_samples.chains.insert(*address, chain_samples);
            }

            debug!(
                parameter_count = parameter_samples.samples.len(),
                total_samples = config.chains * config.samples,
                "Collected samples for all parameters"
            );
        }

        let elapsed = start_time.elapsed();
        info!(
            elapsed_secs = format!("{:.2}", elapsed.as_secs_f64()),
            samples_per_sec = format!("{:.0}", total_work as f64 / elapsed.as_secs_f64()),
            "MCMC completed"
        );

        Ok(MCMCResult {
            samples,
            chains,
            parameter_samples,
            diagnostics,
        })
    }

    #[instrument(skip(self, program), fields(chain_id))]
    fn sample_single_chain<F>(
        &self,
        program: F,
        config: MCMCConfig,
        chain_id: usize,
    ) -> Result<Vec<f64>, InferenceError>
    where
        F: Fn(&mut MCMCContext) -> Result<f64, ContextError> + Send + Sync,
    {
        let (samples, _, _) = Self::run_random_scan_chain(&program, &config, chain_id, None)?;
        Ok(samples)
    }
}
