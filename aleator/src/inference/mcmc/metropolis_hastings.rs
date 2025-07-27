//! Optimized Metropolis-Hastings MCMC implementation using scalar operations.

use super::traits::{MCMCSampler, ScalarState};
use crate::address::Address;
use crate::context::{ContextError, ExecutionTrace, MCMCContext};
use crate::inference::transforms::{
    IdentityTransform, LogTransform, LogitTransform, ParameterTransform, transform_for_distribution,
};
use crate::inference::{ChainDiagnostics, InferenceError, MCMCConfig, MCMCResult};
use aleator_core::distributions::{Distribution, normal, uniform};
use aleator_core::sampling::new_rng_seeded;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use tracing::{debug, info, instrument, trace};

/// Metropolis-Hastings MCMC sampler.
///
/// Implements the classic Metropolis-Hastings algorithm for sampling from posterior
/// distributions. Uses a random walk proposal with configurable step size.
///
/// This implementation uses scalar operations throughout for maximum performance.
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

    /// Run a single Metropolis-Hastings chain.
    ///
    /// This version uses scalar operations throughout for maximum performance.
    ///
    /// Returns (samples, `acceptance_rate`)
    #[instrument(skip(self, program, progress), fields(chain_id))]
    fn run_single_parameter_chain<F>(
        &self,
        program: F,
        config: &MCMCConfig,
        chain_id: usize,
        progress: Option<&AtomicUsize>,
    ) -> Result<(Vec<f64>, f64), InferenceError>
    where
        F: Fn(&mut MCMCContext) -> Result<f64, ContextError> + Send + Sync,
    {
        let mut rng = new_rng_seeded(config.seed.unwrap_or(0) + chain_id as u64);

        let mut samples = Vec::with_capacity(config.samples);
        let total_iterations = config.warmup + config.samples;

        // Initialize chain by finding the parameter to sample
        let (mut current_state, template_trace, parameter_address, transform) = Self::initialize_chain(&program)?;

        let mut accepts = 0usize;

        for i in 0..total_iterations {
            if i < 5 || i % 100 == 0 {
                // Log first 5 iterations and then every 100th
                trace!("MCMC iteration {}", i);
            }
            // Propose new state in unconstrained space
            let normal_dist = normal(0.0, self.step_size);
            let proposal_delta = normal_dist.sample(&mut rng);
            let proposal_unconstrained = current_state.value + proposal_delta;

            // Transform to constrained space for program evaluation
            let proposal_constrained = transform.inverse_transform(proposal_unconstrained);

            // Check if proposed value is valid in constrained space
            if !transform.is_valid_constrained(proposal_constrained) {
                continue;
            }

            // Evaluate at the proposed parameter value
            if i < 5 {
                // Log details for first 5 iterations
                debug!(
                    iteration = i,
                    parameter = %parameter_address,
                    proposed_value = proposal_constrained,
                    current_value = transform.inverse_transform(current_state.value),
                    "Proposing new value"
                );
            }

            let proposed_state_result = Self::evaluate_at_parameter(
                &program,
                proposal_constrained,
                &template_trace,
                &parameter_address,
                &*transform,
                proposal_unconstrained,
            );

            // Handle proposal evaluation
            match proposed_state_result {
                Ok(proposed_state) => {
                    // Compute acceptance ratio
                    let log_ratio = proposed_state.log_prob - current_state.log_prob;
                    let accept_prob = log_ratio.min(0.0).exp();

                    // Accept or reject
                    let uniform_dist = uniform(0.0, 1.0);
                    if uniform_dist.sample(&mut rng) < accept_prob {
                        current_state = proposed_state;
                        accepts += 1;
                    }
                }
                Err(InferenceError::NumericalInstability(_)) => {
                    // Proposal led to -inf log prob, automatically reject
                }
                Err(e) => return Err(e),
            }

            // Store sample after warmup
            if i >= config.warmup {
                let constrained_sample = transform.inverse_transform(current_state.value);
                samples.push(constrained_sample);
            }

            // Update progress
            if let Some(p) = progress {
                p.fetch_add(1, Ordering::Relaxed);
            }
        }

        let acceptance_rate = accepts as f64 / total_iterations as f64;

        info!(
            chain_id = chain_id,
            acceptance_rate = format!("{:.1}%", 100.0 * acceptance_rate),
            "Chain completed"
        );

        Ok((samples, acceptance_rate))
    }

    /// Initialize the chain by running the program once and extracting the parameter.
    fn initialize_chain<F>(
        program: &F,
    ) -> Result<(ScalarState, ExecutionTrace, Address, Box<dyn ParameterTransform>), InferenceError>
    where
        F: Fn(&mut MCMCContext) -> Result<f64, ContextError>,
    {
        let mut ctx = MCMCContext::new();
        let _output =
            program(&mut ctx).map_err(|e| InferenceError::Algorithm(format!("Failed to run initial program: {e}")))?;

        let trace = ctx.trace();

        // Find the first sampled (non-observed) parameter
        let all_params: Vec<_> = trace.iter().filter(|site| !site.is_observed).collect();

        info!(parameter_count = all_params.len(), "Found total parameters in model");

        for (i, param) in all_params.iter().enumerate() {
            debug!(
                index = i,
                address = %param.address,
                value = param.value,
                distribution = param.distribution_type,
                "Parameter details"
            );
        }

        let parameter_site = all_params
            .first()
            .ok_or_else(|| InferenceError::Algorithm("No sampled parameters found in trace".to_string()))?;

        let parameter_address = parameter_site.address.clone();

        info!(
            parameter = %parameter_address,
            ignored_count = all_params.len() - 1,
            "MCMC will update only parameter"
        );
        let parameter_value = parameter_site.value;
        let distribution_type = &parameter_site.distribution_type;
        let log_prob = trace.total_log_prob();

        // Select transform based on distribution type
        let transform_name = transform_for_distribution(distribution_type);
        let transform: Box<dyn ParameterTransform> = match transform_name {
            "logit" => Box::new(LogitTransform),
            "log" => Box::new(LogTransform),
            _ => Box::new(IdentityTransform),
        };

        // Transform initial value to unconstrained space
        let unconstrained_value = transform.transform(parameter_value);

        // Compute Jacobian correction for log probability
        let log_jacobian = transform.log_abs_det_jacobian(unconstrained_value);
        let corrected_log_prob = log_prob + log_jacobian;

        // Validate log probability
        if !corrected_log_prob.is_finite() {
            return Err(InferenceError::NumericalInstability(format!(
                "Initial log probability is not finite: {corrected_log_prob}"
            )));
        }

        // Create initial state with unconstrained value and corrected log prob
        let state = ScalarState::new(unconstrained_value, corrected_log_prob);

        // Get the trace for reuse
        let template_trace = trace;

        Ok((state, template_trace.clone(), parameter_address, transform))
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
        let _progress = AtomicUsize::new(0);
        let total_work = config.chains * (config.warmup + config.samples);

        info!(
            chains = config.chains,
            warmup = config.warmup,
            samples = config.samples,
            "Starting MCMC sampling (scalar optimized)"
        );

        // Run chains - sequentially for now (parallel requires more setup)
        let mut chain_results = Vec::with_capacity(config.chains);
        for chain_id in 0..config.chains {
            chain_results.push(self.run_single_parameter_chain(&program, &config, chain_id, None)?);
        }

        let chain_data = chain_results;

        // Extract samples and acceptance rates
        let chains: Vec<Vec<f64>> = chain_data.iter().map(|(samples, _)| samples.clone()).collect();
        let acceptance_rates: Vec<f64> = chain_data.iter().map(|(_, rate)| *rate).collect();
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

        let elapsed = start_time.elapsed();
        info!(
            elapsed_secs = format!("{:.2}", elapsed.as_secs_f64()),
            samples_per_sec = format!("{:.0}", total_work as f64 / elapsed.as_secs_f64()),
            "MCMC completed"
        );

        Ok(MCMCResult {
            samples,
            chains,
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
        let (samples, _) = self.run_single_parameter_chain(&program, &config, chain_id, None)?;
        Ok(samples)
    }
}
