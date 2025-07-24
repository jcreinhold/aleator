//! Optimized Metropolis-Hastings MCMC implementation using COW traces.

use super::traits::{MCMCSampler, TensorState};
use crate::address::Address;
use crate::context::{ContextError, ExecutionTrace, MCMCContext};
use crate::inference::transforms::{
    IdentityTransform, LogTransform, LogitTransform, ParameterTransform, transform_for_distribution,
};
use crate::inference::{ChainDiagnostics, InferenceError, MCMCConfig, MCMCResult};
use aleator_core::backend::{ComputeBackend, NativeBackend, TensorOps};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, Normal};
use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use tracing::{info, instrument};

/// Metropolis-Hastings MCMC sampler.
///
/// Implements the classic Metropolis-Hastings algorithm for sampling from posterior
/// distributions. Uses a random walk proposal with configurable step size.
///
/// This implementation uses tensors internally for all computations and only
/// converts to f64 when returning results to the user.
///
/// # Examples
///
/// ```rust
/// use aleator::inference::mcmc::{MetropolisHastings, MCMCSampler};
/// use aleator::inference::MCMCConfig;
/// use aleator::context::MCMCContext;
/// use aleator_core::backend::{NativeBackend, TensorOps};
/// use aleator_core::distributions::{normal, beta};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let backend = NativeBackend::<f64>::new();
/// let mcmc = MetropolisHastings::new(0.1)?;
/// let config = MCMCConfig::new().chains(2).warmup(500).samples(1000);
///
/// let result = mcmc.sample(|ctx: &mut MCMCContext<NativeBackend<f64>>| {
///     let theta = ctx.sample("theta", &beta(ctx.backend(), 1.0, 3.0))?;
///     // Add observations here with ctx.observe(...)
///     Ok(theta.as_scalar())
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
    /// This version uses copy-on-write traces to minimize cloning overhead.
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
        F: Fn(&mut MCMCContext<NativeBackend<f64>>) -> Result<f64, ContextError> + Send + Sync,
    {
        let backend = NativeBackend::new();
        let mut rng = StdRng::seed_from_u64(config.seed.unwrap_or(0) + chain_id as u64);
        let proposal_dist = Normal::new(0.0, self.step_size)
            .map_err(|e| InferenceError::Algorithm(format!("Invalid proposal distribution: {e}")))?;

        let mut samples = Vec::with_capacity(config.samples);
        let total_iterations = config.warmup + config.samples;

        // Initialize with MCMCContext for better performance
        let (mut current_state, template_trace, parameter_address, transform) =
            Self::initialize_chain(&program, &backend)?;

        // Pre-warm the address cache if we know common addresses
        let mut mcmc_context = MCMCContext::with_capacity(backend.clone(), 50);
        let param_str = format!("{parameter_address}");
        mcmc_context.prewarm_cache(&[&param_str]);

        let mut accepts = 0usize;

        for i in 0..total_iterations {
            // Propose new state in unconstrained space
            let proposal_delta = proposal_dist.sample(&mut rng);
            let current_unconstrained = current_state.value.as_scalar();
            let proposal_unconstrained = current_unconstrained + proposal_delta;
            let proposal_unconstrained_tensor = backend.scalar(proposal_unconstrained);

            // Transform to constrained space for program evaluation
            let proposal_constrained = transform.inverse_transform(&backend, &proposal_unconstrained_tensor);
            let proposal_constrained_scalar = proposal_constrained.as_scalar();

            // Check if proposed value is valid in constrained space
            if !transform.is_valid_constrained(&proposal_constrained) {
                continue;
            }

            // Evaluate at the proposed parameter value using COW trace
            let proposed_state_result = Self::evaluate_at_parameter(
                &program,
                proposal_constrained_scalar,
                &template_trace,
                &parameter_address,
                &backend,
                &*transform,
                &proposal_unconstrained_tensor,
            );

            // Handle proposal evaluation
            match proposed_state_result {
                Ok(proposed_state) => {
                    // Compute acceptance ratio
                    let log_ratio = backend.sub(&proposed_state.log_prob, &current_state.log_prob);
                    let log_ratio_scalar = log_ratio.as_scalar();
                    let accept_prob = log_ratio_scalar.min(0.0).exp();

                    // Accept or reject
                    if rng.random_range(0.0..1.0) < accept_prob {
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
                let constrained_sample = transform.inverse_transform(&backend, &current_state.value);
                samples.push(constrained_sample.as_scalar());
            }

            // Update progress
            if let Some(p) = progress {
                p.fetch_add(1, Ordering::Relaxed);
            }
        }

        let acceptance_rate = accepts as f64 / total_iterations as f64;

        info!(
            chain_id,
            acceptance_rate = format!("{:.1}%", 100.0 * acceptance_rate),
            "Chain completed"
        );

        Ok((samples, acceptance_rate))
    }

    /// Initialize the chain by running the program once and extracting the parameter.
    fn initialize_chain<F>(
        program: &F,
        backend: &NativeBackend<f64>,
    ) -> Result<
        (
            TensorState<NativeBackend<f64>>,
            ExecutionTrace<NativeBackend<f64>>,
            Address,
            Box<dyn ParameterTransform<NativeBackend<f64>>>,
        ),
        InferenceError,
    >
    where
        F: Fn(&mut MCMCContext<NativeBackend<f64>>) -> Result<f64, ContextError>,
    {
        let mut ctx = MCMCContext::new(backend.clone());
        let _output =
            program(&mut ctx).map_err(|e| InferenceError::Algorithm(format!("Failed to run initial program: {e}")))?;

        let trace = ctx.trace();

        // Find the first sampled (non-observed) parameter
        let parameter_site = trace
            .iter()
            .find(|site| !site.is_observed)
            .ok_or_else(|| InferenceError::Algorithm("No sampled parameters found in trace".to_string()))?;

        let parameter_address = parameter_site.address.clone();
        let parameter_value = parameter_site.value.clone();
        let distribution_type = &parameter_site.distribution_type;
        let log_prob = trace.total_log_prob().clone();

        // Select transform based on distribution type
        let transform_name = transform_for_distribution(distribution_type);
        let transform: Box<dyn ParameterTransform<NativeBackend<f64>>> = match transform_name {
            "logit" => Box::new(LogitTransform),
            "log" => Box::new(LogTransform),
            _ => Box::new(IdentityTransform),
        };

        // Transform initial value to unconstrained space
        let unconstrained_value = transform.transform(backend, &parameter_value);

        // Compute Jacobian correction for log probability
        let log_jacobian = transform.log_abs_det_jacobian(backend, &unconstrained_value);
        let corrected_log_prob = backend.add(&log_prob, &log_jacobian);

        // Validate log probability
        let log_prob_scalar = corrected_log_prob.as_scalar();
        if !log_prob_scalar.is_finite() {
            return Err(InferenceError::NumericalInstability(format!(
                "Initial log probability is not finite: {log_prob_scalar}"
            )));
        }

        // Create initial state with unconstrained value and corrected log prob
        let state = TensorState::new(unconstrained_value, corrected_log_prob);

        // Get the COW trace for efficient copying
        let template_trace = trace.clone();

        Ok((state, template_trace, parameter_address, transform))
    }

    /// Optimized evaluation using COW trace.
    fn evaluate_at_parameter<F>(
        program: &F,
        parameter_value: f64,
        template_trace: &ExecutionTrace<NativeBackend<f64>>,
        parameter_address: &Address,
        backend: &NativeBackend<f64>,
        transform: &dyn ParameterTransform<NativeBackend<f64>>,
        unconstrained_value: &<NativeBackend<f64> as ComputeBackend>::Tensor,
    ) -> Result<TensorState<NativeBackend<f64>>, InferenceError>
    where
        F: Fn(&mut MCMCContext<NativeBackend<f64>>) -> Result<f64, ContextError>,
    {
        // Create a COW copy of the trace (very cheap!)
        let mut modified_trace = template_trace.propose_copy();
        let proposed_value = backend.scalar(parameter_value);
        let placeholder_log_prob = backend.scalar(0.0);

        // Update only the parameter site (COW makes this efficient)
        modified_trace
            .update_site(parameter_address, proposed_value, placeholder_log_prob, backend)
            .map_err(|e| InferenceError::Algorithm(format!("Failed to update parameter site: {e}")))?;

        // Create replay context with the modified COW trace
        let mut replay_ctx = MCMCContext::with_trace_replay(backend.clone(), modified_trace);
        let _output = program(&mut replay_ctx)
            .map_err(|e| InferenceError::Algorithm(format!("Failed to run replay program: {e}")))?;

        // Extract the total log probability
        let log_prob = replay_ctx.trace().total_log_prob().clone();

        // Add Jacobian correction for the transform
        let log_jacobian = transform.log_abs_det_jacobian(backend, unconstrained_value);
        let corrected_log_prob = backend.add(&log_prob, &log_jacobian);

        Ok(TensorState::new(unconstrained_value.clone(), corrected_log_prob))
    }
}

impl MCMCSampler for MetropolisHastings {
    type Program<F>
        = F
    where
        F: Fn(&mut MCMCContext<NativeBackend<f64>>) -> Result<f64, ContextError> + Send + Sync;

    /// Sample using optimized `MCMCContext` implementation.
    ///
    /// # Errors
    ///
    /// Returns an error if the sampling process fails or if configuration is invalid.
    #[instrument(skip(self, program), fields(chains = config.chains, samples = config.samples))]
    fn sample<F>(&self, program: F, config: MCMCConfig) -> Result<MCMCResult<f64>, InferenceError>
    where
        F: Fn(&mut MCMCContext<NativeBackend<f64>>) -> Result<f64, ContextError> + Send + Sync,
    {
        let start_time = Instant::now();
        let _progress = AtomicUsize::new(0);
        let total_work = config.chains * (config.warmup + config.samples);

        info!(
            chains = config.chains,
            warmup = config.warmup,
            samples = config.samples,
            "Starting MCMC sampling (COW optimized)"
        );

        // Run chains in parallel
        let chain_results: Result<Vec<_>, _> = (0..config.chains)
            .into_par_iter()
            .map(|chain_id| self.run_single_parameter_chain(&program, &config, chain_id, None))
            .collect();

        let chain_data = chain_results?;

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
        F: Fn(&mut MCMCContext<NativeBackend<f64>>) -> Result<f64, ContextError> + Send + Sync,
    {
        let (samples, _) = self.run_single_parameter_chain(&program, &config, chain_id, None)?;
        Ok(samples)
    }
}
