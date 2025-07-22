//! Metropolis-Hastings MCMC implementation.

use super::traits::{MCMCSampler, TensorState};
use crate::address::Address;
use crate::context::{Context, ContextError, ExecutionTrace};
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
/// use aleator::{Context};
/// use aleator_core::backend::{NativeBackend, TensorOps};
/// use aleator_core::distributions::{normal, beta};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let backend = NativeBackend::<f64>::new();
/// let mcmc = MetropolisHastings::new(0.1)?;
/// let config = MCMCConfig::new().chains(2).warmup(500).samples(1000);
///
/// let result = mcmc.sample(|ctx: &mut Context<NativeBackend<f64>>| {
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
    /// This version works entirely with tensors internally and only converts
    /// to f64 when storing samples for the final result.
    ///
    /// Returns (samples, `acceptance_rate`)
    fn run_single_parameter_chain<F>(
        &self,
        program: F,
        config: &MCMCConfig,
        chain_id: usize,
        progress: Option<&AtomicUsize>,
    ) -> Result<(Vec<f64>, f64), InferenceError>
    where
        F: Fn(&mut Context<NativeBackend<f64>>) -> Result<f64, ContextError> + Send + Sync,
    {
        let backend = NativeBackend::new();
        let mut rng = StdRng::seed_from_u64(config.seed.unwrap_or(0) + chain_id as u64);
        let proposal_dist = Normal::new(0.0, self.step_size)
            .map_err(|e| InferenceError::Algorithm(format!("Invalid proposal distribution: {e}")))?;

        let mut samples = Vec::with_capacity(config.samples);
        let total_iterations = config.warmup + config.samples;

        // Initialize: find the parameter by running the program once
        let (mut current_state, template_trace, parameter_address, transform) =
            Self::initialize_chain(&program, &backend)?;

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
                // Invalid proposal, automatically reject
                continue;
            }

            // Evaluate at the proposed parameter value using cached template
            let proposed_state_result = Self::evaluate_at_parameter_cached(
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
                    // Compute acceptance ratio using tensors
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
                    // Proposal led to -inf log prob (outside support), automatically reject
                    // by keeping current state
                }
                Err(e) => return Err(e), // Other errors should still propagate
            }

            // Store sample after warmup (transform back to constrained space)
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

        if config.verbose {
            eprintln!("Chain {}: Acceptance rate = {:.1}%", chain_id, 100.0 * acceptance_rate);
        }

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
        F: Fn(&mut Context<NativeBackend<f64>>) -> Result<f64, ContextError>,
    {
        let mut ctx = Context::new(backend.clone());
        let _output =
            program(&mut ctx).map_err(|e| InferenceError::Algorithm(format!("Failed to run initial program: {e}")))?;

        let trace_lock = ctx.trace();
        let (state, template_trace, parameter_address, transform) = {
            let trace = trace_lock.read().unwrap();

            // Find the first sampled (non-observed) parameter
            let parameter_site = trace
                .sites()
                .values()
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

            // Clone the trace for template
            let template_trace = trace.clone();
            drop(trace);

            (state, template_trace, parameter_address, transform)
        };

        Ok((state, template_trace, parameter_address, transform))
    }

    /// Optimized version that uses cached template trace to avoid redundant program execution.
    ///
    /// This directly modifies the cached trace template instead of re-running the program
    /// for the reference trace, reducing computational cost from 2 to 1 program execution per iteration.
    fn evaluate_at_parameter_cached<F>(
        program: &F,
        parameter_value: f64,
        template_trace: &ExecutionTrace<NativeBackend<f64>>,
        parameter_address: &Address,
        backend: &NativeBackend<f64>,
        transform: &dyn ParameterTransform<NativeBackend<f64>>,
        unconstrained_value: &<NativeBackend<f64> as ComputeBackend>::Tensor,
    ) -> Result<TensorState<NativeBackend<f64>>, InferenceError>
    where
        F: Fn(&mut Context<NativeBackend<f64>>) -> Result<f64, ContextError>,
    {
        // Step 1: Create a modified trace directly from the template
        let mut modified_trace = template_trace.propose_copy();
        let proposed_value = backend.scalar(parameter_value);
        let placeholder_log_prob = backend.scalar(0.0);

        // Step 2: Update the parameter site with the proposed value
        modified_trace
            .update_site(parameter_address, proposed_value, placeholder_log_prob, backend)
            .map_err(|e| InferenceError::Algorithm(format!("Failed to update parameter site: {e}")))?;

        // Step 3: Create replay context and run the program (only once!)
        let mut replay_ctx = Context::with_trace_replay(backend.clone(), modified_trace);
        let _output = program(&mut replay_ctx)
            .map_err(|e| InferenceError::Algorithm(format!("Failed to run replay program: {e}")))?;

        // Step 4: Extract the total log probability from the replayed trace
        let final_trace_lock = replay_ctx.trace();
        let log_prob = final_trace_lock.read().unwrap().total_log_prob().clone();

        // Step 5: Add Jacobian correction for the transform
        let log_jacobian = transform.log_abs_det_jacobian(backend, unconstrained_value);
        let corrected_log_prob = backend.add(&log_prob, &log_jacobian);

        // Return the state in unconstrained space with corrected log probability
        Ok(TensorState::new(unconstrained_value.clone(), corrected_log_prob))
    }
}

impl MCMCSampler for MetropolisHastings {
    type Program<F>
        = F
    where
        F: Fn(&mut Context<NativeBackend<f64>>) -> Result<f64, ContextError> + Send + Sync;

    fn sample<F>(&self, program: F, config: MCMCConfig) -> Result<MCMCResult<f64>, InferenceError>
    where
        F: Fn(&mut Context<NativeBackend<f64>>) -> Result<f64, ContextError> + Send + Sync,
    {
        let start_time = Instant::now();
        let progress = AtomicUsize::new(0);
        let total_work = config.chains * (config.warmup + config.samples);

        if config.verbose {
            eprintln!(
                "Running {} chains with {} warmup and {} samples each",
                config.chains, config.warmup, config.samples
            );
        }

        // Run chains in parallel
        let chain_results: Result<Vec<_>, _> = (0..config.chains)
            .into_par_iter()
            .map(|chain_id| {
                self.run_single_parameter_chain(
                    &program,
                    &config,
                    chain_id,
                    if config.verbose { Some(&progress) } else { None },
                )
            })
            .collect();

        let chain_data = chain_results?;

        // Extract samples and acceptance rates
        let mut chains: Vec<Vec<f64>> = Vec::with_capacity(chain_data.len());
        let mut acceptance_rates: Vec<f64> = Vec::with_capacity(chain_data.len());
        for (samples, rate) in chain_data {
            chains.push(samples);
            acceptance_rates.push(rate);
        }
        let mean_acceptance_rate = acceptance_rates.iter().sum::<f64>() / acceptance_rates.len() as f64;

        // Compute diagnostics
        let mut diagnostics = if config.compute_diagnostics && chains.len() > 1 {
            ChainDiagnostics::compute(&chains)?
        } else {
            ChainDiagnostics::default()
        };

        // Update acceptance rate in diagnostics
        diagnostics.acceptance_rate = mean_acceptance_rate;

        // Flatten samples across chains
        let total_samples = chains.iter().map(Vec::len).sum();
        let mut samples: Vec<f64> = Vec::with_capacity(total_samples);
        for chain in &chains {
            samples.extend_from_slice(chain);
        }

        let elapsed = start_time.elapsed();
        if config.verbose {
            eprintln!(
                "MCMC completed in {:.2}s ({:.0} samples/sec)",
                elapsed.as_secs_f64(),
                total_work as f64 / elapsed.as_secs_f64()
            );
        }

        Ok(MCMCResult {
            samples,
            chains,
            diagnostics,
        })
    }

    fn sample_single_chain<F>(
        &self,
        program: F,
        config: MCMCConfig,
        chain_id: usize,
    ) -> Result<Vec<f64>, InferenceError>
    where
        F: Fn(&mut Context<NativeBackend<f64>>) -> Result<f64, ContextError> + Send + Sync,
    {
        let (samples, _) = self.run_single_parameter_chain(&program, &config, chain_id, None)?;
        Ok(samples)
    }
}
