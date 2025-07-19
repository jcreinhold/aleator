//! Metropolis-Hastings MCMC implementation.

use super::traits::{MCMCSampler, SimpleState};
use crate::context::{Context, ContextError, ExecutionTrace};
use crate::inference::{ChainDiagnostics, InferenceError, MCMCConfig, MCMCResult};
use aleator_core::backend::{ComputationBackend, NativeBackend};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::Normal;
use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

/// Metropolis-Hastings MCMC sampler.
///
/// Implements the classic Metropolis-Hastings algorithm for sampling from posterior
/// distributions. Uses a random walk proposal with configurable step size.
///
/// This implementation uses a specialized approach for single-parameter models
/// where it evaluates the full probabilistic program at proposed parameter values.
///
/// # Examples
///
/// ```rust
/// use aleator::inference::mcmc::{MetropolisHastings, MCMCSampler};
/// use aleator::inference::MCMCConfig;
/// use aleator::{normal, beta, Context};
/// use aleator_core::backend::NativeBackend;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let mcmc = MetropolisHastings::new(0.1)?;
/// let config = MCMCConfig::new().chains(2).warmup(500).samples(1000);
///
/// let result = mcmc.sample(|ctx: &mut Context<NativeBackend>| {
///     let theta = ctx.sample("theta", &beta(1.0, 3.0))?;
///     // Add observations here with ctx.observe(...)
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
    step_size: f64,
}

impl MetropolisHastings {
    /// Creates a new Metropolis-Hastings sampler with the given step size.
    ///
    /// # Arguments
    ///
    /// * `step_size` - Standard deviation of the normal proposal distribution
    ///
    /// # Errors
    ///
    /// Returns an error if step size is not positive and finite.
    pub fn new(step_size: f64) -> Result<Self, InferenceError> {
        if !step_size.is_finite() || step_size <= 0.0 {
            return Err(InferenceError::InvalidStepSize(step_size));
        }
        Ok(Self { step_size })
    }

    /// Gets the current step size.
    pub const fn step_size(&self) -> f64 {
        self.step_size
    }

    /// Sets a new step size.
    ///
    /// # Errors
    ///
    /// Returns an error if the new step size is not positive and finite.
    pub fn set_step_size(&mut self, step_size: f64) -> Result<(), InferenceError> {
        if !step_size.is_finite() || step_size <= 0.0 {
            return Err(InferenceError::InvalidStepSize(step_size));
        }
        self.step_size = step_size;
        Ok(())
    }

    /// Runs a single MCMC chain.
    ///
    /// This is the core implementation that handles the Metropolis-Hastings algorithm
    /// for a single chain. It properly evaluates the log probability by creating
    /// specialized program instances that condition on proposed parameter values.
    ///
    /// Uses cached template trace optimization to avoid redundant program executions.
    fn run_chain<F>(
        &self,
        program: F,
        config: &MCMCConfig,
        seed: u64,
    ) -> Result<(Vec<f64>, usize, usize), InferenceError>
    where
        F: Fn(&mut Context<NativeBackend>) -> Result<f64, ContextError>,
    {
        let mut rng = StdRng::seed_from_u64(seed);
        let proposal_dist = Normal::new(0.0, self.step_size)
            .map_err(|e| InferenceError::Algorithm(format!("Failed to create proposal distribution: {e}")))?;

        // Initialize the chain using a valid starting point and cache the trace template
        let (mut current_state, trace_template, parameter_address) =
            Self::initialize_chain_with_template(config, &mut rng, &program)?;

        #[allow(clippy::arithmetic_side_effects)]
        let total_iterations = config.warmup + config.samples;
        let mut samples = Vec::with_capacity(config.samples);
        let mut proposals = 0usize;
        let mut accepted = 0usize;

        for iteration in 0..total_iterations {
            // Propose new parameter value
            let proposal_value = current_state.parameter() + rng.sample(proposal_dist);
            #[allow(clippy::arithmetic_side_effects)]
            {
                proposals += 1;
            }

            // Evaluate the program at the proposed parameter value using cached template
            let Ok(proposed_state) =
                Self::evaluate_at_parameter_cached(&program, proposal_value, &trace_template, &parameter_address)
            else {
                // Invalid proposal (e.g., out of support), reject it
                if iteration >= config.warmup {
                    samples.push(current_state.parameter());
                }
                continue;
            };

            // Metropolis-Hastings acceptance step
            let log_alpha = proposed_state.log_prob - current_state.log_prob;
            let accept = if log_alpha >= 0.0 {
                true // Always accept if proposed state has higher probability
            } else {
                let alpha = log_alpha.exp();
                rng.random::<f64>() < alpha
            };

            if accept {
                current_state = proposed_state;
                #[allow(clippy::arithmetic_side_effects)]
                {
                    accepted += 1;
                }
            }

            // Store sample after warmup period
            if iteration >= config.warmup {
                samples.push(current_state.parameter());
            }
        }

        Ok((samples, proposals, accepted))
    }

    /// Initialize a chain to a valid starting point and return trace template for caching.
    ///
    /// Returns (`initial_state`, `trace_template`, `parameter_address`) for optimized MCMC.
    fn initialize_chain_with_template<F>(
        config: &MCMCConfig,
        rng: &mut StdRng,
        program: &F,
    ) -> Result<(SimpleState, ExecutionTrace<NativeBackend>, String), InferenceError>
    where
        F: Fn(&mut Context<NativeBackend>) -> Result<f64, ContextError>,
    {
        use crate::inference::InitMethod;

        match &config.init_method {
            InitMethod::FromPrior => {
                // Sample from the prior by running the program to get both initial state and template
                let mut ctx = Context::with_rng(StdRng::from_rng(rng));
                let value = program(&mut ctx)
                    .map_err(|e| InferenceError::Algorithm(format!("Failed to initialize from prior: {e}")))?;

                let trace = ctx
                    .trace()
                    .map_err(|e| InferenceError::Algorithm(format!("Failed to get trace: {e}")))?;

                // Find the first sampled parameter for caching
                let parameter_address = trace
                    .iter()
                    .find(|site| !site.is_observed)
                    .map(|site| site.address.clone())
                    .ok_or_else(|| InferenceError::Algorithm("No sampled parameters found in trace".to_string()))?;

                let log_prob = trace.total_log_prob();
                let initial_state = SimpleState::new(value, log_prob);

                Ok((initial_state, trace, parameter_address))
            }
            InitMethod::FromValue(values) => {
                if values.is_empty() {
                    return Err(InferenceError::Configuration(
                        "FromValue initialization requires at least one value".to_string(),
                    ));
                }

                #[allow(clippy::indexing_slicing)]
                let value = values[0];

                // Need to run program once to get trace template
                let mut ctx = Context::new();
                let _program_output = program(&mut ctx)
                    .map_err(|e| InferenceError::Algorithm(format!("Failed to run program for template: {e}")))?;

                let template_trace = ctx
                    .trace()
                    .map_err(|e| InferenceError::Algorithm(format!("Failed to get template trace: {e}")))?;

                let parameter_address = template_trace
                    .iter()
                    .find(|site| !site.is_observed)
                    .map(|site| site.address.clone())
                    .ok_or_else(|| InferenceError::Algorithm("No sampled parameters found in trace".to_string()))?;

                // Evaluate at the specified value
                let state = Self::evaluate_at_parameter(program, value)?;

                Ok((state, template_trace, parameter_address))
            }
            InitMethod::Jittered(jitter) => {
                // Start near zero with some jitter
                let jitter_dist = Normal::new(0.0, *jitter)
                    .map_err(|e| InferenceError::Algorithm(format!("Failed to create jitter distribution: {e}")))?;
                let value = rng.sample(jitter_dist);

                // Need to run program once to get trace template
                let mut ctx = Context::new();
                let _program_output = program(&mut ctx)
                    .map_err(|e| InferenceError::Algorithm(format!("Failed to run program for template: {e}")))?;

                let template_trace = ctx
                    .trace()
                    .map_err(|e| InferenceError::Algorithm(format!("Failed to get template trace: {e}")))?;

                let parameter_address = template_trace
                    .iter()
                    .find(|site| !site.is_observed)
                    .map(|site| site.address.clone())
                    .ok_or_else(|| InferenceError::Algorithm("No sampled parameters found in trace".to_string()))?;

                // Evaluate at the jittered value
                let state = Self::evaluate_at_parameter(program, value)?;

                Ok((state, template_trace, parameter_address))
            }
        }
    }

    /// Optimized version that uses cached template trace to avoid redundant program execution.
    ///
    /// This directly modifies the cached trace template instead of re-running the program
    /// for the reference trace, reducing computational cost from 2 to 1 program execution per iteration.
    fn evaluate_at_parameter_cached<F>(
        program: &F,
        parameter_value: f64,
        template_trace: &ExecutionTrace<NativeBackend>,
        parameter_address: &str,
    ) -> Result<SimpleState, InferenceError>
    where
        F: Fn(&mut Context<NativeBackend>) -> Result<f64, ContextError>,
    {
        // Step 1: Create a modified trace directly from the template
        let mut modified_trace = template_trace.propose_copy();
        let proposed_value = <NativeBackend as ComputationBackend>::from_f64(parameter_value);

        // Step 2: Update the parameter site with the proposed value
        let placeholder_log_prob = <NativeBackend as ComputationBackend>::from_f64(0.0);
        modified_trace
            .update_site(parameter_address, proposed_value, placeholder_log_prob)
            .map_err(|e| InferenceError::Algorithm(format!("Failed to update parameter site: {e}")))?;

        // Step 3: Create replay context and run the program (only once!)
        let mut replay_ctx = Context::<NativeBackend>::with_trace_replay(modified_trace);
        let _output = program(&mut replay_ctx)
            .map_err(|e| InferenceError::Algorithm(format!("Failed to run replay program: {e}")))?;

        // Step 4: Extract the total log probability from the replayed trace
        let final_trace = replay_ctx
            .trace()
            .map_err(|e| InferenceError::Algorithm(format!("Failed to get final trace: {e}")))?;

        let log_prob = NativeBackend::to_f64(&final_trace.total_log_prob());

        if !log_prob.is_finite() {
            return Err(InferenceError::NumericalInstability(format!(
                "Non-finite log probability: {log_prob}"
            )));
        }

        Ok(SimpleState::new(parameter_value, log_prob))
    }

    /// Evaluate the log probability of the program at a specific parameter value.
    ///
    /// This uses the trace replay system to condition the program on the proposed
    /// parameter value and evaluate the total log probability.
    fn evaluate_at_parameter<F>(program: &F, parameter_value: f64) -> Result<SimpleState, InferenceError>
    where
        F: Fn(&mut Context<NativeBackend>) -> Result<f64, ContextError>,
    {
        // Step 1: Run the program once to get the reference trace structure
        let mut reference_ctx = Context::new();
        let _output = program(&mut reference_ctx)
            .map_err(|e| InferenceError::Algorithm(format!("Failed to run reference program: {e}")))?;

        let reference_trace = reference_ctx
            .trace()
            .map_err(|e| InferenceError::Algorithm(format!("Failed to get reference trace: {e}")))?;

        // Step 2: Find the first sampled (non-observed) parameter in the trace
        // For single-parameter models, this is the parameter we want to condition on
        let parameter_address = reference_trace
            .iter()
            .find(|site| !site.is_observed)
            .map(|site| site.address.clone())
            .ok_or_else(|| InferenceError::Algorithm("No sampled parameters found in trace".to_string()))?;

        // Step 3: Create a modified trace with the proposed parameter value
        let mut modified_trace = reference_trace.propose_copy();
        let proposed_value = <NativeBackend as ComputationBackend>::from_f64(parameter_value);

        // Update the parameter site with the proposed value
        // The log probability will be recalculated automatically during replay
        let placeholder_log_prob = <NativeBackend as ComputationBackend>::from_f64(0.0);
        modified_trace
            .update_site(&parameter_address, proposed_value, placeholder_log_prob)
            .map_err(|e| InferenceError::Algorithm(format!("Failed to update parameter site: {e}")))?;

        // Step 4: Create replay context and run the program
        // The replay system will use our proposed value and recalculate all log probabilities
        let mut replay_ctx = Context::<NativeBackend>::with_trace_replay(modified_trace);
        let _output = program(&mut replay_ctx)
            .map_err(|e| InferenceError::Algorithm(format!("Failed to run replay program: {e}")))?;

        // Step 5: Extract the total log probability from the replayed trace
        let final_trace = replay_ctx
            .trace()
            .map_err(|e| InferenceError::Algorithm(format!("Failed to get final trace: {e}")))?;

        let log_prob = NativeBackend::to_f64(&final_trace.total_log_prob());

        if !log_prob.is_finite() {
            return Err(InferenceError::NumericalInstability(format!(
                "Non-finite log probability: {log_prob}"
            )));
        }

        Ok(SimpleState::new(parameter_value, log_prob))
    }
}

impl MCMCSampler<NativeBackend> for MetropolisHastings {
    fn sample<F>(&self, program: F, config: MCMCConfig) -> Result<MCMCResult<f64>, InferenceError>
    where
        F: Fn(&mut Context<NativeBackend>) -> Result<f64, ContextError> + Copy + Sync,
    {
        config.validate()?;
        self.validate_parameters()?;

        let start_time = Instant::now();

        // Set up base RNG for deterministic chain seeding
        let mut base_rng = if let Some(seed) = config.seed {
            StdRng::seed_from_u64(seed)
        } else {
            StdRng::from_rng(&mut rand::rng())
        };

        // Generate seeds for all chains deterministically
        let chain_seeds: Vec<u64> = (0..config.chains)
            .map(|chain_id| {
                config
                    .seed
                    .map_or_else(|| base_rng.random::<u64>(), |seed| seed.wrapping_add(chain_id as u64))
            })
            .collect();

        // Use atomic counters for thread-safe statistics accumulation
        let total_proposals = AtomicUsize::new(0);
        let total_accepted = AtomicUsize::new(0);

        // Run chains in parallel using Rayon
        let chain_results: Result<Vec<_>, InferenceError> = chain_seeds
            .into_par_iter()
            .map(|chain_seed| {
                let (chain_samples, chain_proposals, chain_accepted) = self.run_chain(program, &config, chain_seed)?;

                // Update global statistics atomically
                total_proposals.fetch_add(chain_proposals, Ordering::Relaxed);
                total_accepted.fetch_add(chain_accepted, Ordering::Relaxed);

                Ok(chain_samples)
            })
            .collect();

        let all_chains = chain_results?;
        let total_proposals = total_proposals.load(Ordering::Relaxed);
        let total_accepted = total_accepted.load(Ordering::Relaxed);

        // Apply thinning and combine samples from all chains
        let mut combined_samples = Vec::new();
        for chain in &all_chains {
            for (i, &sample) in chain.iter().enumerate() {
                #[allow(clippy::arithmetic_side_effects)]
                if (i + 1) % config.thin == 0 {
                    combined_samples.push(sample);
                }
            }
        }

        // Compute convergence diagnostics
        let mut diagnostics = ChainDiagnostics::compute(&all_chains)?;

        // Set the actual acceptance rate
        if total_proposals > 0 {
            #[allow(clippy::cast_precision_loss)]
            {
                diagnostics.acceptance_rate = total_accepted as f64 / total_proposals as f64;
            }
        }

        // Update ESS per second with actual timing
        let elapsed_secs = start_time.elapsed().as_secs_f64();
        if elapsed_secs > 0.0 {
            diagnostics.ess_per_second = diagnostics.ess / elapsed_secs;
        }

        // Validate final diagnostics
        diagnostics.validate()?;

        Ok(MCMCResult {
            samples: combined_samples,
            chains: all_chains,
            diagnostics,
        })
    }

    fn algorithm_name(&self) -> &'static str {
        "Metropolis-Hastings"
    }

    fn requires_autodiff(&self) -> bool {
        false // MH works with simple scalars
    }

    fn validate_parameters(&self) -> Result<(), InferenceError> {
        if !self.step_size.is_finite() || self.step_size <= 0.0 {
            return Err(InferenceError::InvalidStepSize(self.step_size));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::normal;

    #[test]
    fn test_mh_constructor_validation() {
        // Valid step sizes
        assert!(MetropolisHastings::new(0.01).is_ok());
        assert!(MetropolisHastings::new(1.0).is_ok());

        // Invalid step sizes
        assert!(MetropolisHastings::new(0.0).is_err());
        assert!(MetropolisHastings::new(-0.1).is_err());
        assert!(MetropolisHastings::new(f64::NAN).is_err());
        assert!(MetropolisHastings::new(f64::INFINITY).is_err());
    }

    #[test]
    fn test_mh_step_size_mutation() -> Result<(), InferenceError> {
        let mut mh = MetropolisHastings::new(0.1)?;
        assert!((mh.step_size() - 0.1).abs() < f64::EPSILON);

        mh.set_step_size(0.2)?;
        assert!((mh.step_size() - 0.2).abs() < f64::EPSILON);

        // Invalid step size should return error and not change current value
        assert!(mh.set_step_size(-0.1).is_err());
        assert!((mh.step_size() - 0.2).abs() < f64::EPSILON);

        Ok(())
    }

    #[test]
    fn test_mh_trait_implementation() -> Result<(), InferenceError> {
        let mh = MetropolisHastings::new(0.1)?;

        assert_eq!(mh.algorithm_name(), "Metropolis-Hastings");
        assert!(!mh.requires_autodiff());
        assert!(mh.validate_parameters().is_ok());

        Ok(())
    }

    #[test]
    fn test_mh_simple_program() -> Result<(), InferenceError> {
        let mh = MetropolisHastings::new(0.5)?;
        let config = MCMCConfig::new().chains(1).warmup(10).samples(20).seed(Some(42));

        let result = mh.sample(
            |ctx: &mut Context<NativeBackend>| {
                let x = ctx.sample("x", &normal(0.0, 1.0))?;
                Ok(x)
            },
            config,
        )?;

        assert!(!result.samples.is_empty());
        assert_eq!(result.chains.len(), 1);
        assert!(result.diagnostics.acceptance_rate >= 0.0);
        assert!(result.diagnostics.acceptance_rate <= 1.0);

        Ok(())
    }
}
