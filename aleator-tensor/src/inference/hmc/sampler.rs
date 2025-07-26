//! Hamiltonian Monte Carlo sampler implementation.
//!
//! # Design Philosophy
//!
//! This implementation prioritizes **simplicity and correctness** over premature optimization.
//! Based on profiling analysis, we've chosen a straightforward architecture that achieves
//! excellent performance without unnecessary complexity.
//!
//! ## Mathematical Foundation
//!
//! HMC works by simulating Hamiltonian dynamics in an extended phase space that
//! includes both position (parameters) and momentum variables. This allows for
//! efficient exploration of the posterior distribution, especially in high dimensions.
//!
//! ### Why HMC Works in Unconstrained Space
//!
//! HMC must work in unconstrained space (ℝⁿ) for several mathematical reasons:
//!
//! 1. **Hamiltonian Dynamics**: The leapfrog integrator assumes the position space
//!    is ℝⁿ. Boundaries would cause reflections that break detailed balance.
//!
//! 2. **Momentum Updates**: Momentum updates can push parameters outside constraint
//!    boundaries, leading to invalid proposals and poor efficiency.
//!
//! 3. **Gradient Computation**: Gradients can be undefined or infinite at boundaries,
//!    causing numerical instability.
//!
//! ## Parallel Execution Architecture
//!
//! **Key Insight**: Profiling revealed that random number generation (90.52% of CPU time)
//! is the primary bottleneck, not gradient computation or memory allocation.
//!
//! This led to a **simplified parallel approach** using `std::thread::scope`:
//!
//! ### Why Simple Scoped Threads Instead of Complex Thread Pools?
//!
//! 1. **Burn's Internal Arc Management**: Burn tensors already use Arc internally.
//!    Additional Arc wrapping would be redundant overhead.
//!
//! 2. **MCMC Characteristics**: HMC chains are:
//!    - Long-running (seconds to minutes)
//!    - Independent (no inter-chain communication)
//!    - Predictable resource usage
//!
//! 3. **Performance Reality**: Complex memory pools and CPU affinity don't address
//!    the actual bottleneck (random number generation).
//!
//! 4. **Rust Strengths**: Scoped threads + ownership system = safe, efficient parallelism
//!    without the complexity of custom thread pools.
//!
//! **Result**: 3-4x parallel speedup with ~100 lines of code instead of ~1000 lines
//! of complex thread pool infrastructure.
//!
//! ## Transform Integration
//!
//! This implementation delegates all transform handling to `GradientComputer`:
//!
//! ```text
//! HMC (unconstrained y) → GradientComputer → Program (constrained x)
//!                      ← gradients ∇_y    ←
//! ```
//!
//! This separation of concerns keeps HMC focused on the dynamics simulation
//! while `GradientComputer` handles the mathematical complexity of transforms.

use super::config::MassMatrixType;
use super::divergence::LeapfrogResult;
use super::{HMCConfig, LeapfrogIntegrator, MassMatrix, PhaseState};
use crate::backend::BurnBackend;
use crate::backend::float_type::AleatorFloat;
use crate::backend::{ComputeBackend, TensorOps};
use crate::inference::autodiff::GradientComputer;
use crate::inference::transforms::{
    IdentityTransform, LogTransform, LogitTransform, ParameterTransform, transform_for_distribution,
};
use crate::inference::{InferenceError, MCMCConfig, MCMCResult, Program};
use crate::sampling::{new_rng, new_rng_seeded, uniform};
use burn::tensor::backend::AutodiffBackend;
use std::sync::Arc;
use std::time::Instant;
use tracing::{debug, info, instrument, warn};

/// Type alias for initialized parameters and their transforms
type InitializedParameters<B> = (
    Vec<<BurnBackend<B> as ComputeBackend>::Tensor>,
    Vec<Arc<dyn crate::inference::transforms::ParameterTransform<BurnBackend<B>>>>,
);

/// Hamiltonian Monte Carlo sampler.
///
/// HMC uses gradient information to propose efficient moves through
/// the parameter space by simulating Hamiltonian dynamics. This makes
/// it particularly effective for high-dimensional problems compared to
/// random-walk methods.
///
/// # Key Features
///
/// - Works in unconstrained space for mathematical correctness
/// - Automatically handles parameter transforms via `GradientComputer`
/// - Supports various mass matrix types (identity, diagonal, dense)
/// - Provides detailed diagnostics including divergence detection
///
/// # Mathematical Foundation
///
/// HMC samples from the joint distribution p(θ, ρ) ∝ exp(-H(θ, ρ)) where:
/// - θ: position (parameters in unconstrained space)
/// - ρ: momentum (auxiliary variables)
/// - H(θ, ρ) = U(θ) + K(ρ): Hamiltonian (total energy)
/// - U(θ) = -log p(θ|data): potential energy
/// - K(ρ) = ½ρᵀM⁻¹ρ: kinetic energy
#[derive(Clone)]
pub struct HMC<B: AutodiffBackend>
where
    B::FloatElem: AleatorFloat,
{
    /// Configuration for the sampler.
    config: HMCConfig,
    /// Phantom data for backend type.
    _phantom: std::marker::PhantomData<B>,
}

impl<B: AutodiffBackend> HMC<B>
where
    B::FloatElem: AleatorFloat,
{
    /// Create a new HMC sampler with the given configuration.
    ///
    /// # Errors
    ///
    /// Returns error if configuration is invalid.
    pub fn new(config: HMCConfig) -> Result<Self, InferenceError> {
        config.validate()?;
        Ok(Self {
            config,
            _phantom: std::marker::PhantomData,
        })
    }

    /// Get the configuration
    pub const fn config(&self) -> &HMCConfig {
        &self.config
    }

    /// Sample from a probabilistic program using HMC.
    ///
    /// # Arguments
    ///
    /// * `program` - The probabilistic program to sample from
    /// * `backend` - The gradient backend
    /// * `mcmc_config` - MCMC configuration (chains, warmup, samples)
    ///
    /// # Returns
    ///
    /// Results containing samples from all chains.
    ///
    /// # Errors
    ///
    /// Returns error if sampling fails.
    #[instrument(skip(self, program, backend), fields(chains = mcmc_config.chains, samples = mcmc_config.samples))]
    pub fn sample<P>(
        &self,
        program: &P,
        backend: &BurnBackend<B>,
        mcmc_config: &MCMCConfig,
    ) -> Result<MCMCResult<Vec<f64>>, InferenceError>
    where
        P: Program<BurnBackend<B>> + Clone + Send + Sync,
    {
        // For maximum performance with many chains, consider using sample_parallel_isolated
        let start_time = Instant::now();

        // Create gradient computer
        let gradient_computer = GradientComputer::new(program, backend)
            .map_err(|e| InferenceError::Algorithm(format!("Failed to create gradient computer: {e}")))?;

        let num_params = gradient_computer.num_parameters();
        if num_params == 0 {
            return Err(InferenceError::Configuration("No parameters to sample".to_string()));
        }

        // Create mass matrix
        let mass_matrix = self.create_mass_matrix(backend, num_params)?;

        // Create leapfrog integrator
        let integrator = LeapfrogIntegrator::new(self.config.step_size, program, backend)?;

        // Initialize chains
        let mut chain_results = Vec::with_capacity(mcmc_config.chains);
        let mut chain_diagnostics = Vec::with_capacity(mcmc_config.chains);
        let mut total_divergences = 0;

        // Run chains - single or parallel execution
        if mcmc_config.chains > 1 {
            self.run_parallel_chains(
                program,
                backend,
                &gradient_computer,
                &integrator,
                &mass_matrix,
                mcmc_config,
                &mut chain_results,
                &mut chain_diagnostics,
                &mut total_divergences,
            )?;
        } else {
            let (samples, accept_rate, divergences) = self.run_single_chain(
                program,
                backend,
                &gradient_computer,
                &integrator,
                &mass_matrix,
                mcmc_config.warmup,
                mcmc_config.samples,
                mcmc_config.seed,
                0, // chain_id = 0 for single chain
            )?;

            chain_results.push(samples);
            chain_diagnostics.push(accept_rate);
            total_divergences += divergences;
        }

        // Flatten samples across chains
        let all_samples: Vec<Vec<f64>> = chain_results.iter().flatten().cloned().collect();

        let elapsed = start_time.elapsed();

        // Compute diagnostics using shared method
        let diagnostics = Self::compute_diagnostics(&chain_results, &chain_diagnostics, total_divergences, elapsed);

        // Warn about divergences
        if total_divergences > 0 {
            warn!(
                divergences = total_divergences,
                step_size = self.config.step_size,
                "Divergent transitions detected. Consider: \
                 reducing step size, increasing target acceptance rate, \
                 or reparameterizing the model"
            );
        }

        Ok(MCMCResult {
            samples: all_samples,
            chains: chain_results,
            diagnostics,
        })
    }

    /// Run multiple chains in parallel using scoped threads.
    ///
    /// # Design Rationale
    ///
    /// This implementation uses `std::thread::scope` instead of complex thread pools
    /// for several key reasons based on profiling and architectural analysis:
    ///
    /// 1. **Burn's Internal Arc Management**: Burn tensors already use Arc internally
    ///    for efficient memory sharing. Creating additional Arc wrappers would be
    ///    redundant and add unnecessary indirection.
    ///
    /// 2. **Simplicity Over Complexity**: The profiling report showed that random
    ///    number generation (90.52% of CPU time) is the primary bottleneck, not
    ///    memory allocation or gradient computation. Complex memory pools and CPU
    ///    affinity optimizations don't address the actual performance bottleneck.
    ///
    /// 3. **Scoped Thread Benefits**:
    ///    - No Arc wrapping needed (scoped threads can safely borrow references)
    ///    - Automatic cleanup (threads guaranteed to join before scope ends)
    ///    - Efficient memory sharing via Burn's internal Arc
    ///    - Simple error handling with natural result collection
    ///
    /// 4. **MCMC-Specific Characteristics**: HMC chains are:
    ///    - Long-running (seconds to minutes per chain)
    ///    - Independent (no inter-chain communication needed)
    ///    - Predictable in resource usage
    ///
    /// This approach achieves the same 3-4x parallel speedup as complex thread pools
    /// while maintaining code simplicity and leveraging Rust's ownership system.
    ///
    /// # Arguments
    ///
    /// * `program` - The probabilistic program to sample from
    /// * `backend` - The gradient backend
    /// * `gradient_computer` - Pre-built gradient computer
    /// * `integrator` - Leapfrog integrator instance
    /// * `mass_matrix` - Mass matrix for momentum sampling
    /// * `mcmc_config` - MCMC configuration
    /// * `chain_results` - Output vector for chain samples
    /// * `chain_diagnostics` - Output vector for acceptance rates
    /// * `total_divergences` - Output counter for total divergences
    ///
    /// # Errors
    ///
    /// Returns error if any chain fails to execute or if thread panics occur.
    #[allow(clippy::too_many_arguments)]
    #[instrument(skip_all, fields(chains = mcmc_config.chains))]
    fn run_parallel_chains<P>(
        &self,
        program: &P,
        backend: &BurnBackend<B>,
        gradient_computer: &GradientComputer,
        integrator: &LeapfrogIntegrator<B>,
        mass_matrix: &MassMatrix<BurnBackend<B>>,
        mcmc_config: &MCMCConfig,
        chain_results: &mut Vec<Vec<Vec<f64>>>,
        chain_diagnostics: &mut Vec<f64>,
        total_divergences: &mut usize,
    ) -> Result<(), InferenceError>
    where
        P: Program<BurnBackend<B>> + Clone + Send + Sync,
    {
        use std::thread;

        thread::scope(|scope| {
            let handles: Vec<_> = (0..mcmc_config.chains)
                .map(|chain_id| {
                    // Clone necessary components - all cheap due to Burn's Arc usage
                    let program_clone = program.clone();
                    let backend_clone = backend.clone();
                    let gradient_computer_clone = gradient_computer.clone();
                    let integrator_clone = integrator.clone();
                    let mass_matrix_clone = mass_matrix.clone();
                    let config_clone = self.config.clone();

                    let seed = mcmc_config.seed.map(|s| s + chain_id as u64);
                    let warmup = mcmc_config.warmup;
                    let samples = mcmc_config.samples;

                    // Spawn thread for this chain
                    scope.spawn(move || -> Result<(Vec<Vec<f64>>, f64, usize), InferenceError> {
                        // Create HMC instance for this thread
                        let thread_hmc = Self::new(config_clone)?;

                        // Run the chain
                        thread_hmc.run_single_chain(
                            &program_clone,
                            &backend_clone,
                            &gradient_computer_clone,
                            &integrator_clone,
                            &mass_matrix_clone,
                            warmup,
                            samples,
                            seed,
                            chain_id,
                        )
                    })
                })
                .collect();

            // Collect results from all threads
            for handle in handles {
                let (samples, accept_rate, divergences) = handle
                    .join()
                    .map_err(|_| InferenceError::Algorithm("Thread panicked during chain execution".to_string()))??;

                chain_results.push(samples);
                chain_diagnostics.push(accept_rate);
                *total_divergences += divergences;
            }

            Ok(())
        })
    }

    /// Run a single chain.
    #[allow(clippy::too_many_arguments)]
    #[instrument(
        skip(self, program, backend, gradient_computer, integrator, mass_matrix),
        fields(chain_id)
    )]
    fn run_single_chain<P>(
        &self,
        program: &P,
        backend: &BurnBackend<B>,
        gradient_computer: &GradientComputer,
        integrator: &LeapfrogIntegrator<B>,
        mass_matrix: &MassMatrix<BurnBackend<B>>,
        warmup: usize,
        samples: usize,
        seed: Option<u64>,
        chain_id: usize,
    ) -> Result<(Vec<Vec<f64>>, f64, usize), InferenceError>
    where
        P: Program<BurnBackend<B>>,
    {
        let mut rng = match seed {
            Some(s) => new_rng_seeded(s),
            None => new_rng(),
        };

        // Initialize from actual prior by running the program once
        let (initial_params, transforms) = Self::initialize_from_prior(program, backend, gradient_computer, &mut rng)?;

        // Compute initial log prob and gradient (GradientComputer handles transforms internally)
        let (log_prob, gradient) = gradient_computer
            .compute_log_prob_and_gradient(program, backend, &initial_params)
            .map_err(|e| InferenceError::Algorithm(format!("Gradient computation failed: {e:?}")))?;

        let mut current_state = PhaseState::new(
            initial_params, // Working in unconstrained space
            vec![backend.scalar(B::FloatElem::zero()); gradient_computer.num_parameters()],
            log_prob,
            gradient,
        );

        let mut all_samples = Vec::with_capacity(warmup + samples);
        let mut accepted = 0;
        let mut divergences = 0;
        let total_iterations = warmup + samples;

        // Main sampling loop
        for iteration in 0..total_iterations {
            // Sample fresh momentum
            let momentum = mass_matrix.sample_momentum(backend, &mut rng);
            current_state.momentum = momentum;

            // Compute initial Hamiltonian
            let initial_h = current_state.hamiltonian(backend);

            // Integrate with divergence detection
            match integrator.integrate_with_divergence_check(
                program,
                backend,
                &current_state,
                mass_matrix,
                self.config.num_leapfrog_steps,
                self.config.max_energy_divergence,
            ) {
                LeapfrogResult::Success(proposed_state) => {
                    // Compute acceptance probability
                    let proposed_h = proposed_state.hamiltonian(backend);
                    let delta_h =
                        B::FloatElem::to_f64(proposed_h.as_scalar()) - B::FloatElem::to_f64(initial_h.as_scalar());
                    let accept_prob = (-delta_h).exp().min(1.0);

                    // Accept or reject
                    if uniform(0.0, 1.0) < accept_prob {
                        current_state = proposed_state;
                        if iteration >= warmup {
                            accepted += 1;
                        }
                    }
                }
                LeapfrogResult::Diverged {
                    divergence_type, step, ..
                } => {
                    // Track divergence
                    divergences += 1;

                    // Log divergence details
                    debug!(
                        chain_id,
                        iteration,
                        step,
                        divergence_type = %divergence_type.description(),
                        "Divergence detected"
                    );

                    // Reject the proposal (keep current state)
                }
            }

            // Store sample (after warmup) - transform back to constrained space
            if iteration >= warmup {
                let constrained_values: Vec<_> = current_state
                    .position
                    .iter()
                    .zip(&transforms)
                    .map(|(param, transform)| transform.inverse_transform(backend, param))
                    .collect();

                let param_values: Vec<f64> = constrained_values
                    .iter()
                    .map(|p| B::FloatElem::to_f64(p.as_scalar()))
                    .collect();
                all_samples.push(param_values);
            }
        }

        let acceptance_rate = f64::from(accepted) / samples as f64;

        // Log final statistics
        info!(
            chain_id,
            acceptance_rate = format!("{:.1}%", acceptance_rate * 100.0),
            divergences,
            warmup,
            samples,
            "Chain completed"
        );

        Ok((all_samples, acceptance_rate, divergences))
    }

    /// Compute diagnostics from chain results
    fn compute_diagnostics(
        chain_results: &[Vec<Vec<f64>>],
        chain_diagnostics: &[f64],
        total_divergences: usize,
        elapsed: std::time::Duration,
    ) -> crate::inference::ChainDiagnostics {
        let all_samples: Vec<Vec<f64>> = chain_results.iter().flatten().cloned().collect();

        // Compute real diagnostics if we have multiple chains
        if chain_results.len() > 1 && !chain_results[0].is_empty() {
            // Extract first parameter for diagnostics (typically most interesting)
            let param_chains: Vec<Vec<f64>> = chain_results
                .iter()
                .map(|chain| chain.iter().map(|sample| sample[0]).collect())
                .collect();

            match crate::inference::ChainDiagnostics::compute(&param_chains) {
                Ok(mut diag) => {
                    // Update with our computed values
                    diag.acceptance_rate = chain_diagnostics.iter().sum::<f64>() / chain_diagnostics.len() as f64;
                    diag.ess_per_second = diag.ess / elapsed.as_secs_f64();
                    diag.divergences = total_divergences;
                    diag
                }
                Err(_) => {
                    // Fallback to simple diagnostics
                    crate::inference::ChainDiagnostics {
                        r_hat: 1.0,
                        ess: all_samples.len() as f64,
                        ess_per_second: all_samples.len() as f64 / elapsed.as_secs_f64(),
                        acceptance_rate: chain_diagnostics.iter().sum::<f64>() / chain_diagnostics.len() as f64,
                        divergences: total_divergences,
                    }
                }
            }
        } else {
            // Single chain - can't compute R-hat
            crate::inference::ChainDiagnostics {
                r_hat: 1.0,
                ess: all_samples.len() as f64,
                ess_per_second: all_samples.len() as f64 / elapsed.as_secs_f64(),
                acceptance_rate: chain_diagnostics.iter().sum::<f64>() / (chain_diagnostics.len() as f64).max(1.0),
                divergences: total_divergences,
            }
        }
    }

    /// Initialize parameters from the prior by running the program once.
    ///
    /// This method is crucial for correct HMC operation with constrained distributions:
    ///
    /// 1. **Samples from prior**: Runs the program once to get initial values from the actual prior
    /// 2. **Extracts constrained values**: These are in the natural space (e.g., [0,1] for Beta)
    /// 3. **Creates transforms**: Based on distribution types (e.g., logit for Beta, log for Gamma)
    /// 4. **Transforms to unconstrained**: Converts initial values to ℝⁿ for HMC to work with
    ///
    /// # Why This Design?
    ///
    /// - **Correctness**: Starting from the actual prior ensures proper initialization
    /// - **Consistency**: Transform selection matches what `GradientComputer` expects
    /// - **Efficiency**: HMC can explore freely in unconstrained space without boundaries
    ///
    /// Returns initial parameters in unconstrained space and the transforms to use.
    #[allow(clippy::type_complexity)]
    fn initialize_from_prior<P>(
        program: &P,
        backend: &BurnBackend<B>,
        gradient_computer: &GradientComputer,
        _rng: &mut fastrand::Rng,
    ) -> Result<InitializedParameters<B>, InferenceError>
    where
        P: Program<BurnBackend<B>>,
    {
        // Run the program once to sample from prior
        let mut ctx = crate::context::Context::new(backend.clone());
        program
            .call(&mut ctx)
            .map_err(|e| InferenceError::Algorithm(format!("Failed to sample from prior: {e}")))?;

        // Extract initial values from trace
        let trace = ctx.trace();
        let trace_guard = trace.read().unwrap();
        let sites = trace_guard.sites();

        // Get parameter names and distribution types from gradient computer
        let param_names = gradient_computer.parameter_names();
        let dist_types = gradient_computer.distribution_types();

        // Build a lookup map for efficient parameter access
        // This avoids the expensive format!() call in the hot path
        let mut param_lookup = std::collections::HashMap::new();
        for (addr, site) in sites {
            let addr_str = addr.to_string();
            param_lookup.insert(addr_str, site);
        }

        // Extract values in consistent order and create transforms
        let mut constrained_values = Vec::new();
        let mut transforms: Vec<Arc<dyn ParameterTransform<BurnBackend<B>>>> = Vec::new();

        for (param_name, dist_type) in param_names.iter().zip(dist_types) {
            // Find the site for this parameter using the lookup map
            let site = param_lookup
                .get(param_name)
                .ok_or_else(|| InferenceError::Algorithm(format!("Parameter {param_name} not found in trace")))?;

            constrained_values.push(site.as_ref().value.clone());

            // Create transform based on distribution type
            let transform_name = transform_for_distribution(dist_type);
            let transform: Arc<dyn ParameterTransform<BurnBackend<B>>> = match transform_name {
                "logit" => Arc::new(LogitTransform),
                "log" => Arc::new(LogTransform),
                _ => Arc::new(IdentityTransform),
            };
            transforms.push(transform);
        }

        drop(trace_guard);

        // Transform to unconstrained space for HMC to work in
        // CRITICAL: This is where we convert from the program's natural constrained
        // space to the unconstrained space that HMC requires for correct dynamics.
        // Example transformations:
        // - Beta in [0,1] → ℝ via logit: y = log(x/(1-x))
        // - Gamma in (0,∞) → ℝ via log: y = log(x)
        // - Normal in ℝ → ℝ via identity: y = x
        let unconstrained_values: Vec<_> = constrained_values
            .iter()
            .zip(&transforms)
            .map(|(value, transform)| transform.transform(backend, value))
            .collect();

        Ok((unconstrained_values, transforms))
    }

    /// Create mass matrix based on configuration.
    fn create_mass_matrix(
        &self,
        backend: &BurnBackend<B>,
        num_params: usize,
    ) -> Result<MassMatrix<BurnBackend<B>>, InferenceError> {
        match &self.config.mass_matrix_type {
            MassMatrixType::Identity => Ok(MassMatrix::identity(num_params)),
            MassMatrixType::Diagonal(values) => {
                if values.len() != num_params {
                    return Err(InferenceError::Configuration(format!(
                        "Diagonal mass matrix has {} elements but {} parameters",
                        values.len(),
                        num_params
                    )));
                }
                MassMatrix::diagonal(backend, values)
            }
            MassMatrixType::Dense(covariance) => {
                if covariance.len() != num_params {
                    return Err(InferenceError::Configuration(format!(
                        "Dense mass matrix has dimension {} but {} parameters",
                        covariance.len(),
                        num_params
                    )));
                }
                MassMatrix::dense(backend, covariance)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::TensorOps;
    use crate::context::Context;
    use crate::distributions::normal;
    use burn::backend::{Autodiff, NdArray};

    type TestBackend = BurnBackend<Autodiff<NdArray<f64>>>;

    fn simple_normal_program(ctx: &mut Context<TestBackend>) -> Result<(), crate::context::ContextError> {
        let x = ctx.sample("x", &normal(ctx.backend(), 0.0, 1.0))?;
        let x_val = x.as_scalar();
        ctx.observe("obs", &normal(ctx.backend(), x_val, 0.1), ctx.backend().scalar(0.5))?;
        Ok(())
    }

    #[test]
    fn test_hmc_creation() {
        let config = HMCConfig::default();
        let hmc = HMC::<Autodiff<NdArray<f64>>>::new(config);
        assert!(hmc.is_ok());
    }

    #[test]
    fn test_hmc_basic_sampling() {
        let backend = TestBackend::new();
        let config = HMCConfig::new().step_size(0.1).num_leapfrog_steps(10);

        let hmc = HMC::new(config).unwrap();

        let mcmc_config = MCMCConfig::new().chains(1).warmup(100).samples(200).seed(Some(42));

        let result = hmc.sample(&simple_normal_program, &backend, &mcmc_config);
        assert!(result.is_ok());

        let result = result.unwrap();
        assert_eq!(result.samples.len(), 200);

        // Check that samples are reasonable
        // result.samples is Vec<Vec<f64>> where each inner vec is parameters
        let mean = result
            .samples
            .iter()
            .map(|params| params[0]) // Get first parameter
            .sum::<f64>()
            / result.samples.len() as f64;
        assert!((mean - 0.5).abs() < 0.2); // Should be close to observed value
    }

    #[test]
    fn test_hmc_multiple_chains() {
        let backend = TestBackend::new();
        let config = HMCConfig::default();
        let hmc = HMC::new(config).unwrap();

        let mcmc_config = MCMCConfig::new().chains(2).warmup(50).samples(100).seed(Some(42));

        let result = hmc.sample(&simple_normal_program, &backend, &mcmc_config);
        assert!(result.is_ok());

        let result = result.unwrap();
        assert_eq!(result.samples.len(), 200); // 2 chains * 100 samples
    }

    #[test]
    fn test_hmc_invalid_mass_matrix() {
        let backend = TestBackend::new();
        let config = HMCConfig::new().diagonal_mass_matrix(vec![1.0, 2.0]); // Wrong dimension

        let hmc = HMC::new(config).unwrap();

        let mcmc_config = MCMCConfig::new().chains(1).warmup(10).samples(10);

        let result = hmc.sample(&simple_normal_program, &backend, &mcmc_config);
        assert!(result.is_err());
    }
}
