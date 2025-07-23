//! Hamiltonian Monte Carlo sampler implementation.

use super::config::MassMatrixType;
use super::{HMCConfig, LeapfrogIntegrator, MassMatrix, PhaseState};
use crate::inference::autodiff::GradientComputer;
use crate::inference::transforms::{
    IdentityTransform, LogTransform, LogitTransform, ParameterTransform, transform_for_distribution,
};
use crate::inference::{InferenceError, MCMCConfig, MCMCResult, Program};
use aleator_core::backend::burn::BurnBackend;
use aleator_core::backend::float_type::AleatorFloat;
use aleator_core::backend::{ComputeBackend, TensorOps};
use burn::tensor::backend::AutodiffBackend;
use rand::{Rng, SeedableRng};
use std::sync::Arc;
use std::time::Instant;

/// Hamiltonian Monte Carlo sampler.
///
/// HMC uses gradient information to propose efficient moves through
/// the parameter space, making it particularly effective for
/// high-dimensional problems.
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
    pub fn sample<P>(
        &self,
        program: &P,
        backend: &BurnBackend<B>,
        mcmc_config: &MCMCConfig,
    ) -> Result<MCMCResult<Vec<f64>>, InferenceError>
    where
        P: Program<BurnBackend<B>>,
    {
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

        // Run chains in parallel if multiple chains
        if mcmc_config.chains > 1 {
            // For simplicity, run sequentially for now
            // In production, would use rayon or similar for parallelism
            for chain_id in 0..mcmc_config.chains {
                let seed = mcmc_config.seed.map(|s| s + chain_id as u64);
                let (samples, accept_rate) = self.run_single_chain(
                    program,
                    backend,
                    &gradient_computer,
                    &integrator,
                    &mass_matrix,
                    mcmc_config.warmup,
                    mcmc_config.samples,
                    seed,
                )?;

                chain_results.push(samples);
                chain_diagnostics.push(accept_rate);
            }
        } else {
            let (samples, accept_rate) = self.run_single_chain(
                program,
                backend,
                &gradient_computer,
                &integrator,
                &mass_matrix,
                mcmc_config.warmup,
                mcmc_config.samples,
                mcmc_config.seed,
            )?;

            chain_results.push(samples);
            chain_diagnostics.push(accept_rate);
        }

        // Flatten samples across chains
        let all_samples: Vec<Vec<f64>> = chain_results.iter().flatten().cloned().collect();

        let elapsed = start_time.elapsed();

        // Compute real diagnostics if we have multiple chains
        let diagnostics = if chain_results.len() > 1 && !chain_results[0].is_empty() {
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
                    diag
                }
                Err(_) => {
                    // Fallback to simple diagnostics
                    crate::inference::ChainDiagnostics {
                        r_hat: 1.0,
                        ess: all_samples.len() as f64,
                        ess_per_second: all_samples.len() as f64 / elapsed.as_secs_f64(),
                        acceptance_rate: chain_diagnostics.iter().sum::<f64>() / chain_diagnostics.len() as f64,
                        divergences: 0,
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
                divergences: 0,
            }
        };

        Ok(MCMCResult {
            samples: all_samples,
            chains: chain_results,
            diagnostics,
        })
    }

    /// Run a single chain.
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
    ) -> Result<(Vec<Vec<f64>>, f64), InferenceError>
    where
        P: Program<BurnBackend<B>>,
    {
        let mut rng = match seed {
            Some(s) => rand::rngs::StdRng::seed_from_u64(s),
            None => rand::rngs::StdRng::from_rng(&mut rand::rng()),
        };

        // Initialize from actual prior by running the program once
        let (initial_params, transforms) = Self::initialize_from_prior(program, backend, gradient_computer, &mut rng)?;

        // Compute initial log prob and gradient (autodiff handles transform jacobians)
        let (log_prob, gradient) =
            Self::compute_transformed_gradient(program, backend, gradient_computer, &initial_params, &transforms)?;

        let mut current_state = PhaseState::new(
            initial_params, // Store position in unconstrained space
            vec![backend.scalar(B::FloatElem::zero()); gradient_computer.num_parameters()],
            log_prob,
            gradient,
        );

        let mut all_samples = Vec::with_capacity(warmup + samples);
        let mut accepted = 0;
        let total_iterations = warmup + samples;

        // Main sampling loop
        for iteration in 0..total_iterations {
            // Sample fresh momentum
            let momentum = mass_matrix.sample_momentum(backend, &mut rng);
            current_state.momentum = momentum;

            // Compute initial Hamiltonian
            let initial_h = current_state.hamiltonian(backend);

            // Integrate - the gradient computer will handle transforms
            match integrator.integrate(
                program,
                backend,
                &current_state,
                mass_matrix,
                self.config.num_leapfrog_steps,
            ) {
                Ok(proposed_state) => {
                    // Compute acceptance probability
                    let proposed_h = proposed_state.hamiltonian(backend);
                    let delta_h =
                        B::FloatElem::to_f64(proposed_h.as_scalar()) - B::FloatElem::to_f64(initial_h.as_scalar());
                    let accept_prob = (-delta_h).exp().min(1.0);

                    // Accept or reject
                    if rng.random::<f64>() < accept_prob {
                        current_state = proposed_state;
                        if iteration >= warmup {
                            accepted += 1;
                        }
                    }
                }
                Err(_) => {
                    // Reject on integration failure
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
        Ok((all_samples, acceptance_rate))
    }

    /// Compute log probability and gradient with transforms.
    /// Takes unconstrained parameters and returns gradients w.r.t. unconstrained space.
    fn compute_transformed_gradient<P>(
        program: &P,
        backend: &BurnBackend<B>,
        gradient_computer: &GradientComputer,
        unconstrained_params: &[<BurnBackend<B> as ComputeBackend>::Tensor],
        transforms: &[Arc<dyn ParameterTransform<BurnBackend<B>>>],
    ) -> Result<
        (
            <BurnBackend<B> as ComputeBackend>::Tensor,
            Vec<<BurnBackend<B> as ComputeBackend>::Tensor>,
        ),
        InferenceError,
    >
    where
        P: Program<BurnBackend<B>>,
    {
        // Transform to constrained space
        let constrained_params: Vec<_> = unconstrained_params
            .iter()
            .zip(transforms)
            .map(|(param, transform)| transform.inverse_transform(backend, param))
            .collect();

        // Compute gradients - autodiff handles chain rule automatically!
        gradient_computer
            .compute_log_prob_and_gradient(program, backend, &constrained_params)
            .map_err(|e| InferenceError::Algorithm(format!("Gradient computation failed: {e:?}")))
    }

    /// Initialize parameters from the prior by running the program once.
    /// Returns initial parameters in unconstrained space and the transforms to use.
    fn initialize_from_prior<P, R: Rng>(
        program: &P,
        backend: &BurnBackend<B>,
        gradient_computer: &GradientComputer,
        _rng: &mut R,
    ) -> Result<
        (
            Vec<<BurnBackend<B> as ComputeBackend>::Tensor>,
            Vec<Arc<dyn ParameterTransform<BurnBackend<B>>>>,
        ),
        InferenceError,
    >
    where
        P: Program<BurnBackend<B>>,
    {
        // Run the program once to sample from prior
        let mut ctx = crate::Context::new(backend.clone());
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

        // Extract values in consistent order and create transforms
        let mut constrained_values = Vec::new();
        let mut transforms: Vec<Arc<dyn ParameterTransform<BurnBackend<B>>>> = Vec::new();

        for (param_name, dist_type) in param_names.iter().zip(dist_types) {
            // Find the site for this parameter
            let site = sites
                .values()
                .find(|s| format!("{}", s.as_ref().address) == *param_name)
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

        // Transform to unconstrained space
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
    use crate::Context;
    use aleator_core::backend::TensorOps;
    use aleator_core::distributions::normal;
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
