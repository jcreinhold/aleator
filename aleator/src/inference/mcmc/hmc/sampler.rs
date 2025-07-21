//! Hamiltonian Monte Carlo sampler implementation.
//!
//! Provides the main HMC sampler that implements the MCMCSampler trait.
//! This implementation requires the burn-backend feature.

#[cfg(feature = "burn-backend")]
use super::super::traits::MCMCSampler;
#[cfg(feature = "burn-backend")]
use crate::context::{Context, ContextError};
use crate::inference::InferenceError;
#[cfg(feature = "burn-backend")]
use crate::inference::{MCMCConfig, MCMCResult, Program};
#[cfg(feature = "burn-backend")]
use aleator_core::backend::{BurnBackend, ComputeBackend, NativeBackend};
#[cfg(feature = "burn-backend")]
use burn_autodiff::Autodiff;
#[cfg(feature = "burn-backend")]
use burn_ndarray::NdArray;

/// Configuration for Hamiltonian Monte Carlo.
#[derive(Debug, Clone)]
pub struct HMCConfig {
    /// Step size for leapfrog integration (ε)
    pub step_size: f64,
    /// Number of leapfrog steps (L)
    pub num_leapfrog_steps: usize,
    /// Mass matrix type
    pub mass_matrix_type: MassMatrixType,
    /// Whether to use dual averaging for step size adaptation
    pub adapt_step_size: bool,
    /// Target acceptance rate for dual averaging
    pub target_acceptance: f64,
    /// Initial step size for dual averaging
    pub initial_step_size: f64,
    /// Maximum tree depth for NUTS
    pub max_tree_depth: usize,
}

/// Mass matrix configuration
#[derive(Debug, Clone)]
pub enum MassMatrixType {
    /// Identity matrix M = I
    Identity,
    /// Diagonal matrix with specified diagonal values
    Diagonal(Vec<f64>),
    /// Dense matrix (full covariance)
    Dense(Vec<Vec<f64>>),
}

impl Default for HMCConfig {
    fn default() -> Self {
        Self {
            step_size: 0.1,
            num_leapfrog_steps: 10,
            mass_matrix_type: MassMatrixType::Identity,
            adapt_step_size: true,
            target_acceptance: 0.8,
            initial_step_size: 0.1,
            max_tree_depth: 10,
        }
    }
}

impl HMCConfig {
    /// Creates a new HMC configuration with default values.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the step size for leapfrog integration.
    ///
    /// # Arguments
    ///
    /// * `step_size` - The step size ε for leapfrog integration (must be positive)
    #[must_use]
    pub const fn step_size(mut self, step_size: f64) -> Self {
        self.step_size = step_size;
        self
    }

    /// Sets the number of leapfrog steps per HMC trajectory.
    ///
    /// # Arguments
    ///
    /// * `num_steps` - The number of leapfrog steps L (must be positive)
    #[must_use]
    pub const fn num_leapfrog_steps(mut self, num_steps: usize) -> Self {
        self.num_leapfrog_steps = num_steps;
        self
    }

    /// Sets the mass matrix type.
    ///
    /// # Arguments
    ///
    /// * `mass_matrix_type` - The type of mass matrix to use
    #[must_use]
    pub fn mass_matrix_type(mut self, mass_matrix_type: MassMatrixType) -> Self {
        self.mass_matrix_type = mass_matrix_type;
        self
    }

    /// Enables or disables step size adaptation.
    ///
    /// # Arguments
    ///
    /// * `adapt` - Whether to adapt the step size during warmup
    #[must_use]
    pub const fn adapt_step_size(mut self, adapt: bool) -> Self {
        self.adapt_step_size = adapt;
        self
    }

    /// Sets the target acceptance rate for adaptation.
    ///
    /// # Arguments
    ///
    /// * `rate` - Target acceptance rate (typically between 0.6 and 0.8)
    #[must_use]
    pub const fn target_acceptance(mut self, rate: f64) -> Self {
        self.target_acceptance = rate;
        self
    }
}

/// Hamiltonian Monte Carlo sampler.
#[allow(dead_code)]
pub struct HamiltonianMonteCarlo {
    config: HMCConfig,
}

impl HamiltonianMonteCarlo {
    /// Creates a new HMC sampler with the given configuration.
    ///
    /// # Errors
    ///
    /// Returns an error if the step size is not positive or if the number of steps is zero.
    pub fn new(config: HMCConfig) -> Result<Self, InferenceError> {
        if config.step_size <= 0.0 {
            return Err(InferenceError::Configuration("Step size must be positive".to_string()));
        }
        if config.num_leapfrog_steps == 0 {
            return Err(InferenceError::Configuration(
                "Number of leapfrog steps must be positive".to_string(),
            ));
        }

        Ok(Self { config })
    }

    /// Creates a new HMC sampler with default configuration.
    ///
    /// # Errors
    ///
    /// Returns an error if the default configuration is invalid (should never happen).
    pub fn with_defaults() -> Result<Self, InferenceError> {
        Self::new(HMCConfig::default())
    }
}

#[cfg(feature = "burn-backend")]
impl MCMCSampler for HamiltonianMonteCarlo {
    type Program<F>
        = F
    where
        F: Fn(&mut Context<NativeBackend<f64>>) -> Result<f64, ContextError> + Send + Sync;

    fn sample<F>(&self, program: F, config: MCMCConfig) -> Result<MCMCResult<f64>, InferenceError>
    where
        F: Fn(&mut Context<NativeBackend<f64>>) -> Result<f64, ContextError> + Send + Sync,
    {
        use super::{LeapfrogIntegrator, MassMatrix, PhaseState};
        use crate::inference::autodiff::GradientComputer;
        use aleator_core::backend::ComputeBackend as _;
        use rand::SeedableRng;
        use rand::prelude::*;
        use rand_distr::StandardNormal;
        use rayon::prelude::*;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::time::Instant;

        type Backend = BurnBackend<Autodiff<NdArray>>;

        // Validate configuration
        config.validate()?;

        // Validate HMC parameters
        if self.config.step_size <= 0.0 {
            return Err(InferenceError::Configuration("Step size must be positive".to_string()));
        }
        if self.config.num_leapfrog_steps == 0 {
            return Err(InferenceError::Configuration(
                "Number of leapfrog steps must be positive".to_string(),
            ));
        }

        let start_time = Instant::now();

        // Create gradient computer from program
        let grad_computer = GradientComputer::new(&program)
            .map_err(|e| InferenceError::Algorithm(format!("Failed to create gradient computer: {e}")))?;

        // Get parameter dimension
        let dim = grad_computer.num_parameters();
        if dim == 0 {
            return Err(InferenceError::Algorithm("No parameters to sample".to_string()));
        }

        // Create mass matrix based on configuration
        let mass_matrix = match &self.config.mass_matrix_type {
            MassMatrixType::Identity => MassMatrix::<Backend>::identity(dim),
            MassMatrixType::Diagonal(masses) => {
                if masses.len() != dim {
                    return Err(InferenceError::Configuration(format!(
                        "Diagonal mass matrix dimension {} doesn't match parameter dimension {}",
                        masses.len(),
                        dim
                    )));
                }
                MassMatrix::<Backend>::diagonal(masses.clone())
                    .map_err(|e| InferenceError::Configuration(format!("Invalid mass matrix: {e}")))?
            }
            MassMatrixType::Dense(matrix) => {
                if matrix.len() != dim || matrix.iter().any(|row| row.len() != dim) {
                    return Err(InferenceError::Configuration(
                        "Dense mass matrix dimensions don't match parameter dimension".to_string(),
                    ));
                }
                MassMatrix::<Backend>::full(matrix.clone())
                    .map_err(|e| InferenceError::Configuration(format!("Invalid mass matrix: {e}")))?
            }
        };

        // Create leapfrog integrator
        let integrator = LeapfrogIntegrator::new(mass_matrix.clone(), self.config.step_size)
            .map_err(|e| InferenceError::Configuration(format!("Invalid integrator config: {e}")))?;

        // Use atomic counters for thread-safe statistics
        let total_proposals = AtomicUsize::new(0);
        let total_accepted = AtomicUsize::new(0);

        // Run chains in parallel
        let chain_results: Result<Vec<_>, InferenceError> = (0..config.chains)
            .into_par_iter()
            .map(|chain_id| {
                // Create chain-specific RNG
                let mut rng = if let Some(seed) = config.seed {
                    StdRng::seed_from_u64(seed.wrapping_add(chain_id as u64))
                } else {
                    StdRng::from_rng(&mut rand::rng())
                };

                // Initialize chain with small random values
                let initial_params: Vec<_> = (0..dim)
                    .map(|_| Backend::from_f64(rng.random::<f64>().mul_add(0.2, 0.4))) // Between 0.4 and 0.6
                    .collect();

                // Get initial log prob and gradient
                let (initial_log_prob, initial_gradient) = grad_computer
                    .compute_log_prob_and_gradient(&program, &initial_params)
                    .map_err(|e| InferenceError::Algorithm(format!("Failed to compute initial gradient: {e}")))?;

                // Validate gradient is finite
                validate_finite::<Backend>(&initial_gradient)?;

                let mut current_state = PhaseState::<Backend>::new(
                    initial_params,
                    vec![Backend::from_f64(0.0); dim], // Zero momentum initially
                    initial_log_prob,
                    initial_gradient,
                );

                let total_iterations = config.warmup + config.samples;
                let mut samples = Vec::with_capacity(config.samples);
                let mut chain_proposals = 0usize;
                let mut chain_accepted = 0usize;

                for iteration in 0..total_iterations {
                    // Sample fresh momentum from N(0, M)
                    let momentum = sample_momentum::<Backend>(&mass_matrix, dim, &mut rng)?;

                    // Create initial phase state with sampled momentum
                    let initial_state = PhaseState::<Backend>::new(
                        current_state.position.clone(),
                        momentum,
                        current_state.log_prob.clone(),
                        current_state.gradient.clone(),
                    );

                    // Compute initial Hamiltonian
                    let initial_hamiltonian = compute_hamiltonian::<Backend>(&initial_state, &mass_matrix)?;

                    // Run leapfrog integration
                    let mut trajectory_state = initial_state.clone();
                    for _ in 0..self.config.num_leapfrog_steps {
                        trajectory_state =
                            leapfrog_step::<Backend, F>(&trajectory_state, &integrator, &grad_computer, &program)?;
                    }

                    // Negate momentum for detailed balance
                    let final_state = PhaseState::<Backend>::new(
                        trajectory_state.position.clone(),
                        trajectory_state.momentum.iter().map(Backend::neg).collect(),
                        trajectory_state.log_prob.clone(),
                        trajectory_state.gradient.clone(),
                    );

                    // Compute final Hamiltonian
                    let final_hamiltonian = compute_hamiltonian::<Backend>(&final_state, &mass_matrix)?;

                    // Metropolis acceptance step
                    let delta_h = Backend::sub(&final_hamiltonian, &initial_hamiltonian);
                    let delta_h_f64 = Backend::to_f64(&delta_h);
                    let accept_prob = (-delta_h_f64).exp().min(1.0);

                    chain_proposals += 1;

                    if rng.random::<f64>() < accept_prob {
                        chain_accepted += 1;
                        current_state = PhaseState::<Backend>::new(
                            trajectory_state.position,
                            vec![Backend::from_f64(0.0); dim], // Reset momentum
                            trajectory_state.log_prob,
                            trajectory_state.gradient,
                        );
                    }

                    // Store samples after warmup
                    if iteration >= config.warmup && (iteration - config.warmup + 1) % config.thin == 0 {
                        // For now, return first parameter
                        if let Some(first_param) = current_state.position.first() {
                            samples.push(Backend::to_f64(first_param));
                        }
                    }
                }

                // Update global statistics
                total_proposals.fetch_add(chain_proposals, Ordering::Relaxed);
                total_accepted.fetch_add(chain_accepted, Ordering::Relaxed);

                Ok(samples)
            })
            .collect();

        let all_chains = chain_results?;

        // Compute diagnostics
        use crate::inference::ChainDiagnostics;
        let mut diagnostics = ChainDiagnostics::compute(&all_chains)?;

        // Set acceptance rate
        let total_props = total_proposals.load(Ordering::Relaxed);
        if total_props > 0 {
            diagnostics.acceptance_rate = total_accepted.load(Ordering::Relaxed) as f64 / total_props as f64;
        }

        // Update ESS per second
        let elapsed_secs = start_time.elapsed().as_secs_f64();
        if elapsed_secs > 0.0 {
            diagnostics.ess_per_second = diagnostics.ess / elapsed_secs;
        }

        // Combine samples
        let combined_samples: Vec<f64> = all_chains.iter().flatten().copied().collect();

        // Helper functions
        fn sample_momentum<B: aleator_core::backend::burn::GradientBackend + ComputeBackend>(
            mass_matrix: &MassMatrix<B>,
            dim: usize,
            rng: &mut StdRng,
        ) -> Result<Vec<B::Tensor>, InferenceError> {
            match mass_matrix {
                MassMatrix::Identity(_) => {
                    // Sample from N(0, I)
                    Ok((0..dim).map(|_| B::from_f64(rng.sample(StandardNormal))).collect())
                }
                MassMatrix::Diagonal { diagonal, .. } => {
                    // Sample from N(0, diag(M))
                    let diag_vals = B::tensor_to_vec(diagonal);
                    Ok(diag_vals
                        .iter()
                        .map(|m| {
                            let std_dev = B::to_f64(&B::sqrt(m)).sqrt();
                            B::from_f64(rng.sample::<f64, _>(StandardNormal) * std_dev)
                        })
                        .collect())
                }
                MassMatrix::Full { cholesky, dim, .. } => {
                    // Sample z ~ N(0, I) then compute L * z
                    let z: Vec<B::Scalar> = (0..*dim).map(|_| B::from_f64(rng.sample(StandardNormal))).collect();
                    let z_tensor = B::tensor_from_slice(&z, &[*dim]);
                    let momentum_tensor = B::tensor_matmul(cholesky, &z_tensor);
                    Ok(B::tensor_to_vec(&momentum_tensor))
                }
            }
        }

        fn compute_hamiltonian<B: aleator_core::backend::burn::GradientBackend + ComputeBackend>(
            state: &PhaseState<B>,
            mass_matrix: &MassMatrix<B>,
        ) -> Result<B::Scalar, InferenceError> {
            // H(θ,p) = U(θ) + K(p) = -log_prob(θ) + (1/2)p^T M^(-1) p
            let potential_energy = B::neg(&state.log_prob);

            // Compute kinetic energy
            let inv_mass_p = mass_matrix
                .apply_inverse(&state.momentum)
                .map_err(|e| InferenceError::Algorithm(format!("Failed to apply inverse mass matrix: {e}")))?;

            let mut kinetic_energy = B::from_f64(0.0);
            for (p, inv_m_p) in state.momentum.iter().zip(inv_mass_p.iter()) {
                kinetic_energy = B::add(&kinetic_energy, &B::mul(p, inv_m_p));
            }
            kinetic_energy = B::mul(&B::from_f64(0.5), &kinetic_energy);

            Ok(B::add(&potential_energy, &kinetic_energy))
        }

        fn leapfrog_step<B, P>(
            state: &PhaseState<B>,
            integrator: &LeapfrogIntegrator<B>,
            grad_computer: &GradientComputer,
            program: &P,
        ) -> Result<PhaseState<B>, InferenceError>
        where
            B: aleator_core::backend::burn::GradientBackend + ComputeBackend,
            P: Program<BurnBackend<Autodiff<NdArray>>>,
        {
            integrator
                .step(state, grad_computer, program)
                .map_err(|e| InferenceError::Algorithm(format!("Leapfrog step failed: {e}")))
        }

        Ok(MCMCResult {
            samples: combined_samples,
            chains: all_chains,
            diagnostics,
        })
    }
}

/// Validate all values in a slice are finite
#[allow(dead_code)]
fn validate_finite<B: aleator_core::backend::ComputeBackend>(values: &[B::Scalar]) -> Result<(), InferenceError> {
    for (i, val) in values.iter().enumerate() {
        let v = B::to_f64(val);
        if !v.is_finite() {
            return Err(InferenceError::NumericalInstability(format!(
                "Non-finite value {v} at index {i}"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use aleator_core::backend::{ComputeBackend, NativeBackend};

    #[test]
    fn test_validate_finite_with_valid_values() {
        let values = vec![
            NativeBackend::from_f64(1.0),
            NativeBackend::from_f64(-2.5),
            NativeBackend::from_f64(0.0),
            NativeBackend::from_f64(1e10),
        ];
        assert!(validate_finite::<NativeBackend>(&values).is_ok());
    }

    #[test]
    fn test_validate_finite_with_nan() {
        let values = vec![
            NativeBackend::from_f64(1.0),
            NativeBackend::from_f64(f64::NAN),
            NativeBackend::from_f64(3.0),
        ];
        let result = validate_finite::<NativeBackend>(&values);
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(matches!(err, InferenceError::NumericalInstability(_)));
        assert!(err.to_string().contains("index 1"));
    }

    #[test]
    fn test_validate_finite_with_infinity() {
        let values = vec![
            NativeBackend::from_f64(1.0),
            NativeBackend::from_f64(2.0),
            NativeBackend::from_f64(f64::INFINITY),
        ];
        let result = validate_finite::<NativeBackend>(&values);
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(matches!(err, InferenceError::NumericalInstability(_)));
        assert!(err.to_string().contains("index 2"));
    }

    #[test]
    fn test_validate_finite_with_negative_infinity() {
        let values = vec![NativeBackend::from_f64(f64::NEG_INFINITY), NativeBackend::from_f64(1.0)];
        let result = validate_finite::<NativeBackend>(&values);
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(matches!(err, InferenceError::NumericalInstability(_)));
        assert!(err.to_string().contains("index 0"));
    }

    #[test]
    fn test_validate_finite_empty_slice() {
        let values: Vec<f64> = vec![];
        assert!(validate_finite::<NativeBackend>(&values).is_ok());
    }
}
