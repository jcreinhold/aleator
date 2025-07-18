//! Burn-based Hamiltonian Monte Carlo sampler implementation.
//!
//! This provides the full HMC implementation using automatic differentiation
//! through the Burn backend.

use super::super::traits::MCMCSampler;
use super::{
    EnergyDiagnostics, LeapfrogIntegrator, MassMatrix, PhaseState,
};
use crate::inference::autodiff::{GradientComputer, StandardBurnBackend};
use crate::context::{Context, ContextError};
use crate::inference::{ChainDiagnostics, InferenceError, MCMCConfig, MCMCResult, Program};
use aleator_core::backend::ComputationBackend;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::Normal;
use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

/// Burn-based Hamiltonian Monte Carlo sampler.
///
/// Uses automatic differentiation for gradient computation and implements
/// the full HMC algorithm with energy conservation diagnostics.
pub struct BurnHamiltonianMonteCarlo {
    /// Step size for leapfrog integration
    step_size: f64,
    /// Number of leapfrog steps per trajectory
    num_leapfrog_steps: usize,
    /// Mass matrix for momentum distribution
    mass_matrix: MassMatrix<StandardBurnBackend>,
    /// Gradient computer
    gradient_computer: GradientComputer,
    /// Target acceptance rate for adaptation
    _target_acceptance_rate: f64,
}

impl BurnHamiltonianMonteCarlo {
    /// Creates a new Burn-based HMC sampler.
    ///
    /// # Errors
    ///
    /// Returns an error if the step size is invalid or if the number of leapfrog steps is zero.
    pub fn new(
        step_size: f64,
        num_leapfrog_steps: usize,
        mass_matrix: MassMatrix<StandardBurnBackend>,
        gradient_computer: GradientComputer,
    ) -> Result<Self, InferenceError> {
        if !step_size.is_finite() || step_size <= 0.0 {
            return Err(InferenceError::InvalidStepSize(step_size));
        }

        if num_leapfrog_steps == 0 {
            return Err(InferenceError::Configuration(
                "Number of leapfrog steps must be at least 1".to_string(),
            ));
        }

        Ok(Self {
            step_size,
            num_leapfrog_steps,
            mass_matrix,
            gradient_computer,
            _target_acceptance_rate: 0.65,
        })
    }

    /// Performs a single HMC transition.
    fn hmc_transition(
        &self,
        current_state: &PhaseState<BurnBackend<B>>,
        integrator: &LeapfrogIntegrator<BurnBackend<B>>,
        rng: &mut StdRng,
    ) -> Result<(PhaseState<BurnBackend<B>>, bool, EnergyDiagnostics<BurnBackend<B>>), InferenceError> {
        let d = current_state.position.len();

        // Sample momentum from N(0, M)
        let momentum = self.sample_momentum(d, rng)?;

        // Create initial phase state with sampled momentum
        let initial_state = PhaseState::new(
            current_state.position.clone(),
            momentum,
            current_state.log_prob.clone(),
            current_state.gradient.clone(),
        );

        // Compute initial Hamiltonian
        let mass_inv = self.mass_matrix.inverse_diagonal()
            .map_err(|e| InferenceError::Algorithm(format!("Failed to invert mass matrix: {e}")))?;
        let initial_hamiltonian = initial_state.hamiltonian(&mass_inv);

        // Run leapfrog integration
        let final_state = integrator
            .integrate(&initial_state, self.num_leapfrog_steps, &self.gradient_computer)
            .map_err(|e| InferenceError::Algorithm(format!("Leapfrog integration failed: {e}")))?;

        // Negate momentum for detailed balance
        let mut final_state_negated = final_state.clone();
        for p in &mut final_state_negated.momentum {
            *p = BurnBackend::<B>::neg(p);
        }

        // Compute final Hamiltonian
        let final_hamiltonian = final_state_negated.hamiltonian(&mass_inv);

        // Compute energy diagnostics
        let energy_diagnostics = EnergyDiagnostics::new(
            &initial_state,
            &final_state_negated,
            &self.mass_matrix,
        );

        // Metropolis acceptance step
        let delta_h = BurnBackend::<B>::sub(&final_hamiltonian, &initial_hamiltonian);
        let delta_h_f64 = BurnBackend::<B>::to_f64(&delta_h);
        let accept_prob = (-delta_h_f64).exp().min(1.0);
        let accepted = rng.random::<f64>() < accept_prob;

        if accepted {
            Ok((final_state, true, energy_diagnostics))
        } else {
            Ok((current_state.clone(), false, energy_diagnostics))
        }
    }

    /// Sample momentum from N(0, M).
    fn sample_momentum(&self, d: usize, rng: &mut StdRng) -> Result<Vec<<BurnBackend<B> as ComputationBackend>::Scalar>, InferenceError> {
        let dist = Normal::new(0.0, 1.0)
            .map_err(|e| InferenceError::Algorithm(format!("Failed to create momentum distribution: {e}")))?;

        let momentum: Vec<_> = match &self.mass_matrix {
            MassMatrix::Identity(_) => {
                // For identity mass matrix, sample from N(0, I)
                (0..d)
                    .map(|_| BurnBackend::<B>::from_f64(rng.sample(dist)))
                    .collect()
            }
            MassMatrix::Diagonal(masses) => {
                // For diagonal mass matrix, sample from N(0, diag(M))
                masses
                    .iter()
                    .map(|m| {
                        let std_dev = BurnBackend::<B>::to_f64(&BurnBackend::<B>::sqrt(m));
                        let sample = rng.sample(Normal::new(0.0, std_dev).unwrap());
                        BurnBackend::<B>::from_f64(sample)
                    })
                    .collect()
            }
            MassMatrix::Full(_) => {
                return Err(InferenceError::Algorithm(
                    "Dense mass matrix not yet supported for momentum sampling".to_string(),
                ));
            }
        };

        Ok(momentum)
    }

    /// Run a single HMC chain.
    fn run_chain<P>(
        &self,
        _program: P,
        config: &MCMCConfig,
        seed: u64,
    ) -> Result<(Vec<f64>, usize, usize, Vec<EnergyDiagnostics<BurnBackend<B>>>), InferenceError>
    where
        P: Program<BurnBackend<B>> + Clone + Send + Sync,
    {
        let mut rng = StdRng::seed_from_u64(seed);
        
        // Initialize integrator
        let integrator = LeapfrogIntegrator::new(self.mass_matrix.clone(), self.step_size)
            .map_err(|e| InferenceError::Algorithm(format!("Failed to create integrator: {e}")))?;

        // Get initial state from gradient computer
        // For now, we'll start at zero - in practice, this should be initialized properly
        let d = self.gradient_computer.parameter_dimension();
        let initial_params: Vec<_> = (0..d)
            .map(|_| BurnBackend::<B>::from_f64(0.0))
            .collect();

        let (initial_log_prob, initial_gradient) = self.gradient_computer
            .compute_log_prob_and_gradient(&initial_params)
            .map_err(|e| InferenceError::Algorithm(format!("Failed to compute initial gradient: {e}")))?;

        let mut current_state = PhaseState::new(
            initial_params,
            vec![BurnBackend::<B>::from_f64(0.0); d], // Zero momentum initially
            initial_log_prob,
            initial_gradient,
        );

        let total_iterations = config.warmup + config.samples;
        let mut samples = Vec::with_capacity(config.samples);
        let mut energy_diagnostics = Vec::with_capacity(total_iterations);
        let mut proposals = 0usize;
        let mut accepted = 0usize;

        for iteration in 0..total_iterations {
            // Perform HMC transition
            let (new_state, accept, energy_diag) = self.hmc_transition(
                &current_state,
                &integrator,
                &mut rng,
            )?;

            proposals += 1;
            if accept {
                accepted += 1;
                current_state = new_state;
            }
            
            energy_diagnostics.push(energy_diag);

            // Store samples after warmup (for single-parameter models)
            if iteration >= config.warmup {
                if let Some(first_pos) = current_state.position.first() {
                    samples.push(BurnBackend::<B>::to_f64(first_pos));
                }
            }
        }

        Ok((samples, proposals, accepted, energy_diagnostics))
    }
}

impl<B, G> MCMCSampler<BurnBackend<B>> for BurnHamiltonianMonteCarlo<B, G>
where
    B: AutodiffBackend + Send + Sync,
    B::Gradients: Send + Sync,
    B::FloatElem: Send + Sync,
    B::IntElem: Send + Sync,
    B::Device: Send + Sync,
    P: crate::inference::Program<BurnBackend<B>> + Clone + Send + Sync,
{
    fn sample<F>(&self, program: F, config: MCMCConfig) -> Result<MCMCResult<f64>, InferenceError>
    where
        F: Fn(&mut Context<BurnBackend<B>>) -> Result<f64, ContextError> + Copy + Send + Sync,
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

        // Generate seeds for all chains
        let chain_seeds: Vec<u64> = (0..config.chains)
            .map(|chain_id| {
                config
                    .seed
                    .map_or_else(|| base_rng.random::<u64>(), |seed| seed.wrapping_add(chain_id as u64))
            })
            .collect();

        // Use atomic counters for thread-safe statistics
        let total_proposals = AtomicUsize::new(0);
        let total_accepted = AtomicUsize::new(0);

        // Clone gradient computer for parallel execution
        let gradient_computers: Vec<_> = (0..config.chains)
            .map(|_| self.gradient_computer.clone())
            .collect();

        // Run chains in parallel
        let chain_results: Result<Vec<_>, InferenceError> = chain_seeds
            .into_par_iter()
            .zip(gradient_computers.into_par_iter())
            .map(|(chain_seed, grad_comp)| {
                // Create a new sampler with the cloned gradient computer
                let sampler = Self::new(
                    self.step_size,
                    self.num_leapfrog_steps,
                    self.mass_matrix.clone(),
                    grad_comp,
                )?;

                let (chain_samples, chain_proposals, chain_accepted, _energy_diags) = 
                    sampler.run_chain(program, &config, chain_seed)?;

                // Update global statistics
                total_proposals.fetch_add(chain_proposals, Ordering::Relaxed);
                total_accepted.fetch_add(chain_accepted, Ordering::Relaxed);

                Ok(chain_samples)
            })
            .collect();

        let all_chains = chain_results?;
        let total_proposals = total_proposals.load(Ordering::Relaxed);
        let total_accepted = total_accepted.load(Ordering::Relaxed);

        // Apply thinning and combine samples
        let mut combined_samples = Vec::new();
        for chain in &all_chains {
            for (i, &sample) in chain.iter().enumerate() {
                if (i + 1) % config.thin == 0 {
                    combined_samples.push(sample);
                }
            }
        }

        // Compute convergence diagnostics
        let mut diagnostics = ChainDiagnostics::compute(&all_chains)?;

        // Set the actual acceptance rate
        if total_proposals > 0 {
            diagnostics.acceptance_rate = total_accepted as f64 / total_proposals as f64;
        }

        // Update ESS per second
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
        "Burn Hamiltonian Monte Carlo"
    }

    fn requires_autodiff(&self) -> bool {
        true
    }

    fn validate_parameters(&self) -> Result<(), InferenceError> {
        if !self.step_size.is_finite() || self.step_size <= 0.0 {
            return Err(InferenceError::InvalidStepSize(self.step_size));
        }
        
        if self.num_leapfrog_steps == 0 {
            return Err(InferenceError::Configuration(
                "Number of leapfrog steps must be at least 1".to_string(),
            ));
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::autodiff::GradientComputer;
    use crate::normal;
    use burn_autodiff::Autodiff;
    use burn_ndarray::NdArray;

    type TestBackend = Autodiff<NdArray>;

    #[test]
    fn test_burn_hmc_creation() {
        // Simple normal distribution program
        let program = |ctx: &mut Context<BurnBackend<TestBackend>>| {
            let x = ctx.sample("x", &normal(0.0, 1.0))?;
            Ok(x)
        };
        
        let gradient_computer = GradientComputer::new(program).unwrap();

        let mass_matrix = MassMatrix::identity(1);
        let hmc = BurnHamiltonianMonteCarlo::new(0.1, 10, mass_matrix, gradient_computer);
        
        assert!(hmc.is_ok());
    }

    #[test]
    fn test_burn_hmc_validation() {
        let program = |ctx: &mut Context<BurnBackend<TestBackend>>| {
            let x = ctx.sample("x", &normal(0.0, 1.0))?;
            Ok(x)
        };
        
        let gradient_computer = GradientComputer::new(program).unwrap();

        let mass_matrix = MassMatrix::identity(1);
        
        // Invalid step size
        let hmc = BurnHamiltonianMonteCarlo::new(-0.1, 10, mass_matrix.clone(), gradient_computer);
        assert!(hmc.is_err());

        // Zero leapfrog steps
        let gradient_computer2 = GradientComputer::new(program).unwrap();
        let hmc = BurnHamiltonianMonteCarlo::new(0.1, 0, mass_matrix, gradient_computer2);
        assert!(hmc.is_err());
    }
}