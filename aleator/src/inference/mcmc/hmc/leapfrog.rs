//! Leapfrog integrator for Hamiltonian dynamics.
//!
//! The leapfrog integrator is a symplectic numerical method that preserves
//! the geometric properties of Hamiltonian dynamics, including time-reversibility
//! and volume preservation in phase space.

use super::divergence::{DivergenceType, LeapfrogResult};
use super::mass_matrix::MassMatrix;
use super::state::PhaseState;
use crate::inference::autodiff::GradientComputer;
use crate::inference::{InferenceError, Program};
use aleator_core::backend::burn::BurnBackend;
use aleator_core::backend::float_type::AleatorFloat;
use aleator_core::backend::{ComputeBackend, TensorOps};
use burn::tensor::backend::AutodiffBackend;

/// Leapfrog integrator for HMC.
///
/// Implements the symplectic leapfrog method for integrating Hamilton's equations:
/// - dq/dt = ∂H/∂p = M^(-1) p
/// - dp/dt = -∂H/∂q = -∂U/∂q = ∇log π(q)
pub struct LeapfrogIntegrator<B: AutodiffBackend>
where
    B::FloatElem: AleatorFloat,
{
    /// Step size for integration.
    step_size: f64,
    /// Gradient computer for the program.
    gradient_computer: GradientComputer,
    /// Phantom data for backend type.
    _phantom: std::marker::PhantomData<B>,
}

impl<B: AutodiffBackend> LeapfrogIntegrator<B>
where
    B::FloatElem: AleatorFloat,
{
    /// Create a new leapfrog integrator.
    ///
    /// # Arguments
    ///
    /// * `step_size` - Step size ε for integration
    /// * `program` - The probabilistic program
    /// * `backend` - The gradient backend
    ///
    /// # Errors
    ///
    /// Returns error if gradient computer initialization fails.
    pub fn new<P>(step_size: f64, program: &P, backend: &BurnBackend<B>) -> Result<Self, InferenceError>
    where
        P: Program<BurnBackend<B>>,
    {
        if step_size <= 0.0 {
            return Err(InferenceError::Configuration(format!(
                "Step size must be positive, got {step_size}",
            )));
        }

        let gradient_computer = GradientComputer::new(program, backend)
            .map_err(|e| InferenceError::Algorithm(format!("Failed to create gradient computer: {e}")))?;

        Ok(Self {
            step_size,
            gradient_computer,
            _phantom: std::marker::PhantomData,
        })
    }

    /// Perform a single leapfrog step.
    ///
    /// The leapfrog method consists of three substeps:
    /// 1. Half step for momentum: p' = p + (ε/2) * ∇log π(q)
    /// 2. Full step for position: q' = q + ε * M^(-1) * p'
    /// 3. Half step for momentum: p'' = p' + (ε/2) * ∇log π(q')
    ///
    /// # Errors
    ///
    /// Returns error if gradient computation fails or numerical instability is detected.
    pub fn step<P>(
        &self,
        program: &P,
        backend: &BurnBackend<B>,
        state: &PhaseState<BurnBackend<B>>,
        mass_matrix: &MassMatrix<BurnBackend<B>>,
    ) -> Result<PhaseState<BurnBackend<B>>, InferenceError>
    where
        P: Program<BurnBackend<B>>,
    {
        let half_step = backend.scalar(B::FloatElem::from_f64(self.step_size / 2.0));
        let full_step = backend.scalar(B::FloatElem::from_f64(self.step_size));

        // Step 1: Half momentum update
        // p' = p + (ε/2) * ∇log π(q)
        let momentum_half: Vec<_> = state
            .momentum
            .iter()
            .zip(state.gradient.iter())
            .map(|(p, grad)| {
                let step_grad = backend.mul(&half_step, grad);
                backend.add(p, &step_grad)
            })
            .collect();

        // Step 2: Full position update
        // q' = q + ε * M^(-1) * p'
        let m_inv_p = mass_matrix.apply_inverse(backend, &momentum_half);
        let position_new: Vec<_> = state
            .position
            .iter()
            .zip(m_inv_p.iter())
            .map(|(q, m_inv_p_i)| {
                let step_velocity = backend.mul(&full_step, m_inv_p_i);
                backend.add(q, &step_velocity)
            })
            .collect();

        // Step 3: Compute gradient at new position
        let (log_prob_new, gradient_new) = self
            .gradient_computer
            .compute_log_prob_and_gradient(program, backend, &position_new)
            .map_err(|e| InferenceError::Algorithm(format!("Gradient computation failed: {e}")))?;

        // Step 4: Half momentum update
        // p'' = p' + (ε/2) * ∇log π(q')
        let momentum_new: Vec<_> = momentum_half
            .iter()
            .zip(gradient_new.iter())
            .map(|(p, grad)| {
                let step_grad = backend.mul(&half_step, grad);
                backend.add(p, &step_grad)
            })
            .collect();

        Ok(PhaseState::new(position_new, momentum_new, log_prob_new, gradient_new))
    }

    /// Integrate for multiple steps with divergence detection.
    ///
    /// Performs `num_steps` leapfrog steps starting from the given state.
    /// Monitors for both numerical instability and energy divergences.
    ///
    /// # Arguments
    ///
    /// * `max_energy_divergence` - Maximum allowed energy increase before declaring divergence
    ///
    /// # Returns
    ///
    /// Returns `LeapfrogResult` which can be either successful integration or divergence info.
    pub fn integrate_with_divergence_check<P>(
        &self,
        program: &P,
        backend: &BurnBackend<B>,
        state: &PhaseState<BurnBackend<B>>,
        mass_matrix: &MassMatrix<BurnBackend<B>>,
        num_steps: usize,
        max_energy_divergence: f64,
    ) -> LeapfrogResult<BurnBackend<B>>
    where
        P: Program<BurnBackend<B>>,
    {
        let mut current_state = state.clone();
        let initial_energy = state.hamiltonian(backend);

        for step_idx in 0..num_steps {
            // Try to take a leapfrog step
            let next_state = match self.step(program, backend, &current_state, mass_matrix) {
                Ok(state) => state,
                Err(_) => {
                    // Step failed - likely gradient computation error
                    return LeapfrogResult::Diverged {
                        divergence_type: DivergenceType::NumericalInstability {
                            details: format!("Gradient computation failed at step {step_idx}"),
                        },
                        step: step_idx,
                        last_valid_state: Some(current_state),
                    };
                }
            };

            // Check for numerical issues (NaN/Inf)
            if !Self::is_state_valid(&next_state) {
                return LeapfrogResult::Diverged {
                    divergence_type: DivergenceType::NumericalInstability {
                        details: format!("NaN or Inf detected at step {step_idx}"),
                    },
                    step: step_idx,
                    last_valid_state: Some(current_state),
                };
            }

            // Check for energy divergence
            let current_energy = next_state.hamiltonian(backend);
            let energy_change = backend.sub(&current_energy, &initial_energy);
            let energy_change_scalar = energy_change.as_scalar();

            if energy_change_scalar > B::FloatElem::from_f64(max_energy_divergence) {
                return LeapfrogResult::Diverged {
                    divergence_type: DivergenceType::EnergyDivergence {
                        energy_change: B::FloatElem::to_f64(energy_change_scalar),
                        threshold: max_energy_divergence,
                    },
                    step: step_idx,
                    last_valid_state: Some(current_state),
                };
            }

            current_state = next_state;
        }

        LeapfrogResult::Success(current_state)
    }

    /// Integrate for multiple steps (legacy method without divergence detection).
    ///
    /// Performs `num_steps` leapfrog steps starting from the given state.
    ///
    /// # Errors
    ///
    /// Returns error if any leapfrog step fails or numerical instability is detected.
    pub fn integrate<P>(
        &self,
        program: &P,
        backend: &BurnBackend<B>,
        state: &PhaseState<BurnBackend<B>>,
        mass_matrix: &MassMatrix<BurnBackend<B>>,
        num_steps: usize,
    ) -> Result<PhaseState<BurnBackend<B>>, InferenceError>
    where
        P: Program<BurnBackend<B>>,
    {
        // Use the new method with a very high divergence threshold (effectively disabled)
        match self.integrate_with_divergence_check(
            program,
            backend,
            state,
            mass_matrix,
            num_steps,
            1e10, // Very high threshold
        ) {
            LeapfrogResult::Success(state) => Ok(state),
            LeapfrogResult::Diverged {
                divergence_type, step, ..
            } => {
                match divergence_type {
                    DivergenceType::NumericalInstability { details } => {
                        Err(InferenceError::NumericalInstability(format!("Step {step}: {details}")))
                    }
                    DivergenceType::EnergyDivergence { .. } => {
                        // This shouldn't happen with the high threshold
                        Err(InferenceError::NumericalInstability(format!(
                            "Unexpected energy divergence at step {step}"
                        )))
                    }
                }
            }
        }
    }

    /// Check if the state contains valid (finite) values.
    fn is_state_valid(state: &PhaseState<BurnBackend<B>>) -> bool {
        // Check log probability
        if !state.log_prob.as_scalar().is_finite() {
            return false;
        }

        // Check positions
        for q in &state.position {
            if !q.as_scalar().is_finite() {
                return false;
            }
        }

        // Check momenta
        for p in &state.momentum {
            if !p.as_scalar().is_finite() {
                return false;
            }
        }

        // Check gradients
        for g in &state.gradient {
            if !g.as_scalar().is_finite() {
                return false;
            }
        }

        true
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

    fn quadratic_program(ctx: &mut Context<TestBackend>) -> Result<(), crate::context::ContextError> {
        // Simple gaussian target: sample from N(0, 1)
        let _x = ctx.sample("x", &normal(ctx.backend(), 0.0, 1.0))?;
        Ok(())
    }

    #[test]
    fn test_leapfrog_single_step() {
        let backend = TestBackend::new();
        let integrator = LeapfrogIntegrator::new(0.1, &quadratic_program, &backend).unwrap();

        // Initial state at x = 1.0, p = 0.5
        let position = vec![backend.scalar(1.0)];
        let momentum = vec![backend.scalar(0.5)];

        // For standard normal: gradient = -x
        let gradient = vec![backend.scalar(-1.0)];
        let log_prob = backend.scalar(-0.5); // -0.5 * 1^2

        let state = PhaseState::new(position, momentum, log_prob, gradient);
        let mass_matrix = MassMatrix::identity(1);

        // Perform one leapfrog step
        let new_state = integrator
            .step(&quadratic_program, &backend, &state, &mass_matrix)
            .unwrap();

        // Verify the state is valid
        assert!(new_state.log_prob.as_scalar().is_finite());
        assert!(new_state.position[0].as_scalar().is_finite());
        assert!(new_state.momentum[0].as_scalar().is_finite());
    }

    #[test]
    fn test_leapfrog_energy_conservation() {
        let backend = TestBackend::new();
        let step_size = 0.01;
        let integrator = LeapfrogIntegrator::new(step_size, &quadratic_program, &backend).unwrap();

        // Initial state
        let position = vec![backend.scalar(1.5)];
        let momentum = vec![backend.scalar(-0.5)];
        let gradient = vec![backend.scalar(-1.5)]; // For standard normal, grad = -x
        let log_prob = backend.scalar(-1.125); // -0.5 * 1.5^2

        let initial_state = PhaseState::new(position, momentum, log_prob, gradient);
        let mass_matrix = MassMatrix::identity(1);

        // Compute initial Hamiltonian
        let initial_h = initial_state.hamiltonian(&backend);

        // Integrate for many steps
        let final_state = integrator
            .integrate(&quadratic_program, &backend, &initial_state, &mass_matrix, 1000)
            .unwrap();

        // Compute final Hamiltonian
        let final_h = final_state.hamiltonian(&backend);

        // Energy should be approximately conserved
        let energy_diff = (final_h.as_scalar() - initial_h.as_scalar()).abs();
        let relative_error = energy_diff / initial_h.as_scalar().abs();

        // With step size 0.01 and 1000 steps, we expect some numerical drift
        // The simple gaussian target should still conserve energy reasonably well
        assert!(
            relative_error < 1.0,
            "Energy not conserved: relative error = {relative_error}"
        );
    }

    #[test]
    fn test_leapfrog_reversibility() {
        let backend = TestBackend::new();
        let integrator = LeapfrogIntegrator::new(0.1, &quadratic_program, &backend).unwrap();

        // Initial state
        let position = vec![backend.scalar(0.7)];
        let momentum = vec![backend.scalar(1.2)];
        let gradient = vec![backend.scalar(-0.7)]; // For standard normal, grad = -x
        let log_prob = backend.scalar(-0.245); // -0.5 * 0.7^2

        let initial_state = PhaseState::new(position, momentum, log_prob, gradient);
        let mass_matrix = MassMatrix::identity(1);

        // Forward integration
        let forward_state = integrator
            .integrate(&quadratic_program, &backend, &initial_state, &mass_matrix, 100)
            .unwrap();

        // Reverse momentum
        let reversed_momentum = vec![backend.neg(&forward_state.momentum[0])];
        let reversed_state = PhaseState::new(
            forward_state.position.clone(),
            reversed_momentum,
            forward_state.log_prob.clone(),
            forward_state.gradient,
        );

        // Backward integration
        let final_state = integrator
            .integrate(&quadratic_program, &backend, &reversed_state, &mass_matrix, 100)
            .unwrap();

        // Should return close to initial position
        let pos_error = (final_state.position[0].as_scalar() - initial_state.position[0].as_scalar()).abs();
        let mom_error = (final_state.momentum[0].as_scalar() + initial_state.momentum[0].as_scalar()).abs();

        assert!(pos_error < 1e-2, "Position not reversed: error = {pos_error}");
        assert!(mom_error < 1e-2, "Momentum not reversed: error = {mom_error}");
    }

    #[test]
    fn test_leapfrog_validation() {
        let backend = TestBackend::new();

        // Should fail with non-positive step size
        let result = LeapfrogIntegrator::<Autodiff<NdArray<f64>>>::new(0.0, &quadratic_program, &backend);
        assert!(result.is_err());

        let result = LeapfrogIntegrator::<Autodiff<NdArray<f64>>>::new(-0.1, &quadratic_program, &backend);
        assert!(result.is_err());
    }
}
