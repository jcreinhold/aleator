use crate::inference::Program;
use crate::inference::autodiff::{GradientComputer, GradientError, StandardBurnBackend, StandardBurnScalar};
use crate::inference::mcmc::hmc::{MassMatrix, PhaseState};
use aleator_core::backend::ComputationBackend;
use aleator_core::backend::burn::GradientBackend;
use thiserror::Error;

/// Errors that can occur during leapfrog integration
#[derive(Debug, Error)]
pub enum LeapfrogError {
    /// Gradient computation failed
    #[error("Gradient computation failed: {0}")]
    Gradient(#[from] GradientError),

    /// Invalid step size
    #[error("Invalid step size: {step_size} (must be positive and finite)")]
    InvalidStepSize {
        /// The invalid step size value
        step_size: f64,
    },

    /// Invalid number of integration steps
    #[error("Invalid number of steps: {steps} (must be positive)")]
    InvalidSteps {
        /// The invalid number of steps
        steps: usize,
    },

    /// Numerical instability detected (NaN/infinite values)
    #[error("Numerical instability detected")]
    NumericalInstability,

    /// State dimension mismatch
    #[error("State dimension mismatch")]
    DimensionMismatch,
}

/// Leapfrog integrator for Hamiltonian dynamics
pub struct LeapfrogIntegrator<B: GradientBackend> {
    mass_matrix: MassMatrix<B>,
    step_size: f64,
    _phantom: std::marker::PhantomData<B>,
}

impl<B: GradientBackend> LeapfrogIntegrator<B> {
    /// Create a new leapfrog integrator
    ///
    /// # Errors
    ///
    /// Returns [`LeapfrogError::InvalidStepSize`] if step size is not positive and finite.
    pub fn new(mass_matrix: MassMatrix<B>, step_size: f64) -> Result<Self, LeapfrogError> {
        if step_size <= 0.0 || !step_size.is_finite() {
            return Err(LeapfrogError::InvalidStepSize { step_size });
        }

        Ok(Self {
            mass_matrix,
            step_size,
            _phantom: std::marker::PhantomData,
        })
    }

    /// Perform single leapfrog step
    ///
    /// # Errors
    ///
    /// Returns [`LeapfrogError`] if:
    /// - Gradient computation fails
    /// - Numerical instability is detected (NaN/infinite values)
    /// - State dimensions are inconsistent
    pub fn step<P>(
        &self,
        state: &PhaseState<B>,
        gradient_computer: &GradientComputer,
        program: &P,
    ) -> Result<PhaseState<B>, LeapfrogError>
    where
        P: Program<StandardBurnBackend>,
    {
        let half_step = self.step_size / 2.0;
        let half_step_scalar = B::from_f64(half_step);
        let full_step_scalar = B::from_f64(self.step_size);

        // Step 1: p(t + ε/2) = p(t) - (ε/2) × ∇U(θ(t))
        let momentum_half = Self::momentum_half_step(&state.momentum, &state.gradient, &half_step_scalar);

        // Step 2: θ(t + ε) = θ(t) + ε × M⁻¹p(t + ε/2)
        let position_new = Self::position_step(&state.position, &momentum_half, &full_step_scalar, &self.mass_matrix);

        // Step 3: Compute new gradient ∇U(θ(t + ε))
        // Convert position to StandardBurnScalar for gradient computation
        let position_burn: Vec<StandardBurnScalar> = position_new
            .iter()
            .map(|p| {
                let val = B::to_f64(p);
                <StandardBurnBackend as ComputationBackend>::from_f64(val)
            })
            .collect();

        let (log_prob_new_burn, gradient_new_burn) =
            gradient_computer.compute_log_prob_and_gradient(program, &position_burn)?;

        // Convert back to B::Scalar
        let log_prob_new = B::from_f64(<StandardBurnBackend as ComputationBackend>::to_f64(&log_prob_new_burn));
        let gradient_new: Vec<B::Scalar> = gradient_new_burn
            .iter()
            .map(|g| B::from_f64(<StandardBurnBackend as ComputationBackend>::to_f64(g)))
            .collect();

        // Step 4: p(t + ε) = p(t + ε/2) - (ε/2) × ∇U(θ(t + ε))
        let momentum_new = Self::momentum_half_step(&momentum_half, &gradient_new, &half_step_scalar);

        // Validate numerical stability
        Self::validate_state(&position_new, &momentum_new, &log_prob_new)?;

        Ok(PhaseState::new(position_new, momentum_new, log_prob_new, gradient_new))
    }

    /// Perform multiple leapfrog steps
    ///
    /// # Errors
    ///
    /// Returns [`LeapfrogError`] if:
    /// - Number of steps is zero
    /// - Any individual leapfrog step fails
    /// - Gradient computation fails
    /// - Numerical instability is detected
    pub fn integrate<P>(
        &self,
        initial_state: &PhaseState<B>,
        num_steps: usize,
        gradient_computer: &GradientComputer,
        program: &P,
    ) -> Result<PhaseState<B>, LeapfrogError>
    where
        P: Program<StandardBurnBackend> + Clone,
    {
        if num_steps == 0 {
            return Err(LeapfrogError::InvalidSteps { steps: num_steps });
        }

        let mut current_state = initial_state.clone();

        for step in 0..num_steps {
            let next_state = self.step(&current_state, gradient_computer, program).map_err(|e| {
                eprintln!("Leapfrog integration failed at step {step}: {e}");
                e
            })?;
            current_state = next_state;
        }

        Ok(current_state)
    }

    /// Update momentum: `p_new` = `p_old` - (`step_size/2`) × gradient
    fn momentum_half_step(momentum: &[B::Scalar], gradient: &[B::Scalar], half_step: &B::Scalar) -> Vec<B::Scalar> {
        assert_eq!(momentum.len(), gradient.len());

        momentum
            .iter()
            .zip(gradient.iter())
            .map(|(p, g)| B::sub(p, &B::mul(half_step, g)))
            .collect()
    }

    /// Update position: `θ_new` = `θ_old` + `step_size` × M⁻¹p
    fn position_step(
        position: &[B::Scalar],
        momentum: &[B::Scalar],
        step_size: &B::Scalar,
        mass_matrix: &MassMatrix<B>,
    ) -> Vec<B::Scalar> {
        assert_eq!(position.len(), momentum.len());

        // Apply inverse mass matrix to momentum
        let velocity = mass_matrix
            .apply_inverse(momentum)
            .expect("Mass matrix should be valid for leapfrog integration");

        position
            .iter()
            .zip(velocity.iter())
            .map(|(pos, vel)| B::add(pos, &B::mul(step_size, vel)))
            .collect()
    }

    /// Validate numerical stability of state
    fn validate_state(
        position: &[B::Scalar],
        momentum: &[B::Scalar],
        log_prob: &B::Scalar,
    ) -> Result<(), LeapfrogError> {
        // Check for NaN or infinite values
        for pos in position {
            if !B::is_finite(pos) {
                return Err(LeapfrogError::NumericalInstability);
            }
        }

        for mom in momentum {
            if !B::is_finite(mom) {
                return Err(LeapfrogError::NumericalInstability);
            }
        }

        if !B::is_finite(log_prob) {
            return Err(LeapfrogError::NumericalInstability);
        }

        Ok(())
    }

    /// Get current step size
    pub const fn step_size(&self) -> f64 {
        self.step_size
    }

    /// Update step size
    ///
    /// # Errors
    ///
    /// Returns [`LeapfrogError::InvalidStepSize`] if step size is not positive and finite.
    pub fn set_step_size(&mut self, step_size: f64) -> Result<(), LeapfrogError> {
        if step_size <= 0.0 || !step_size.is_finite() {
            return Err(LeapfrogError::InvalidStepSize { step_size });
        }
        self.step_size = step_size;
        Ok(())
    }

    /// Get mass matrix
    pub const fn mass_matrix(&self) -> &MassMatrix<B> {
        &self.mass_matrix
    }
}
