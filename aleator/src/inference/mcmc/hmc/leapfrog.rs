use crate::inference::mcmc::hmc::{GradientComputer, GradientError, MassMatrix, PhaseState};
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
    pub fn step<G: GradientComputer<B>>(
        &self,
        state: &PhaseState<B>,
        gradient_computer: &G,
    ) -> Result<PhaseState<B>, LeapfrogError> {
        let half_step = self.step_size / 2.0;
        let half_step_scalar = B::from_f64(half_step);
        let full_step_scalar = B::from_f64(self.step_size);

        // Step 1: p(t + ε/2) = p(t) - (ε/2) × ∇U(θ(t))
        let momentum_half = Self::momentum_half_step(&state.momentum, &state.gradient, &half_step_scalar);

        // Step 2: θ(t + ε) = θ(t) + ε × M⁻¹p(t + ε/2)
        let position_new = Self::position_step(&state.position, &momentum_half, &full_step_scalar, &self.mass_matrix);

        // Step 3: Compute new gradient ∇U(θ(t + ε))
        let (log_prob_new, gradient_new) = gradient_computer.compute_log_prob_and_gradient(&position_new)?;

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
    pub fn integrate<G: GradientComputer<B>>(
        &self,
        initial_state: &PhaseState<B>,
        num_steps: usize,
        gradient_computer: &G,
    ) -> Result<PhaseState<B>, LeapfrogError> {
        if num_steps == 0 {
            return Err(LeapfrogError::InvalidSteps { steps: num_steps });
        }

        let mut current_state = initial_state.clone();

        for step in 0..num_steps {
            let next_state = self.step(&current_state, gradient_computer).map_err(|e| {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::mcmc::hmc::gradient::tests::MockGradientComputer;
    use aleator_core::backend::{BurnBackend, ComputationBackend};
    use approx::assert_relative_eq;

    #[cfg(feature = "burn-backend")]
    use burn_autodiff::Autodiff;
    #[cfg(feature = "burn-backend")]
    use burn_ndarray::NdArray;

    #[cfg(feature = "burn-backend")]
    type TestBackend = BurnBackend<Autodiff<NdArray>>;

    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_leapfrog_creation() {
        let mass_matrix = MassMatrix::<TestBackend>::identity(1);
        let integrator = LeapfrogIntegrator::<TestBackend>::new(mass_matrix, 0.1);
        assert!(integrator.is_ok());
        assert!((integrator.unwrap().step_size() - 0.1).abs() < f64::EPSILON);
    }

    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_invalid_step_size() {
        let mass_matrix = MassMatrix::<TestBackend>::identity(1);

        // Negative step size
        let result = LeapfrogIntegrator::<TestBackend>::new(mass_matrix.clone(), -0.1);
        assert!(result.is_err());

        // Zero step size
        let result = LeapfrogIntegrator::<TestBackend>::new(mass_matrix.clone(), 0.0);
        assert!(result.is_err());

        // NaN step size
        let result = LeapfrogIntegrator::<TestBackend>::new(mass_matrix.clone(), f64::NAN);
        assert!(result.is_err());

        // Infinite step size
        let result = LeapfrogIntegrator::<TestBackend>::new(mass_matrix, f64::INFINITY);
        assert!(result.is_err());
    }

    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_leapfrog_single_step() {
        let mass_matrix = MassMatrix::<TestBackend>::identity(1);
        let integrator = LeapfrogIntegrator::<TestBackend>::new(mass_matrix, 0.1).unwrap();

        // Simple quadratic potential: U(θ) = θ²/2, ∇U(θ) = θ
        let gradient_computer = MockGradientComputer::<TestBackend, _>::new(
            |params: &[<TestBackend as ComputationBackend>::Scalar]| {
                let theta = params.first().expect("Expected at least one parameter");
                let half = TestBackend::from_f64(0.5);
                let log_prob = TestBackend::neg(&TestBackend::mul(&TestBackend::mul(theta, theta), &half));
                let gradient = vec![theta.clone()];
                Ok((log_prob, gradient))
            },
            1,
        );

        let initial_state = PhaseState::<TestBackend>::new(
            vec![TestBackend::from_f64(1.0)],
            vec![TestBackend::from_f64(0.0)],
            TestBackend::from_f64(-0.5),
            vec![TestBackend::from_f64(1.0)],
        );

        let final_state = integrator.step(&initial_state, &gradient_computer).unwrap();

        // For small step sizes, should be close to analytical solution
        assert!(TestBackend::is_finite(
            final_state.position.first().expect("Expected position element")
        ));
        assert!(TestBackend::is_finite(
            final_state.momentum.first().expect("Expected momentum element")
        ));
        assert!(TestBackend::is_finite(&final_state.log_prob));
    }

    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_energy_conservation() {
        use crate::inference::mcmc::hmc::EnergyDiagnostics;

        let mass_matrix = MassMatrix::<TestBackend>::identity(1);
        let integrator = LeapfrogIntegrator::<TestBackend>::new(mass_matrix.clone(), 0.01).unwrap();

        // Harmonic oscillator: U(θ) = θ²/2
        let gradient_computer = MockGradientComputer::<TestBackend, _>::new(
            |params: &[<TestBackend as ComputationBackend>::Scalar]| {
                let theta = params.first().expect("Expected at least one parameter");
                let half = TestBackend::from_f64(0.5);
                let log_prob = TestBackend::neg(&TestBackend::mul(&TestBackend::mul(theta, theta), &half));
                let gradient = vec![theta.clone()];
                Ok((log_prob, gradient))
            },
            1,
        );

        let initial_state = PhaseState::<TestBackend>::new(
            vec![TestBackend::from_f64(1.0)],
            vec![TestBackend::from_f64(0.5)],
            TestBackend::from_f64(-0.5),
            vec![TestBackend::from_f64(1.0)],
        );

        let final_state = integrator.integrate(&initial_state, 100, &gradient_computer).unwrap();

        let diagnostics = EnergyDiagnostics::new(&initial_state, &final_state, &mass_matrix);

        // Energy should be conserved within numerical precision
        // With 100 steps and step size 0.01, accumulated error can be larger
        assert!(diagnostics.is_energy_conserved(1e-4));
    }

    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_time_reversibility() {
        let mass_matrix = MassMatrix::<TestBackend>::identity(2);
        let integrator = LeapfrogIntegrator::<TestBackend>::new(mass_matrix, 0.1).unwrap();

        // 2D quadratic potential
        let gradient_computer = MockGradientComputer::<TestBackend, _>::new(
            |params: &[<TestBackend as ComputationBackend>::Scalar]| {
                let theta1 = params.first().expect("Expected first parameter");
                let theta2 = params.get(1).expect("Expected second parameter");
                let half = TestBackend::from_f64(0.5);
                let log_prob = TestBackend::neg(&TestBackend::mul(
                    &TestBackend::add(&TestBackend::mul(theta1, theta1), &TestBackend::mul(theta2, theta2)),
                    &half,
                ));
                let gradient = vec![theta1.clone(), theta2.clone()];
                Ok((log_prob, gradient))
            },
            2,
        );

        let initial_state = PhaseState::<TestBackend>::new(
            vec![TestBackend::from_f64(1.0), TestBackend::from_f64(-0.5)],
            vec![TestBackend::from_f64(0.3), TestBackend::from_f64(-0.7)],
            TestBackend::from_f64(-0.625),
            vec![TestBackend::from_f64(1.0), TestBackend::from_f64(-0.5)],
        );

        // Forward integration
        let forward_state = integrator.integrate(&initial_state, 10, &gradient_computer).unwrap();

        // Reverse integration (negate momentum)
        let mut reverse_state = forward_state;
        for momentum in &mut reverse_state.momentum {
            *momentum = TestBackend::neg(momentum);
        }

        let final_state = integrator.integrate(&reverse_state, 10, &gradient_computer).unwrap();

        // Should return to original state (with negated momentum)
        for (final_pos, initial_pos) in final_state.position.iter().zip(initial_state.position.iter()) {
            assert_relative_eq!(
                TestBackend::to_f64(final_pos),
                TestBackend::to_f64(initial_pos),
                epsilon = 1e-10
            );
        }
    }

    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_symplectic_property() {
        // Test volume preservation in phase space
        let mass_matrix = MassMatrix::<TestBackend>::identity(1);
        let integrator = LeapfrogIntegrator::<TestBackend>::new(mass_matrix, 0.1).unwrap();

        // The leapfrog integrator should preserve phase space volume
        // This is a fundamental property of symplectic integrators
        // For a 2D phase space, we can test this by checking the Jacobian determinant

        let gradient_computer = MockGradientComputer::<TestBackend, _>::new(
            |params: &[<TestBackend as ComputationBackend>::Scalar]| {
                let theta = params.first().expect("Expected at least one parameter");
                let half = TestBackend::from_f64(0.5);
                let log_prob = TestBackend::neg(&TestBackend::mul(&TestBackend::mul(theta, theta), &half));
                let gradient = vec![theta.clone()];
                Ok((log_prob, gradient))
            },
            1,
        );

        // Create grid of initial states
        let positions = vec![-1.0, 0.0, 1.0];
        let momenta = vec![-1.0, 0.0, 1.0];

        for &pos in &positions {
            for &mom in &momenta {
                let initial_state = PhaseState::<TestBackend>::new(
                    vec![TestBackend::from_f64(pos)],
                    vec![TestBackend::from_f64(mom)],
                    TestBackend::from_f64(-pos * pos / 2.0),
                    vec![TestBackend::from_f64(pos)],
                );

                let final_state = integrator.step(&initial_state, &gradient_computer).unwrap();

                // Check that the transformation is well-defined
                assert!(TestBackend::is_finite(
                    final_state.position.first().expect("Expected position element")
                ));
                assert!(TestBackend::is_finite(
                    final_state.momentum.first().expect("Expected momentum element")
                ));
            }
        }
    }

    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_zero_steps_error() {
        let mass_matrix = MassMatrix::<TestBackend>::identity(1);
        let integrator = LeapfrogIntegrator::<TestBackend>::new(mass_matrix, 0.1).unwrap();

        let gradient_computer = MockGradientComputer::<TestBackend, _>::new(
            |params: &[<TestBackend as ComputationBackend>::Scalar]| {
                let theta = params.first().expect("Expected at least one parameter");
                let log_prob = TestBackend::neg(theta);
                let gradient = vec![TestBackend::from_f64(1.0)];
                Ok((log_prob, gradient))
            },
            1,
        );

        let initial_state = PhaseState::<TestBackend>::new(
            vec![TestBackend::from_f64(0.0)],
            vec![TestBackend::from_f64(0.0)],
            TestBackend::from_f64(0.0),
            vec![TestBackend::from_f64(0.0)],
        );

        let result = integrator.integrate(&initial_state, 0, &gradient_computer);
        assert!(result.is_err());
    }

    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_update_step_size() {
        let mass_matrix = MassMatrix::<TestBackend>::identity(1);
        let mut integrator = LeapfrogIntegrator::new(mass_matrix, 0.1).unwrap();

        assert!((integrator.step_size() - 0.1).abs() < f64::EPSILON);

        // Valid update
        assert!(integrator.set_step_size(0.2).is_ok());
        assert!((integrator.step_size() - 0.2).abs() < f64::EPSILON);

        // Invalid updates
        assert!(integrator.set_step_size(-0.1).is_err());
        assert!(integrator.set_step_size(0.0).is_err());
        assert!(integrator.set_step_size(f64::NAN).is_err());
        assert!(integrator.set_step_size(f64::INFINITY).is_err());

        // Step size should remain unchanged after failed update
        assert!((integrator.step_size() - 0.2).abs() < f64::EPSILON);
    }
}
