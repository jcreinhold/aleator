use crate::inference::Program;
use crate::inference::autodiff::{GradientComputer, GradientError, StandardBurnBackend, StandardBurnScalar};
use crate::inference::mcmc::hmc::{MassMatrix, PhaseState};
use aleator_core::backend::ComputeBackend;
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
pub struct LeapfrogIntegrator<B: GradientBackend + ComputeBackend> {
    mass_matrix: MassMatrix<B>,
    step_size: f64,
    _phantom: std::marker::PhantomData<B>,
}

impl<B: GradientBackend + ComputeBackend> LeapfrogIntegrator<B> {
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
        backend: &B,
    ) -> Result<PhaseState<B>, LeapfrogError>
    where
        P: Program<StandardBurnBackend>,
    {
        let half_step = self.step_size / 2.0;
        let half_step_scalar = backend.scalar(half_step);
        let full_step_scalar = backend.scalar(self.step_size);

        // Step 1: p(t + ε/2) = p(t) - (ε/2) × ∇U(θ(t))
        let momentum_half = Self::momentum_half_step(&state.momentum, &state.gradient, &half_step_scalar, backend);

        // Step 2: θ(t + ε) = θ(t) + ε × M⁻¹p(t + ε/2)
        let position_new = Self::position_step(
            &state.position,
            &momentum_half,
            &full_step_scalar,
            &self.mass_matrix,
            backend,
        );

        // Step 3: Compute new gradient ∇U(θ(t + ε))
        // Convert position to StandardBurnScalar for gradient computation
        let position_burn: Vec<StandardBurnScalar> = position_new
            .iter()
            .map(|p| {
                let val = p.as_scalar();
                <StandardBurnBackend as ComputeBackend>::scalar(val)
            })
            .collect();

        let (log_prob_new_burn, gradient_new_burn) =
            gradient_computer.compute_log_prob_and_gradient(program, &position_burn)?;

        // Convert back to B::Tensor
        let log_prob_new = backend.scalar(log_prob_new_burn.as_scalar());
        let gradient_new: Vec<B::Tensor> = gradient_new_burn
            .iter()
            .map(|g| backend.scalar(g.as_scalar()))
            .collect();

        // Step 4: p(t + ε) = p(t + ε/2) - (ε/2) × ∇U(θ(t + ε))
        let momentum_new = Self::momentum_half_step(&momentum_half, &gradient_new, &half_step_scalar, backend);

        // Validate numerical stability
        Self::validate_state(&position_new, &momentum_new, &log_prob_new, backend)?;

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
        backend: &B,
    ) -> Result<PhaseState<B>, LeapfrogError>
    where
        P: Program<StandardBurnBackend> + Clone,
    {
        if num_steps == 0 {
            return Err(LeapfrogError::InvalidSteps { steps: num_steps });
        }

        let mut current_state = initial_state.clone();

        for _ in 0..num_steps {
            current_state = self.step(&current_state, gradient_computer, program, backend)?;
        }

        Ok(current_state)
    }

    /// Update momentum: `p_new` = `p_old` - (`step_size/2`) × gradient
    fn momentum_half_step(
        momentum: &[B::Tensor],
        gradient: &[B::Tensor],
        half_step: &B::Tensor,
        backend: &B,
    ) -> Vec<B::Tensor> {
        assert_eq!(momentum.len(), gradient.len());

        momentum
            .iter()
            .zip(gradient.iter())
            .map(|(p, g)| backend.sub(p, &backend.mul(half_step, g)))
            .collect()
    }

    /// Update position: `θ_new` = `θ_old` + `step_size` × M⁻¹p
    fn position_step(
        position: &[B::Tensor],
        momentum: &[B::Tensor],
        step_size: &B::Tensor,
        mass_matrix: &MassMatrix<B>,
        backend: &B,
    ) -> Vec<B::Tensor> {
        assert_eq!(position.len(), momentum.len());

        // Apply inverse mass matrix to momentum
        let velocity = mass_matrix
            .apply_inverse(momentum)
            .expect("Mass matrix should be valid for leapfrog integration");

        position
            .iter()
            .zip(velocity.iter())
            .map(|(pos, vel)| backend.add(pos, &backend.mul(step_size, vel)))
            .collect()
    }

    /// Validate numerical stability of state
    fn validate_state(
        position: &[B::Tensor],
        momentum: &[B::Tensor],
        log_prob: &B::Tensor,
        backend: &B,
    ) -> Result<(), LeapfrogError> {
        // Check for NaN or infinite values
        for pos in position {
            if !backend.is_finite(pos) {
                return Err(LeapfrogError::NumericalInstability);
            }
        }

        for mom in momentum {
            if !backend.is_finite(mom) {
                return Err(LeapfrogError::NumericalInstability);
            }
        }

        if !backend.is_finite(log_prob) {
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
    #![allow(clippy::indexing_slicing)]

    use super::*;
    use aleator_core::backend::ComputeBackend;
    use approx::{assert_abs_diff_eq, assert_relative_eq};

    // Simple unit tests for leapfrog integrator validation and mathematical properties

    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_leapfrog_step_size_validation() {
        use aleator_core::backend::BurnBackend;
        use burn_autodiff::Autodiff;

        type TestBackend = BurnBackend<Autodiff<burn_ndarray::NdArray<f64>>>;
        let mass_matrix = MassMatrix::<TestBackend>::identity(1);

        // Test invalid step sizes
        assert!(matches!(
            LeapfrogIntegrator::new(mass_matrix.clone(), 0.0),
            Err(LeapfrogError::InvalidStepSize { step_size: s }) if s <= f64::EPSILON
        ));

        assert!(matches!(
            LeapfrogIntegrator::new(mass_matrix.clone(), -0.1),
            Err(LeapfrogError::InvalidStepSize { step_size: s }) if (s - (-0.1)) <= f64::EPSILON
        ));

        assert!(matches!(
            LeapfrogIntegrator::new(mass_matrix.clone(), f64::NAN),
            Err(LeapfrogError::InvalidStepSize { .. })
        ));

        assert!(matches!(
            LeapfrogIntegrator::new(mass_matrix, f64::INFINITY),
            Err(LeapfrogError::InvalidStepSize { .. })
        ));
    }

    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_leapfrog_valid_creation() {
        use aleator_core::backend::BurnBackend;
        use burn_autodiff::Autodiff;

        type TestBackend = BurnBackend<Autodiff<burn_ndarray::NdArray<f64>>>;
        let mass_matrix = MassMatrix::<TestBackend>::identity(2);
        let step_size = 0.1;

        let integrator = LeapfrogIntegrator::new(mass_matrix, step_size);
        assert!(integrator.is_ok());

        let integrator = integrator.unwrap();
        assert_relative_eq!(integrator.step_size(), step_size, epsilon = 1e-6);
    }

    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_leapfrog_step_size_update() {
        use aleator_core::backend::BurnBackend;
        use burn_autodiff::Autodiff;

        type TestBackend = BurnBackend<Autodiff<burn_ndarray::NdArray<f64>>>;
        let mass_matrix = MassMatrix::<TestBackend>::identity(1);
        let mut integrator = LeapfrogIntegrator::new(mass_matrix, 0.1).unwrap();

        // Test valid update
        assert!(integrator.set_step_size(0.05).is_ok());
        assert_relative_eq!(integrator.step_size(), 0.05, epsilon = 1e-6);

        // Test invalid updates
        assert!(integrator.set_step_size(0.0).is_err());
        assert!(integrator.set_step_size(-0.1).is_err());
        assert!(integrator.set_step_size(f64::NAN).is_err());
        assert!(integrator.set_step_size(f64::INFINITY).is_err());

        // Step size should remain unchanged after failed update
        assert_relative_eq!(integrator.step_size(), 0.05, epsilon = 1e-6);
    }

    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_phase_state_validation() {
        use aleator_core::backend::BurnBackend;
        use burn_autodiff::Autodiff;

        type TestBackend = BurnBackend<Autodiff<burn_ndarray::NdArray<f64>>>;

        let backend = TestBackend::new();

        // Test that validate_state catches NaN values
        let position = vec![backend.scalar(f64::NAN)];
        let momentum = vec![backend.scalar(1.0)];
        let log_prob = backend.scalar(-1.0);

        let result = LeapfrogIntegrator::<TestBackend>::validate_state(&position, &momentum, &log_prob, &backend);
        assert!(matches!(result, Err(LeapfrogError::NumericalInstability)));

        // Test that validate_state catches infinite values
        let position = vec![backend.scalar(1.0)];
        let momentum = vec![backend.scalar(f64::INFINITY)];
        let log_prob = backend.scalar(-1.0);

        let result = LeapfrogIntegrator::<TestBackend>::validate_state(&position, &momentum, &log_prob, &backend);
        assert!(matches!(result, Err(LeapfrogError::NumericalInstability)));

        // Test that validate_state passes for finite values
        let position = vec![backend.scalar(1.0)];
        let momentum = vec![backend.scalar(0.5)];
        let log_prob = backend.scalar(-1.0);

        let result = LeapfrogIntegrator::<TestBackend>::validate_state(&position, &momentum, &log_prob, &backend);
        assert!(result.is_ok());
    }

    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_mass_matrix_access() {
        use aleator_core::backend::BurnBackend;
        use burn_autodiff::Autodiff;

        type TestBackend = BurnBackend<Autodiff<burn_ndarray::NdArray<f64>>>;
        let mass_matrix = MassMatrix::<TestBackend>::identity(3);
        let integrator = LeapfrogIntegrator::new(mass_matrix, 0.1).unwrap();

        // Test that we can access the mass matrix
        let retrieved_matrix = integrator.mass_matrix();
        // We can't directly compare mass matrices, but we can check the dimension
        // by testing with vectors of different sizes

        let backend = TestBackend::new();
        let test_momentum = vec![backend.scalar(1.0), backend.scalar(2.0), backend.scalar(3.0)];

        // This should work for a 3x3 identity matrix
        assert!(retrieved_matrix.apply_inverse(&test_momentum).is_ok());

        // This should fail for wrong dimension
        let wrong_momentum = vec![backend.scalar(1.0)];
        assert!(retrieved_matrix.apply_inverse(&wrong_momentum).is_err());
    }

    #[test]
    fn test_leapfrog_error_display() {
        // Test error message formatting
        let error = LeapfrogError::InvalidStepSize { step_size: -0.5 };
        let message = format!("{error}");
        assert!(message.contains("Invalid step size"));
        assert!(message.contains("-0.5"));

        let error = LeapfrogError::InvalidSteps { steps: 0 };
        let message = format!("{error}");
        assert!(message.contains("Invalid number of steps"));
        assert!(message.contains('0'));

        let error = LeapfrogError::NumericalInstability;
        let message = format!("{error}");
        assert!(message.contains("Numerical instability"));
    }

    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_momentum_half_step_computation() {
        use aleator_core::backend::BurnBackend;
        use burn_autodiff::Autodiff;

        type TestBackend = BurnBackend<Autodiff<burn_ndarray::NdArray<f64>>>;

        let backend = TestBackend::new();

        // Test the momentum half-step calculation: p_new = p_old - (ε/2) * grad
        let momentum = vec![backend.scalar(1.0), backend.scalar(-0.5)];
        let gradient = vec![backend.scalar(2.0), backend.scalar(-1.0)];
        let half_step = backend.scalar(0.05); // ε/2 = 0.05

        let result = LeapfrogIntegrator::<TestBackend>::momentum_half_step(&momentum, &gradient, &half_step, &backend);

        // Expected: [1.0 - 0.05*2.0, -0.5 - 0.05*(-1.0)] = [0.9, -0.45]
        assert_abs_diff_eq!(result[0].as_scalar(), 0.9, epsilon = 1e-6);
        assert_abs_diff_eq!(result[1].as_scalar(), -0.45, epsilon = 1e-6);
    }

    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_position_step_computation() {
        use aleator_core::backend::BurnBackend;
        use burn_autodiff::Autodiff;

        type TestBackend = BurnBackend<Autodiff<burn_ndarray::NdArray<f64>>>;

        let backend = TestBackend::new();

        // Test the position update: θ_new = θ_old + ε * M^(-1) * p
        let position = vec![backend.scalar(1.0), backend.scalar(0.5)];
        let momentum = vec![backend.scalar(0.4), backend.scalar(-0.8)];
        let step_size = backend.scalar(0.1);
        let mass_matrix = MassMatrix::<TestBackend>::identity(2); // M^(-1) = I

        let result =
            LeapfrogIntegrator::<TestBackend>::position_step(&position, &momentum, &step_size, &mass_matrix, &backend);

        // Expected: [1.0 + 0.1*0.4, 0.5 + 0.1*(-0.8)] = [1.04, 0.42]
        assert_abs_diff_eq!(result[0].as_scalar(), 1.04, epsilon = 1e-6);
        assert_abs_diff_eq!(result[1].as_scalar(), 0.42, epsilon = 1e-6);
    }

    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_position_step_with_diagonal_mass() {
        use aleator_core::backend::BurnBackend;
        use burn_autodiff::Autodiff;

        type TestBackend = BurnBackend<Autodiff<burn_ndarray::NdArray<f64>>>;

        // Test position update with diagonal mass matrix
        let position = vec![TestBackend::from_f64(1.0), TestBackend::from_f64(0.5)];
        let momentum = vec![TestBackend::from_f64(0.4), TestBackend::from_f64(-0.8)];
        let step_size = TestBackend::from_f64(0.1);
        let mass_matrix = MassMatrix::<TestBackend>::diagonal(vec![2.0, 0.5]).unwrap();

        let result = LeapfrogIntegrator::<TestBackend>::position_step(&position, &momentum, &step_size, &mass_matrix);

        // Expected: [1.0 + 0.1*(0.4/2.0), 0.5 + 0.1*(-0.8/0.5)] = [1.02, 0.34]
        assert_abs_diff_eq!(TestBackend::to_f64(&result[0]), 1.02, epsilon = 1e-6);
        assert_abs_diff_eq!(TestBackend::to_f64(&result[1]), 0.34, epsilon = 1e-6);
    }

    /// Test mathematical property: For linear systems, single leapfrog step preserves
    /// certain algebraic relationships that we can verify without full integration
    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_leapfrog_algebraic_properties() {
        use aleator_core::backend::BurnBackend;
        use burn_autodiff::Autodiff;

        type TestBackend = BurnBackend<Autodiff<burn_ndarray::NdArray<f64>>>;

        // Test that momentum updates are linear in gradient
        let momentum = vec![TestBackend::from_f64(0.5)];
        let gradient1 = vec![TestBackend::from_f64(2.0)];
        let gradient2 = vec![TestBackend::from_f64(4.0)]; // 2x gradient1
        let half_step = TestBackend::from_f64(0.1);

        let result1 = LeapfrogIntegrator::<TestBackend>::momentum_half_step(&momentum, &gradient1, &half_step);
        let result2 = LeapfrogIntegrator::<TestBackend>::momentum_half_step(&momentum, &gradient2, &half_step);

        // The change in momentum should be linear in gradient
        let change1 = TestBackend::to_f64(&TestBackend::sub(&result1[0], &momentum[0]));
        let change2 = TestBackend::to_f64(&TestBackend::sub(&result2[0], &momentum[0]));

        assert_abs_diff_eq!(change2, 2.0 * change1, epsilon = 1e-6);
    }

    /// Test that the integrator correctly handles dimension consistency
    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_dimension_consistency() {
        use aleator_core::backend::BurnBackend;
        use burn_autodiff::Autodiff;

        type TestBackend = BurnBackend<Autodiff<burn_ndarray::NdArray<f64>>>;

        // Test various dimensions
        for dim in 1..=5 {
            let mass_matrix = MassMatrix::<TestBackend>::identity(dim);
            let position: Vec<_> = (0..dim).map(|i| TestBackend::from_f64(i as f64)).collect();
            let momentum: Vec<_> = (0..dim).map(|i| TestBackend::from_f64((i as f64) * 0.5)).collect();
            let gradient: Vec<_> = (0..dim).map(|i| TestBackend::from_f64((i as f64) * 2.0)).collect();
            let step_size = TestBackend::from_f64(0.1);

            // Test momentum half-step
            let mom_result = LeapfrogIntegrator::<TestBackend>::momentum_half_step(&momentum, &gradient, &step_size);
            assert_eq!(mom_result.len(), dim);

            // Test position step
            let pos_result =
                LeapfrogIntegrator::<TestBackend>::position_step(&position, &momentum, &step_size, &mass_matrix);
            assert_eq!(pos_result.len(), dim);
        }
    }
}
