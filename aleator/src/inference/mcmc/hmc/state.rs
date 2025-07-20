use aleator_core::backend::ComputeBackend;
use aleator_core::backend::burn::GradientBackend;
use std::fmt::Debug;

/// State in phase space (position, momentum)
#[derive(Debug)]
pub struct PhaseState<B: GradientBackend> {
    /// Position coordinates in parameter space
    pub position: Vec<B::Tensor>,
    /// Momentum coordinates in phase space
    pub momentum: Vec<B::Tensor>,
    /// Log probability at current position
    pub log_prob: B::Tensor,
    /// Gradient of log probability at current position
    pub gradient: Vec<B::Tensor>,
}

impl<B: GradientBackend> PhaseState<B> {
    /// Create a new phase state
    ///
    /// # Panics
    ///
    /// Panics if position, momentum, and gradient vectors have different lengths.
    pub fn new(
        position: Vec<B::Scalar>,
        momentum: Vec<B::Scalar>,
        log_prob: B::Scalar,
        gradient: Vec<B::Scalar>,
    ) -> Self {
        assert_eq!(position.len(), momentum.len());
        assert_eq!(position.len(), gradient.len());

        Self {
            position,
            momentum,
            log_prob,
            gradient,
        }
    }

    /// Get the dimensionality of the phase space
    pub const fn dimensionality(&self) -> usize {
        self.position.len()
    }

    /// Compute kinetic energy: K = ½pᵀM⁻¹p
    ///
    /// # Panics
    ///
    /// Panics if the mass matrix inverse dimension doesn't match the momentum dimension.
    pub fn kinetic_energy(&self, mass_matrix_inv: &[B::Scalar]) -> B::Scalar {
        let mut energy = B::from_f64(0.0);
        for (i, p_i) in self.momentum.iter().enumerate() {
            let contribution = B::mul(p_i, p_i);
            let weighted = B::mul(
                &contribution,
                mass_matrix_inv
                    .get(i)
                    .expect("Mass matrix dimension should match position dimension"),
            );
            energy = B::add(&energy, &weighted);
        }
        B::mul(&energy, &B::from_f64(0.5))
    }

    /// Compute potential energy: U = -log π(θ)
    pub fn potential_energy(&self) -> B::Scalar {
        B::neg(&self.log_prob)
    }

    /// Compute total Hamiltonian: H = U + K
    pub fn hamiltonian(&self, mass_matrix_inv: &[B::Scalar]) -> B::Scalar {
        B::add(&self.potential_energy(), &self.kinetic_energy(mass_matrix_inv))
    }
}

impl<B: GradientBackend> Clone for PhaseState<B>
where
    B::Scalar: Clone,
{
    fn clone(&self) -> Self {
        Self {
            position: self.position.clone(),
            momentum: self.momentum.clone(),
            log_prob: self.log_prob.clone(),
            gradient: self.gradient.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aleator_core::backend::{BurnBackend, ComputeBackend};
    use approx::assert_relative_eq;

    #[cfg(feature = "burn-backend")]
    use burn_autodiff::Autodiff;
    #[cfg(feature = "burn-backend")]
    use burn_ndarray::NdArray;

    #[cfg(feature = "burn-backend")]
    type TestBackend = BurnBackend<Autodiff<NdArray>>;

    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_phase_state_creation() {
        let position = vec![TestBackend::from_f64(1.0), TestBackend::from_f64(-0.5)];
        let momentum = vec![TestBackend::from_f64(0.3), TestBackend::from_f64(-0.7)];
        let log_prob = TestBackend::from_f64(-2.5);
        let gradient = vec![TestBackend::from_f64(0.2), TestBackend::from_f64(-0.4)];

        let state = PhaseState::<TestBackend>::new(position, momentum, log_prob, gradient);

        assert_eq!(state.dimensionality(), 2);
        assert_eq!(state.position.len(), 2);
        assert_eq!(state.momentum.len(), 2);
        assert_eq!(state.gradient.len(), 2);
    }

    #[test]
    #[cfg(feature = "burn-backend")]
    #[should_panic(expected = "assertion `left == right` failed")]
    fn test_phase_state_dimension_mismatch() {
        let position = vec![TestBackend::from_f64(1.0)];
        let momentum = vec![TestBackend::from_f64(0.3), TestBackend::from_f64(-0.7)];
        let log_prob = TestBackend::from_f64(-2.5);
        let gradient = vec![TestBackend::from_f64(0.2)];

        // This should panic due to dimension mismatch
        let _state = PhaseState::<TestBackend>::new(position, momentum, log_prob, gradient);
    }

    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_kinetic_energy() {
        let position = vec![TestBackend::from_f64(1.0)];
        let momentum = vec![TestBackend::from_f64(2.0)];
        let log_prob = TestBackend::from_f64(-0.5);
        let gradient = vec![TestBackend::from_f64(1.0)];

        let state = PhaseState::<TestBackend>::new(position, momentum, log_prob, gradient);

        // With identity mass matrix (M⁻¹ = I), K = ½p²
        let mass_inv = vec![TestBackend::from_f64(1.0)];
        let kinetic = state.kinetic_energy(&mass_inv);

        // K = ½ × 2² = 2.0
        assert_relative_eq!(TestBackend::to_f64(&kinetic), 2.0, epsilon = 1e-10);
    }

    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_potential_energy() {
        let position = vec![TestBackend::from_f64(1.0)];
        let momentum = vec![TestBackend::from_f64(0.0)];
        let log_prob = TestBackend::from_f64(-0.5);
        let gradient = vec![TestBackend::from_f64(1.0)];

        let state = PhaseState::<TestBackend>::new(position, momentum, log_prob, gradient);

        let potential = state.potential_energy();

        // U = -log π(θ) = -(-0.5) = 0.5
        assert_relative_eq!(TestBackend::to_f64(&potential), 0.5, epsilon = 1e-10);
    }

    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_hamiltonian() {
        let position = vec![TestBackend::from_f64(1.0)];
        let momentum = vec![TestBackend::from_f64(2.0)];
        let log_prob = TestBackend::from_f64(-0.5);
        let gradient = vec![TestBackend::from_f64(1.0)];

        let state = PhaseState::<TestBackend>::new(position, momentum, log_prob, gradient);

        let mass_inv = vec![TestBackend::from_f64(1.0)];
        let hamiltonian = state.hamiltonian(&mass_inv);

        // H = U + K = 0.5 + 2.0 = 2.5
        assert_relative_eq!(TestBackend::to_f64(&hamiltonian), 2.5, epsilon = 1e-10);
    }

    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_kinetic_energy_with_diagonal_mass() {
        let position = vec![TestBackend::from_f64(1.0), TestBackend::from_f64(0.0)];
        let momentum = vec![TestBackend::from_f64(2.0), TestBackend::from_f64(3.0)];
        let log_prob = TestBackend::from_f64(0.0);
        let gradient = vec![TestBackend::from_f64(0.0), TestBackend::from_f64(0.0)];

        let state = PhaseState::<TestBackend>::new(position, momentum, log_prob, gradient);

        // Diagonal mass matrix: M = diag(2, 4), so M⁻¹ = diag(0.5, 0.25)
        let mass_inv = vec![TestBackend::from_f64(0.5), TestBackend::from_f64(0.25)];
        let kinetic = state.kinetic_energy(&mass_inv);

        // K = ½(p₁²/m₁ + p₂²/m₂) = ½(4×0.5 + 9×0.25) = ½(2 + 2.25) = 2.125
        assert_relative_eq!(TestBackend::to_f64(&kinetic), 2.125, epsilon = 1e-10);
    }
}
