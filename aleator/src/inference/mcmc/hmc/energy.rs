use crate::inference::mcmc::hmc::{MassMatrix, PhaseState};
use aleator_core::backend::TensorBackend;
use aleator_core::backend::burn::GradientBackend;

/// Energy conservation diagnostics
pub struct EnergyDiagnostics<B: GradientBackend> {
    initial_hamiltonian: B::Scalar,
    final_hamiltonian: B::Scalar,
    energy_error: B::Scalar,
    relative_error: B::Scalar,
}

impl<B: GradientBackend + TensorBackend> EnergyDiagnostics<B> {
    /// Create energy diagnostics comparing initial and final states
    ///
    /// # Panics
    ///
    /// Panics if mass matrix operations fail. This should only happen with invalid mass matrices.
    pub fn new(initial_state: &PhaseState<B>, final_state: &PhaseState<B>, mass_matrix: &MassMatrix<B>) -> Self {
        let mass_inv = mass_matrix
            .inverse_diagonal()
            .expect("Mass matrix should be valid for energy calculations");

        let initial_hamiltonian = initial_state.hamiltonian(&mass_inv);
        let final_hamiltonian = final_state.hamiltonian(&mass_inv);

        let energy_error = B::sub(&final_hamiltonian, &initial_hamiltonian);
        let relative_error = B::div(&B::abs(&energy_error), &B::abs(&initial_hamiltonian));

        Self {
            initial_hamiltonian,
            final_hamiltonian,
            energy_error,
            relative_error,
        }
    }

    /// Get the initial energy (Hamiltonian)
    pub const fn initial_energy(&self) -> &B::Scalar {
        &self.initial_hamiltonian
    }

    /// Get the final energy (Hamiltonian)
    pub const fn final_energy(&self) -> &B::Scalar {
        &self.final_hamiltonian
    }

    /// Get the absolute energy error (final - initial)
    pub const fn energy_error(&self) -> &B::Scalar {
        &self.energy_error
    }

    /// Get the relative energy error (|error| / |initial|)
    pub const fn relative_error(&self) -> &B::Scalar {
        &self.relative_error
    }

    /// Check if energy is conserved within the given tolerance
    pub fn is_energy_conserved(&self, tolerance: f64) -> bool {
        B::to_f64(&B::abs(&self.relative_error)) < tolerance
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
    fn test_energy_conservation_perfect() {
        let mass_matrix = MassMatrix::identity(1);

        // Same state - perfect energy conservation
        let state = PhaseState::<TestBackend>::new(
            vec![TestBackend::from_f64(1.0)],
            vec![TestBackend::from_f64(0.5)],
            TestBackend::from_f64(-0.5),
            vec![TestBackend::from_f64(1.0)],
        );

        let diagnostics = EnergyDiagnostics::new(&state, &state, &mass_matrix);

        assert_relative_eq!(TestBackend::to_f64(diagnostics.energy_error()), 0.0, epsilon = 1e-10);
        assert_relative_eq!(TestBackend::to_f64(diagnostics.relative_error()), 0.0, epsilon = 1e-10);
        assert!(diagnostics.is_energy_conserved(1e-10));
    }

    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_energy_conservation_with_error() {
        let mass_matrix = MassMatrix::identity(1);

        let initial_state = PhaseState::<TestBackend>::new(
            vec![TestBackend::from_f64(1.0)],
            vec![TestBackend::from_f64(2.0)],
            TestBackend::from_f64(-0.5), // U = 0.5
            vec![TestBackend::from_f64(1.0)],
        );
        // Initial H = U + K = 0.5 + 0.5*2^2 = 0.5 + 2 = 2.5

        let final_state = PhaseState::<TestBackend>::new(
            vec![TestBackend::from_f64(0.9)],
            vec![TestBackend::from_f64(2.1)],
            TestBackend::from_f64(-0.405), // U = 0.405 (0.9^2/2)
            vec![TestBackend::from_f64(0.9)],
        );
        // Final H = U + K = 0.405 + 0.5*2.1^2 = 0.405 + 2.205 = 2.61

        let diagnostics = EnergyDiagnostics::new(&initial_state, &final_state, &mass_matrix);

        // Error = 2.61 - 2.5 = 0.11
        assert_relative_eq!(TestBackend::to_f64(diagnostics.energy_error()), 0.11, epsilon = 1e-2);

        // Relative error = 0.11 / 2.5 = 0.044
        assert_relative_eq!(TestBackend::to_f64(diagnostics.relative_error()), 0.044, epsilon = 1e-2);

        assert!(!diagnostics.is_energy_conserved(1e-2));
        assert!(diagnostics.is_energy_conserved(0.1));
    }

    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_energy_diagnostics_with_diagonal_mass() {
        let mass_matrix = MassMatrix::diagonal(vec![2.0, 4.0]).unwrap();

        let initial_state = PhaseState::<TestBackend>::new(
            vec![TestBackend::from_f64(1.0), TestBackend::from_f64(0.5)],
            vec![TestBackend::from_f64(2.0), TestBackend::from_f64(4.0)],
            TestBackend::from_f64(-0.625), // U = 0.625
            vec![TestBackend::from_f64(1.0), TestBackend::from_f64(0.5)],
        );
        // K = 0.5*(2^2/2 + 4^2/4) = 0.5*(2 + 4) = 3
        // H = 0.625 + 3 = 3.625

        let final_state = initial_state.clone();

        let diagnostics = EnergyDiagnostics::new(&initial_state, &final_state, &mass_matrix);

        assert_relative_eq!(
            TestBackend::to_f64(diagnostics.initial_energy()),
            3.625,
            epsilon = 1e-10
        );
        assert_relative_eq!(TestBackend::to_f64(diagnostics.final_energy()), 3.625, epsilon = 1e-10);
        assert!(diagnostics.is_energy_conserved(1e-10));
    }
}
