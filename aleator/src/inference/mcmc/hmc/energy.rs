use crate::inference::mcmc::hmc::{MassMatrix, PhaseState};
use aleator_core::backend::ComputeBackend;
use aleator_core::backend::burn::GradientBackend;

/// Energy conservation diagnostics
pub struct EnergyDiagnostics<B: GradientBackend> {
    initial_hamiltonian: B::Tensor,
    final_hamiltonian: B::Tensor,
    energy_error: B::Tensor,
    relative_error: B::Tensor,
}

impl<B: GradientBackend + ComputeBackend> EnergyDiagnostics<B> {
    /// Create energy diagnostics comparing initial and final states
    ///
    /// # Panics
    ///
    /// Panics if mass matrix operations fail. This should only happen with invalid mass matrices.
    pub fn new(
        initial_state: &PhaseState<B>,
        final_state: &PhaseState<B>,
        mass_matrix: &MassMatrix<B>,
        backend: &B,
    ) -> Self {
        let mass_inv = mass_matrix
            .inverse_diagonal()
            .expect("Mass matrix should be valid for energy calculations");

        let initial_hamiltonian = initial_state.hamiltonian(&mass_inv);
        let final_hamiltonian = final_state.hamiltonian(&mass_inv);

        let energy_error = backend.sub(&final_hamiltonian, &initial_hamiltonian);
        let relative_error = backend.div(&backend.abs(&energy_error), &backend.abs(&initial_hamiltonian));

        Self {
            initial_hamiltonian,
            final_hamiltonian,
            energy_error,
            relative_error,
        }
    }

    /// Get the initial energy (Hamiltonian)
    pub const fn initial_energy(&self) -> &B::Tensor {
        &self.initial_hamiltonian
    }

    /// Get the final energy (Hamiltonian)
    pub const fn final_energy(&self) -> &B::Tensor {
        &self.final_hamiltonian
    }

    /// Get the absolute energy error (final - initial)
    pub const fn energy_error(&self) -> &B::Tensor {
        &self.energy_error
    }

    /// Get the relative energy error (|error| / |initial|)
    pub const fn relative_error(&self) -> &B::Tensor {
        &self.relative_error
    }

    /// Check if energy is conserved within the given tolerance
    pub fn is_energy_conserved(&self, tolerance: f64, backend: &B) -> bool {
        backend.abs(&self.relative_error).as_scalar() < tolerance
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
    fn test_energy_conservation_perfect() {
        let backend = TestBackend::new();
        let mass_matrix = MassMatrix::identity(1);

        // Same state - perfect energy conservation
        let state = PhaseState::<TestBackend>::new(
            vec![backend.scalar(1.0)],
            vec![backend.scalar(0.5)],
            backend.scalar(-0.5),
            vec![backend.scalar(1.0)],
        );

        let diagnostics = EnergyDiagnostics::new(&state, &state, &mass_matrix, &backend);

        assert_relative_eq!(diagnostics.energy_error().as_scalar(), 0.0, epsilon = 1e-10);
        assert_relative_eq!(diagnostics.relative_error().as_scalar(), 0.0, epsilon = 1e-10);
        assert!(diagnostics.is_energy_conserved(1e-10, &backend));
    }

    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_energy_conservation_with_error() {
        let backend = TestBackend::new();
        let mass_matrix = MassMatrix::identity(1);

        let initial_state = PhaseState::<TestBackend>::new(
            vec![backend.scalar(1.0)],
            vec![backend.scalar(2.0)],
            backend.scalar(-0.5), // U = 0.5
            vec![backend.scalar(1.0)],
        );
        // Initial H = U + K = 0.5 + 0.5*2^2 = 0.5 + 2 = 2.5

        let final_state = PhaseState::<TestBackend>::new(
            vec![backend.scalar(0.9)],
            vec![backend.scalar(2.1)],
            backend.scalar(-0.405), // U = 0.405 (0.9^2/2)
            vec![backend.scalar(0.9)],
        );
        // Final H = U + K = 0.405 + 0.5*2.1^2 = 0.405 + 2.205 = 2.61

        let diagnostics = EnergyDiagnostics::new(&initial_state, &final_state, &mass_matrix, &backend);

        // Error = 2.61 - 2.5 = 0.11
        assert_relative_eq!(diagnostics.energy_error().as_scalar(), 0.11, epsilon = 1e-2);

        // Relative error = 0.11 / 2.5 = 0.044
        assert_relative_eq!(diagnostics.relative_error().as_scalar(), 0.044, epsilon = 1e-2);

        assert!(!diagnostics.is_energy_conserved(1e-2, &backend));
        assert!(diagnostics.is_energy_conserved(0.1, &backend));
    }

    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_energy_diagnostics_with_diagonal_mass() {
        let backend = TestBackend::new();
        let mass_matrix = MassMatrix::diagonal(vec![2.0, 4.0]).unwrap();

        let initial_state = PhaseState::<TestBackend>::new(
            vec![backend.scalar(1.0), backend.scalar(0.5)],
            vec![backend.scalar(2.0), backend.scalar(4.0)],
            backend.scalar(-0.625), // U = 0.625
            vec![backend.scalar(1.0), backend.scalar(0.5)],
        );
        // K = 0.5*(2^2/2 + 4^2/4) = 0.5*(2 + 4) = 3
        // H = 0.625 + 3 = 3.625

        let final_state = initial_state.clone();

        let diagnostics = EnergyDiagnostics::new(&initial_state, &final_state, &mass_matrix, &backend);

        assert_relative_eq!(diagnostics.initial_energy().as_scalar(), 3.625, epsilon = 1e-10);
        assert_relative_eq!(diagnostics.final_energy().as_scalar(), 3.625, epsilon = 1e-10);
        assert!(diagnostics.is_energy_conserved(1e-10, &backend));
    }
}
