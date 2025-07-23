//! Phase space state for HMC.
//!
//! This module defines the state representation for Hamiltonian dynamics,
//! including position, momentum, and associated energies.

use aleator_core::backend::ComputeBackend;
use aleator_core::backend::float_type::AleatorFloat;

/// Phase space state for HMC.
///
/// Represents a point in the extended phase space (q, p) along with
/// the log probability and gradient at position q.
#[derive(Clone, Debug)]
pub struct PhaseState<B: ComputeBackend> {
    /// Position vector (parameters).
    pub position: Vec<B::Tensor>,
    /// Momentum vector.
    pub momentum: Vec<B::Tensor>,
    /// Log probability at current position.
    pub log_prob: B::Tensor,
    /// Gradient of log probability at current position.
    pub gradient: Vec<B::Tensor>,
}

impl<B: ComputeBackend> PhaseState<B> {
    /// Create a new phase state.
    ///
    /// # Panics
    ///
    /// Panics if position/momentum dimensions don't match or position/gradient dimensions don't match.
    pub fn new(
        position: Vec<B::Tensor>,
        momentum: Vec<B::Tensor>,
        log_prob: B::Tensor,
        gradient: Vec<B::Tensor>,
    ) -> Self {
        assert_eq!(
            position.len(),
            momentum.len(),
            "Position and momentum dimensions must match"
        );
        assert_eq!(
            position.len(),
            gradient.len(),
            "Position and gradient dimensions must match"
        );

        Self {
            position,
            momentum,
            log_prob,
            gradient,
        }
    }

    /// Get the dimensionality of the state.
    pub const fn dimension(&self) -> usize {
        self.position.len()
    }

    /// Compute the kinetic energy K(p) = (1/2) p^T M^(-1) p.
    ///
    /// For identity mass matrix, this simplifies to (1/2) ||p||^2.
    pub fn kinetic_energy(&self, backend: &B) -> B::Tensor
    where
        B::Scalar: AleatorFloat,
    {
        // For identity mass matrix: K = 0.5 * sum(p_i^2)
        let mut sum = backend.scalar(B::Scalar::zero());

        for p in &self.momentum {
            let p_squared = backend.mul(p, p);
            sum = backend.add(&sum, &p_squared);
        }

        let half = backend.scalar(B::Scalar::from_f64(0.5));
        backend.mul(&half, &sum)
    }

    /// Compute the potential energy U(q) = -log π(q).
    pub fn potential_energy(&self, backend: &B) -> B::Tensor {
        backend.neg(&self.log_prob)
    }

    /// Compute the total Hamiltonian H(q, p) = U(q) + K(p).
    pub fn hamiltonian(&self, backend: &B) -> B::Tensor
    where
        B::Scalar: AleatorFloat,
    {
        let kinetic = self.kinetic_energy(backend);
        let potential = self.potential_energy(backend);
        backend.add(&potential, &kinetic)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aleator_core::backend::TensorOps;
    use aleator_core::backend::burn::BurnBackend;
    use burn::backend::{Autodiff, NdArray};

    type TestBackend = BurnBackend<Autodiff<NdArray<f64>>>;

    #[test]
    fn test_phase_state_creation() {
        let backend = TestBackend::new();

        let position = vec![backend.scalar(1.0), backend.scalar(2.0)];
        let momentum = vec![backend.scalar(0.5), backend.scalar(-0.5)];
        let log_prob = backend.scalar(-1.0);
        let gradient = vec![backend.scalar(0.1), backend.scalar(-0.2)];

        let state = PhaseState::<TestBackend>::new(position, momentum, log_prob, gradient);

        assert_eq!(state.dimension(), 2);
        assert_eq!(state.position.len(), 2);
        assert_eq!(state.momentum.len(), 2);
    }

    #[test]
    fn test_energy_computations() {
        let backend = TestBackend::new();

        // Create a simple state
        let position = vec![backend.scalar(1.0)];
        let momentum = vec![backend.scalar(2.0)];
        let log_prob = backend.scalar(-3.0); // U(q) = 3.0
        let gradient = vec![backend.scalar(0.0)];

        let state = PhaseState::new(position, momentum, log_prob, gradient);

        // Test kinetic energy: K = 0.5 * p^2 = 0.5 * 4 = 2.0
        let kinetic = state.kinetic_energy(&backend);
        assert!((kinetic.as_scalar() - 2.0).abs() < 1e-6);

        // Test potential energy: U = -log_prob = 3.0
        let potential = state.potential_energy(&backend);
        assert!((potential.as_scalar() - 3.0).abs() < 1e-6);

        // Test Hamiltonian: H = U + K = 3.0 + 2.0 = 5.0
        let hamiltonian = state.hamiltonian(&backend);
        assert!((hamiltonian.as_scalar() - 5.0).abs() < 1e-6);
    }

    #[test]
    fn test_multidimensional_kinetic_energy() {
        let backend = TestBackend::new();

        // Create a 3D state
        let position = vec![backend.scalar(0.0), backend.scalar(0.0), backend.scalar(0.0)];
        let momentum = vec![backend.scalar(1.0), backend.scalar(2.0), backend.scalar(3.0)];
        let log_prob = backend.scalar(0.0);
        let gradient = vec![backend.scalar(0.0), backend.scalar(0.0), backend.scalar(0.0)];

        let state = PhaseState::new(position, momentum, log_prob, gradient);

        // K = 0.5 * (1^2 + 2^2 + 3^2) = 0.5 * 14 = 7.0
        let kinetic = state.kinetic_energy(&backend);
        assert!((kinetic.as_scalar() - 7.0).abs() < 1e-6);
    }
}
