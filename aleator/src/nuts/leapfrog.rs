//! Symplectic leapfrog integrator for Hamiltonian dynamics.
//!
//! This module implements the leapfrog integration scheme for NUTS sampling.
//! The leapfrog integrator is symplectic (volume-preserving) and time-reversible,
//! which are essential properties for valid MCMC sampling.
//!
//! ## Mathematical Foundation
//!
//! The leapfrog algorithm integrates Hamilton's equations:
//! ```text
//! dθ/dt = ∂H/∂p = M^(-1) p
//! dp/dt = -∂H/∂θ = -∂U/∂θ = ∇log π(θ)
//! ```
//!
//! The leapfrog steps are:
//! ```text
//! p(t + ε/2) = p(t) - (ε/2) ∇log π(θ(t))
//! θ(t + ε) = θ(t) + ε M^(-1) p(t + ε/2)
//! p(t + ε) = p(t + ε/2) - (ε/2) ∇log π(θ(t + ε))
//! ```
//!
//! ## Key Properties
//!
//! - **Symplectic**: Preserves phase space volume (required for valid MCMC)
//! - **Time-reversible**: Can integrate backward by negating momentum
//! - **Energy-conserving**: In exact arithmetic, conserves Hamiltonian energy
//! - **Efficient**: O(1) memory usage, suitable for high-dimensional problems

use crate::metropolis_hastings::linalg::{CovarianceMatrix, ParameterVector};
use crate::nuts::{
    error::{NutsError, NutsResult},
    hamiltonian::{HamiltonianState, LogProbabilityModel},
};
use tracing::{instrument, trace};

/// Symplectic leapfrog integrator for Hamiltonian dynamics.
///
/// This integrator provides the numerical foundation for NUTS sampling,
/// preserving the geometric properties necessary for valid MCMC.
///
/// ## Design Philosophy
///
/// Following "Simple Made Easy" principles:
/// - **Single responsibility**: Only handles numerical integration
/// - **No hidden state**: All parameters explicit in method calls
/// - **Composable**: Can be used for single steps or multiple steps
/// - **Testable**: Each operation has clear mathematical meaning
#[derive(Debug, Clone)]
pub struct LeapfrogIntegrator {
    /// Integration step size ε
    step_size: f64,
    /// Mass matrix M (not its inverse) for numerical stability
    mass_matrix: CovarianceMatrix,
}

impl LeapfrogIntegrator {
    /// Create new leapfrog integrator.
    ///
    /// # Arguments
    ///
    /// * `step_size` - Integration step size ε (must be positive)
    /// * `mass_matrix` - Mass matrix M
    ///
    /// # Returns
    ///
    /// New integrator instance
    ///
    /// # Errors
    ///
    /// Returns error if step size is invalid
    pub fn new(step_size: f64, mass_matrix: CovarianceMatrix) -> NutsResult<Self> {
        if !step_size.is_finite() || step_size <= 0.0 {
            return Err(NutsError::InvalidStepSize { step_size });
        }

        Ok(Self { step_size, mass_matrix })
    }

    /// Perform one leapfrog step: (θ, p) → (θ', p').
    ///
    /// This is the core numerical integration step implementing the leapfrog
    /// algorithm. The method preserves symplectic structure and is time-reversible.
    ///
    /// ## Algorithm Steps
    ///
    /// 1. **Half momentum step**: p₁/₂ = p₀ - (ε/2) ∇log π(θ₀)
    /// 2. **Full position step**: θ₁ = θ₀ + ε M^(-1) p₁/₂
    /// 3. **Half momentum step**: p₁ = p₁/₂ - (ε/2) ∇log π(θ₁)
    ///
    /// # Arguments
    ///
    /// * `state` - Current Hamiltonian state
    /// * `model` - Log-probability model for gradient computation
    ///
    /// # Returns
    ///
    /// New Hamiltonian state after one leapfrog step
    ///
    /// # Errors
    ///
    /// Returns error if model evaluation fails or numerical instability occurs
    #[instrument(level = "trace", skip(self, state, model), fields(step_size = %self.step_size))]
    pub fn step(&self, state: &HamiltonianState, model: &dyn LogProbabilityModel) -> NutsResult<HamiltonianState> {
        trace!(
            "Starting leapfrog step with state: position = {:?}, momentum = {:?}, energy = {}",
            state.position.as_slice(),
            state.momentum.as_slice(),
            state.energy
        );

        // Step 1: Half step for momentum using current gradient
        // p₁/₂ = p₀ + (ε/2) ∇log π(θ₀)
        // Note: dp/dt = -∂H/∂θ = -∂U/∂θ = ∇log π(θ) since U = -log π
        let mut momentum_half = state.momentum.clone();
        let half_step = self.step_size * 0.5;

        // Add (ε/2) * gradient to momentum (correct Hamiltonian dynamics)
        for i in 0..momentum_half.dim() {
            if let (Some(momentum_elem), Some(gradient_val)) = (
                momentum_half.as_mut_slice().get_mut(i),
                state.gradient.as_slice().get(i),
            ) {
                *momentum_elem += half_step * gradient_val;
            }
        }

        // Step 2: Full step for position using half-step momentum
        // θ₁ = θ₀ + ε M^(-1) p₁/₂
        let mut position_new = state.position.clone();

        // Solve M * v = p₁/₂ for v (which equals M^(-1) * p₁/₂)
        // Clone mass_matrix to avoid borrowing issues
        let mut mass_matrix = self.mass_matrix.clone();
        let m_inv_p = mass_matrix.solve(momentum_half.as_slice())?;

        // Update position: θ₁ = θ₀ + ε * v
        for i in 0..position_new.dim() {
            if let (Some(pos_elem), Some(&v_i)) = (position_new.as_mut_slice().get_mut(i), m_inv_p.get(i)) {
                *pos_elem += self.step_size * v_i;
            }
        }

        // Step 3: Compute gradient at new position
        trace!("Computing gradient at new position: {:?}", position_new.as_slice());
        let (log_prob_new, gradient_new_vec) = model.log_prob_and_gradient(&position_new)?;
        trace!(
            "Gradient computation result: log_prob = {}, gradient = {:?}",
            log_prob_new, gradient_new_vec
        );
        let gradient_new = ParameterVector::from_slice(&gradient_new_vec);

        // Step 4: Half step for momentum using new gradient
        // p₁ = p₁/₂ + (ε/2) ∇log π(θ₁)
        let mut momentum_new = momentum_half;
        for i in 0..momentum_new.dim() {
            if let (Some(momentum_elem), Some(gradient_val)) =
                (momentum_new.as_mut_slice().get_mut(i), gradient_new.as_slice().get(i))
            {
                *momentum_elem += half_step * gradient_val;
            }
        }

        // Step 5: Compute new energy
        let potential_energy = -log_prob_new;
        // Properly compute kinetic energy using mass matrix
        let kinetic_energy = self.compute_kinetic_energy(&momentum_new)?;
        let energy_new = potential_energy + kinetic_energy;

        tracing::debug!(
            log_prob_new = %log_prob_new,
            potential_energy = %potential_energy,
            kinetic_energy = %kinetic_energy,
            energy_new = %energy_new,
            position_new = ?position_new.as_slice(),
            momentum_new = ?momentum_new.as_slice(),
            gradient_new = ?gradient_new.as_slice(),
            "Energy computation after leapfrog step"
        );

        // Step 6: Check for numerical stability
        if !energy_new.is_finite() {
            return Err(NutsError::NumericalInstability {
                message: "Non-finite energy after leapfrog step".to_string(),
            });
        }

        let new_state = HamiltonianState {
            position: position_new,
            momentum: momentum_new,
            log_prob: log_prob_new,
            gradient: gradient_new,
            energy: energy_new,
        };

        trace!(
            initial_energy = %state.energy,
            final_energy = %new_state.energy,
            energy_change = %(new_state.energy - state.energy),
            "Completed leapfrog step"
        );

        Ok(new_state)
    }

    /// Perform multiple leapfrog steps efficiently.
    ///
    /// This method chains multiple leapfrog steps together, which is useful
    /// for trajectory generation in NUTS tree building.
    ///
    /// # Arguments
    ///
    /// * `initial_state` - Starting Hamiltonian state
    /// * `num_steps` - Number of leapfrog steps to perform
    /// * `model` - Log-probability model for gradient computation
    ///
    /// # Returns
    ///
    /// Final Hamiltonian state after all steps
    ///
    /// # Errors
    ///
    /// Returns error if any step fails or numerical instability occurs
    #[instrument(level = "trace", skip(self, initial_state, model), fields(num_steps, step_size = %self.step_size))]
    pub fn integrate(
        &self,
        initial_state: &HamiltonianState,
        num_steps: usize,
        model: &dyn LogProbabilityModel,
    ) -> NutsResult<HamiltonianState> {
        trace!("Starting multi-step integration");

        let mut current_state = initial_state.clone();

        for step in 0..num_steps {
            current_state = self.step(&current_state, model)?;

            // Early termination check for numerical stability
            if !current_state.is_finite() {
                return Err(NutsError::NumericalInstability {
                    message: format!("Non-finite values at step {}", step.saturating_add(1)),
                });
            }
        }

        trace!(
            initial_energy = %initial_state.energy,
            final_energy = %current_state.energy,
            energy_change = %(current_state.energy - initial_state.energy),
            "Completed multi-step integration"
        );

        Ok(current_state)
    }

    /// Integrate backward in time (for tree building).
    ///
    /// Uses the time-reversibility property of the leapfrog integrator.
    /// This is implemented by negating momentum, integrating forward,
    /// then negating momentum again.
    ///
    /// # Arguments
    ///
    /// * `initial_state` - Starting Hamiltonian state
    /// * `num_steps` - Number of backward steps to perform
    /// * `model` - Log-probability model for gradient computation
    ///
    /// # Returns
    ///
    /// Final state after backward integration
    ///
    /// # Errors
    ///
    /// Returns error if integration fails
    #[instrument(level = "trace", skip(self, initial_state, model), fields(num_steps, step_size = %self.step_size))]
    pub fn integrate_backward(
        &self,
        initial_state: &HamiltonianState,
        num_steps: usize,
        model: &dyn LogProbabilityModel,
    ) -> NutsResult<HamiltonianState> {
        trace!("Starting backward integration");

        // Step 1: Reverse momentum
        let mut reversed_state = initial_state.clone();
        for i in 0..reversed_state.momentum.dim() {
            if let Some(momentum_elem) = reversed_state.momentum.as_mut_slice().get_mut(i) {
                *momentum_elem = -*momentum_elem;
            }
        }

        // Step 2: Integrate forward with reversed momentum
        let final_state = self.integrate(&reversed_state, num_steps, model)?;

        // Step 3: Reverse momentum back
        let mut result = final_state;
        for i in 0..result.momentum.dim() {
            if let Some(momentum_elem) = result.momentum.as_mut_slice().get_mut(i) {
                *momentum_elem = -*momentum_elem;
            }
        }

        trace!("Completed backward integration");

        Ok(result)
    }

    /// Update step size (used during adaptation).
    ///
    /// # Arguments
    ///
    /// * `new_step_size` - New step size value
    ///
    /// # Errors
    ///
    /// Returns error if step size is invalid
    pub fn set_step_size(&mut self, new_step_size: f64) -> NutsResult<()> {
        if !new_step_size.is_finite() || new_step_size <= 0.0 {
            return Err(NutsError::InvalidStepSize {
                step_size: new_step_size,
            });
        }

        self.step_size = new_step_size;
        Ok(())
    }

    /// Update mass matrix (used during adaptation).
    ///
    /// # Arguments
    ///
    /// * `new_mass_matrix` - New mass matrix
    pub fn set_mass_matrix(&mut self, new_mass_matrix: CovarianceMatrix) {
        self.mass_matrix = new_mass_matrix;
    }

    /// Get current step size.
    pub const fn step_size(&self) -> f64 {
        self.step_size
    }

    /// Get reference to mass matrix.
    pub const fn mass_matrix(&self) -> &CovarianceMatrix {
        &self.mass_matrix
    }

    /// Compute kinetic energy using the mass matrix.
    ///
    /// # Arguments
    ///
    /// * `momentum` - Momentum vector
    ///
    /// # Returns
    ///
    /// Kinetic energy K(p) = (1/2) * p^T * M^(-1) * p
    fn compute_kinetic_energy(&self, momentum: &ParameterVector) -> NutsResult<f64> {
        // Clone mass matrix to avoid borrowing issues
        let mut mass_matrix = self.mass_matrix.clone();

        // To compute K = 0.5 * p^T * M^(-1) * p, we solve M * v = p for v
        // Then K = 0.5 * p^T * v
        let v = mass_matrix.solve(momentum.as_slice())?;

        let mut kinetic_energy = 0.0;
        for i in 0..momentum.dim() {
            if let (Some(&p_i), Some(&v_i)) = (momentum.as_slice().get(i), v.get(i)) {
                kinetic_energy += p_i * v_i;
            }
        }

        Ok(0.5 * kinetic_energy)
    }

    /// Check energy conservation for diagnostics.
    ///
    /// Computes the relative energy error between initial and final states.
    /// Perfect leapfrog integration should conserve energy exactly.
    ///
    /// # Arguments
    ///
    /// * `initial_state` - Starting state
    /// * `final_state` - Final state after integration
    ///
    /// # Returns
    ///
    /// Relative energy error: |`E_final` - `E_initial`| / |`E_initial`|
    pub fn energy_error(initial_state: &HamiltonianState, final_state: &HamiltonianState) -> f64 {
        let initial_energy = initial_state.energy;
        let final_energy = final_state.energy;

        if initial_energy.abs() < f64::EPSILON {
            // Avoid division by zero; return absolute error instead
            (final_energy - initial_energy).abs()
        } else {
            (final_energy - initial_energy).abs() / initial_energy.abs()
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing, clippy::arithmetic_side_effects)]
    use super::*;
    use crate::autodiff::Variable;
    use crate::nuts::hamiltonian::AutodiffModelAdapter;
    use approx::assert_relative_eq;

    /// Simple harmonic oscillator model: H = 0.5 * (p^2 + q^2)
    /// This has analytical solution for testing energy conservation
    fn harmonic_oscillator(vars: &[Variable]) -> crate::autodiff::AutodiffResult<Variable> {
        let q = vars[0].clone();
        // Return -0.5 * q^2 so that U(q) = 0.5 * q^2 (since U = -log_prob)
        Variable::constant(-0.5) * q.square()?
    }

    /// Quadratic model for basic testing: f(x) = -0.5 * x^2
    fn quadratic_model(vars: &[Variable]) -> crate::autodiff::AutodiffResult<Variable> {
        let x = vars[0].clone();
        Variable::constant(-0.5) * x.square()?
    }

    #[test]
    fn test_leapfrog_integrator_creation() {
        let mass_matrix = CovarianceMatrix::identity(1);

        // Valid step size should succeed
        let integrator = LeapfrogIntegrator::new(0.1, mass_matrix.clone());
        assert!(integrator.is_ok());
        assert_relative_eq!(integrator.unwrap().step_size(), 0.1);

        // Invalid step sizes should fail
        let negative = LeapfrogIntegrator::new(-0.1, mass_matrix.clone());
        assert!(negative.is_err());

        let zero = LeapfrogIntegrator::new(0.0, mass_matrix.clone());
        assert!(zero.is_err());

        let infinite = LeapfrogIntegrator::new(f64::INFINITY, mass_matrix);
        assert!(infinite.is_err());
    }

    #[test]
    fn test_single_leapfrog_step() {
        let adapter = AutodiffModelAdapter::new(quadratic_model, 1);
        let mass_matrix = CovarianceMatrix::identity(1);
        let integrator = LeapfrogIntegrator::new(0.1, mass_matrix.clone()).unwrap();

        // Create initial state at position x = 1, momentum p = 0
        let position = ParameterVector::from_slice(&[1.0]);
        let momentum = ParameterVector::from_slice(&[0.0]);
        let initial_state =
            crate::nuts::hamiltonian::HamiltonianState::with_momentum(position, momentum, &adapter, &mass_matrix)
                .unwrap();

        // Perform one leapfrog step
        let final_state = integrator.step(&initial_state, &adapter).unwrap();

        // Check that state is valid and finite
        assert!(final_state.is_finite());

        // Debug output
        eprintln!("Initial position: {:?}", initial_state.position.as_slice());
        eprintln!("Initial momentum: {:?}", initial_state.momentum.as_slice());
        eprintln!("Initial gradient: {:?}", initial_state.gradient.as_slice());
        eprintln!("Final position: {:?}", final_state.position.as_slice());
        eprintln!("Final momentum: {:?}", final_state.momentum.as_slice());

        // For quadratic potential U(x) = 0.5*x^2, gradient is x
        // After one step with small step size, position should decrease slightly
        assert!(final_state.position.as_slice()[0] < initial_state.position.as_slice()[0]);
    }

    #[test]
    fn test_harmonic_oscillator_energy_conservation() {
        let adapter = AutodiffModelAdapter::new(harmonic_oscillator, 1);
        let mass_matrix = CovarianceMatrix::identity(1);
        let integrator = LeapfrogIntegrator::new(0.01, mass_matrix.clone()).unwrap();

        // Start at position q = 1, momentum p = 0
        // Total energy should be H = 0.5 * (0^2 + 1^2) = 0.5
        let position = ParameterVector::from_slice(&[1.0]);
        let momentum = ParameterVector::from_slice(&[0.0]);
        let initial_state =
            crate::nuts::hamiltonian::HamiltonianState::with_momentum(position, momentum, &adapter, &mass_matrix)
                .unwrap();

        // Integrate for many steps
        let final_state = integrator.integrate(&initial_state, 100, &adapter).unwrap();

        // Check energy conservation (should be very good for small step size)
        let energy_error = LeapfrogIntegrator::energy_error(&initial_state, &final_state);
        eprintln!("Initial energy: {}", initial_state.energy);
        eprintln!("Final energy: {}", final_state.energy);
        eprintln!("Energy error: {}", energy_error);
        assert!(energy_error < 0.01, "Energy error too large: {energy_error}");

        // Check that system is still finite and stable
        assert!(final_state.is_finite());
    }

    #[test]
    fn test_backward_integration_reversibility() {
        let adapter = AutodiffModelAdapter::new(quadratic_model, 1);
        let mass_matrix_inv = CovarianceMatrix::identity(1);
        let integrator = LeapfrogIntegrator::new(0.1, mass_matrix_inv.clone()).unwrap();

        // Create initial state
        let position = ParameterVector::from_slice(&[0.5]);
        let momentum = ParameterVector::from_slice(&[0.3]);
        let initial_state =
            crate::nuts::hamiltonian::HamiltonianState::with_momentum(position, momentum, &adapter, &mass_matrix_inv)
                .unwrap();

        let num_steps = 5;

        // Integrate forward then backward
        let forward_state = integrator.integrate(&initial_state, num_steps, &adapter).unwrap();
        let backward_state = integrator
            .integrate_backward(&forward_state, num_steps, &adapter)
            .unwrap();

        // Should return very close to initial state (limited by floating point precision)
        let position_error = (backward_state.position.as_slice()[0] - initial_state.position.as_slice()[0]).abs();
        let momentum_error = (backward_state.momentum.as_slice()[0] - initial_state.momentum.as_slice()[0]).abs();

        assert!(position_error < 1e-10, "Position error too large: {position_error}");
        assert!(momentum_error < 1e-10, "Momentum error too large: {momentum_error}");
    }

    #[test]
    fn test_step_size_adaptation() {
        let mass_matrix = CovarianceMatrix::identity(1);
        let mut integrator = LeapfrogIntegrator::new(0.1, mass_matrix).unwrap();

        // Test valid step size update
        assert!(integrator.set_step_size(0.05).is_ok());
        assert_relative_eq!(integrator.step_size(), 0.05);

        // Test invalid step size updates
        assert!(integrator.set_step_size(-0.1).is_err());
        assert!(integrator.set_step_size(0.0).is_err());
        assert!(integrator.set_step_size(f64::NAN).is_err());

        // Original step size should be unchanged after failed update
        assert_relative_eq!(integrator.step_size(), 0.05);
    }

    #[test]
    fn test_energy_error_calculation() {
        let position = ParameterVector::from_slice(&[0.0]);
        let momentum = ParameterVector::from_slice(&[0.0]);
        let gradient = ParameterVector::from_slice(&[0.0]);

        let state1 = crate::nuts::hamiltonian::HamiltonianState {
            position: position.clone(),
            momentum: momentum.clone(),
            log_prob: 0.0,
            gradient: gradient.clone(),
            energy: 1.0,
        };

        let state2 = crate::nuts::hamiltonian::HamiltonianState {
            position,
            momentum,
            log_prob: 0.0,
            gradient,
            energy: 1.1,
        };

        let error = LeapfrogIntegrator::energy_error(&state1, &state2);
        assert_relative_eq!(error, 0.1, epsilon = 1e-10);
    }

    #[test]
    fn test_multistep_vs_single_steps() {
        let adapter = AutodiffModelAdapter::new(quadratic_model, 1);
        let mass_matrix = CovarianceMatrix::identity(1);
        let integrator = LeapfrogIntegrator::new(0.1, mass_matrix.clone()).unwrap();

        let position = ParameterVector::from_slice(&[1.0]);
        let momentum = ParameterVector::from_slice(&[0.5]);
        let initial_state =
            crate::nuts::hamiltonian::HamiltonianState::with_momentum(position, momentum, &adapter, &mass_matrix)
                .unwrap();

        // Multi-step integration
        let multi_step_result = integrator.integrate(&initial_state, 3, &adapter).unwrap();

        // Equivalent single steps
        let step1 = integrator.step(&initial_state, &adapter).unwrap();
        let step2 = integrator.step(&step1, &adapter).unwrap();
        let single_step_result = integrator.step(&step2, &adapter).unwrap();

        // Results should be identical
        assert_relative_eq!(
            multi_step_result.position.as_slice()[0],
            single_step_result.position.as_slice()[0],
            epsilon = 1e-12
        );
        assert_relative_eq!(
            multi_step_result.momentum.as_slice()[0],
            single_step_result.momentum.as_slice()[0],
            epsilon = 1e-12
        );
    }
}
