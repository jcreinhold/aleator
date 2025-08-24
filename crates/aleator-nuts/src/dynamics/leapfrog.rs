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

use crate::{
    dynamics::hamiltonian::{HamiltonianState, LogProbabilityModel},
    error::{NutsError, NutsResult},
    numerical::RobustEvaluator,
};
use aleator_linalg::{CovarianceMatrix, ParameterVector};
// Import SIMD operations for performance optimization
use aleator_linalg::ops::{axpy, dot, sum_of_squares};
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
    #[inline(always)]
    #[instrument(level = "trace", skip(self, state, model), fields(step_size = %self.step_size))]
    pub fn step(&self, state: &HamiltonianState, model: &dyn LogProbabilityModel) -> NutsResult<HamiltonianState> {
        let initial_energy = state.energy;
        trace!(
            "Starting leapfrog step with state: position = {:?}, momentum = {:?}, energy = {}, step_size = {}",
            state.position.as_slice(),
            state.momentum.as_slice(),
            state.energy,
            self.step_size
        );

        // Step 1: Half step for momentum using current gradient
        // p₁/₂ = p₀ + (ε/2) ∇log π(θ₀)
        // Note: dp/dt = -∂H/∂θ = -∂U/∂θ = ∇log π(θ) since U = -log π
        let mut momentum_half = state.momentum.clone();
        let half_step = self.step_size * 0.5;

        // Add (ε/2) * gradient to momentum using SIMD-optimized axpy
        // momentum_half = 1.0 * momentum_half + half_step * gradient
        axpy(half_step, state.gradient.as_slice(), 1.0, momentum_half.as_mut_slice());

        // Step 2: Full step for position using half-step momentum
        // θ₁ = θ₀ + ε M^(-1) p₁/₂
        let mut position_new = state.position.clone();

        // Solve M * v = p₁/₂ for v (which equals M^(-1) * p₁/₂)
        // Use workspace to avoid allocations in hot path
        let mut mass_matrix = self.mass_matrix.clone();
        let mut workspace = aleator_linalg::workspace::Workspace::acquire(momentum_half.dim());
        let m_inv_p = mass_matrix.solve_with_workspace(momentum_half.as_slice(), &mut workspace)?;

        // Update position: θ₁ = θ₀ + ε * v using SIMD-optimized axpy
        // position_new = 1.0 * position_new + step_size * v
        axpy(self.step_size, &m_inv_p, 1.0, position_new.as_mut_slice());

        // Step 3: Compute gradient at new position and get constrained params
        trace!("Computing gradient at new position: {:?}", position_new.as_slice());

        // Get full model evaluation including constrained params
        let model_eval = model.evaluate(&position_new)?;

        // Use robust evaluator for safety checks
        let evaluator = RobustEvaluator::new();
        let (log_prob_new, gradient_new_vec) = evaluator.evaluate_safely(model, &position_new)?;
        trace!(
            "Gradient computation result: log_prob = {}, gradient = {:?}",
            log_prob_new, gradient_new_vec
        );
        let gradient_new = ParameterVector::from_slice(&gradient_new_vec);

        // Step 4: Half step for momentum using new gradient
        // p₁ = p₁/₂ + (ε/2) ∇log π(θ₁)
        let mut momentum_new = momentum_half;
        // Use SIMD-optimized axpy: momentum_new = 1.0 * momentum_new + half_step * gradient_new
        axpy(half_step, gradient_new.as_slice(), 1.0, momentum_new.as_mut_slice());

        // Step 5: Compute new energy using safe computation
        let potential_energy = -log_prob_new;
        // Properly compute kinetic energy using mass matrix
        let kinetic_energy = self.compute_kinetic_energy(&momentum_new)?;
        let energy_new = evaluator.safe_energy(potential_energy, kinetic_energy);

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

        // Step 6: Energy is already safe from evaluator, no need to check

        let new_state = HamiltonianState {
            position: position_new,
            momentum: momentum_new,
            log_prob: log_prob_new,
            gradient: gradient_new,
            energy: energy_new,
            constrained_params: model_eval.constrained_params,
        };

        // Advanced energy conservation and geometric diagnostics
        let energy_change = new_state.energy - initial_energy;
        let relative_energy_change = if initial_energy.abs() > 1e-10 {
            energy_change / initial_energy.abs()
        } else {
            energy_change.abs()
        };

        // Position and momentum magnitude changes for geometry analysis
        let position_magnitude_change = {
            let old_mag = sum_of_squares(state.position.as_slice()).sqrt();
            let new_mag = sum_of_squares(new_state.position.as_slice()).sqrt();
            if old_mag > 1e-10 {
                (new_mag - old_mag) / old_mag
            } else {
                new_mag
            }
        };

        let momentum_magnitude_change = {
            let old_mag = sum_of_squares(state.momentum.as_slice()).sqrt();
            let new_mag = sum_of_squares(new_state.momentum.as_slice()).sqrt();
            if old_mag > 1e-10 {
                (new_mag - old_mag) / old_mag
            } else {
                new_mag
            }
        };

        trace!(
            initial_energy = %initial_energy,
            final_energy = %new_state.energy,
            energy_change = %energy_change,
            relative_energy_change = %relative_energy_change,
            position_magnitude_change = %position_magnitude_change,
            momentum_magnitude_change = %momentum_magnitude_change,
            "Completed leapfrog step"
        );

        // Warn about poor energy conservation (possible numerical issues)
        if relative_energy_change.abs() > 0.1 {
            tracing::warn!(
                relative_energy_change = %relative_energy_change,
                step_size = %self.step_size,
                initial_energy = %initial_energy,
                final_energy = %new_state.energy,
                "Poor energy conservation in leapfrog step - possible numerical instability"
            );
        }

        // Debug extreme parameter changes that might indicate geometry issues
        if position_magnitude_change.abs() > 1.0 || momentum_magnitude_change.abs() > 1.0 {
            tracing::debug!(
                position_magnitude_change = %position_magnitude_change,
                momentum_magnitude_change = %momentum_magnitude_change,
                step_size = %self.step_size,
                "Large magnitude changes in leapfrog step - may indicate geometry issues"
            );
        }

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
        // Use workspace to avoid allocations in hot path
        let mut workspace = aleator_linalg::workspace::Workspace::acquire(momentum.dim());
        let v = mass_matrix.solve_with_workspace(momentum.as_slice(), &mut workspace)?;

        // Use SIMD-optimized dot product for kinetic energy computation
        let kinetic_energy = dot(momentum.as_slice(), &v);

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
    use approx::assert_relative_eq;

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

        let state1 = crate::dynamics::hamiltonian::HamiltonianState {
            position: position.clone(),
            momentum: momentum.clone(),
            log_prob: 0.0,
            gradient: gradient.clone(),
            energy: 1.0,
            constrained_params: position.clone(),
        };

        let state2 = crate::dynamics::hamiltonian::HamiltonianState {
            position: position.clone(),
            momentum,
            log_prob: 0.0,
            gradient,
            energy: 1.1,
            constrained_params: position,
        };

        let error = LeapfrogIntegrator::energy_error(&state1, &state2);
        assert_relative_eq!(error, 0.1, epsilon = 1e-10);
    }
}
