//! Hamiltonian dynamics core for NUTS sampling.
//!
//! This module provides the fundamental Hamiltonian system representation
//! and energy computation optimized for NUTS sampling. It integrates seamlessly
//! with aleator's autodiff system and linear algebra infrastructure.
//!
//! ## Mathematical Foundation
//!
//! The Hamiltonian system is defined as:
//! ```text
//! H(θ, p) = U(θ) + K(p)
//!
//! where:
//! - U(θ) = -log π(θ)     (potential energy, negative log-probability)
//! - K(p) = (1/2) p^T M^(-1) p    (kinetic energy)
//! - M is the mass matrix (metric)
//! - p are auxiliary momentum variables
//! ```
//!
//! ## Integration with Existing Systems
//!
//! - **Autodiff**: Uses `OptimizedGradientFunction` for efficient gradient computation
//! - **Linear Algebra**: Leverages existing MCMC-optimized operations
//! - **Error Handling**: Unified error types with existing sampling algorithms

// Autodiff integration moved to aleator_autodiff::nuts_adapter
use crate::{
    error::{NutsError, NutsResult},
    numerical::RobustEvaluator,
};
use aleator_linalg::{CovarianceMatrix, ParameterVector};
use fastrand::Rng;
use tracing::trace;

/// Hamiltonian state for NUTS sampling.
///
/// Represents the complete state (position + momentum) of the Hamiltonian system
/// with all necessary derived quantities for efficient NUTS operations.
#[derive(Clone, Debug)]
pub struct HamiltonianState {
    /// Position parameters θ (in unconstrained space)
    pub position: ParameterVector,
    /// Momentum variables p
    pub momentum: ParameterVector,
    /// Log-probability at current position: log π(θ)
    pub log_prob: f64,
    /// Gradient of log-probability: ∇log π(θ)
    pub gradient: ParameterVector,
    /// Hamiltonian energy H(θ, p) = U(θ) + K(p)
    pub energy: f64,
    /// Parameters transformed to constrained space (stored for efficiency)
    pub constrained_params: ParameterVector,
}

impl HamiltonianState {
    /// Create new Hamiltonian state with given position.
    ///
    /// This method computes the log-probability and gradient at the given position,
    /// samples fresh momentum from the kinetic energy distribution, and computes
    /// the total Hamiltonian energy.
    ///
    /// # Arguments
    ///
    /// * `position` - Parameter values θ
    /// * `model` - Log-probability model for gradient computation
    /// * `mass_matrix` - Mass matrix M for kinetic energy
    /// * `rng` - Random number generator for momentum sampling
    ///
    /// # Returns
    ///
    /// New Hamiltonian state with fresh momentum
    ///
    /// # Errors
    ///
    /// Returns error if model evaluation fails or numerical issues arise
    pub fn new(
        position: ParameterVector,
        model: &dyn LogProbabilityModel,
        mass_matrix: &CovarianceMatrix,
        rng: &mut Rng,
    ) -> NutsResult<Self> {
        tracing::debug!("HamiltonianState::new at position: {:?}", position.as_slice());

        // Evaluate model to get log prob, gradient, and constrained params
        let model_eval = model.evaluate(&position)?;
        
        // Use robust evaluator for numerical safety checks
        let evaluator = RobustEvaluator::new();
        let (log_prob, gradient) = evaluator.evaluate_safely(model, &position)?;

        tracing::debug!(
            "Initial model evaluation: log_prob = {}, gradient = {:?}",
            log_prob,
            gradient.as_slice()
        );

        // Sample momentum from N(0, M) where M is the mass matrix
        let momentum = sample_momentum(mass_matrix, rng)?;
        trace!("Sampled momentum: {:?}", momentum.as_slice());

        // Compute Hamiltonian energy: H = U + K = -log π(θ) + (1/2) p^T M^(-1) p
        let potential_energy = -log_prob;
        let kinetic_energy = compute_kinetic_energy(&momentum, mass_matrix)?;
        let energy = evaluator.safe_energy(potential_energy, kinetic_energy);

        trace!(
            "Energy computation: potential = {}, kinetic = {}, total = {}",
            potential_energy, kinetic_energy, energy
        );

        Ok(Self {
            position,
            momentum,
            log_prob,
            gradient,
            energy,
            constrained_params: model_eval.constrained_params,
        })
    }

    /// Create state with given position and momentum.
    ///
    /// This method is used during leapfrog integration when both position
    /// and momentum are specified. It computes the log-probability, gradient,
    /// and total energy for the new state.
    ///
    /// # Arguments
    ///
    /// * `position` - Parameter values θ
    /// * `momentum` - Momentum values p
    /// * `model` - Log-probability model for gradient computation
    /// * `mass_matrix` - Mass matrix for kinetic energy
    ///
    /// # Returns
    ///
    /// New Hamiltonian state with specified position and momentum
    ///
    /// # Errors
    ///
    /// Returns error if model evaluation fails or numerical issues arise
    pub fn with_momentum(
        position: ParameterVector,
        momentum: ParameterVector,
        model: &dyn LogProbabilityModel,
        mass_matrix: &CovarianceMatrix,
    ) -> NutsResult<Self> {
        // Validate dimensions match
        if position.dim() != momentum.dim() {
            return Err(NutsError::DimensionMismatch {
                expected: position.dim(),
                got: momentum.dim(),
            });
        }

        // Evaluate model to get log prob, gradient, and constrained params
        let model_eval = model.evaluate(&position)?;
        
        // Use robust evaluator for numerical safety checks
        let evaluator = RobustEvaluator::new();
        let (log_prob, gradient) = evaluator.evaluate_safely(model, &position)?;

        // Compute energies
        let potential_energy = -log_prob;
        let kinetic_energy = compute_kinetic_energy(&momentum, mass_matrix)?;
        let energy = evaluator.safe_energy(potential_energy, kinetic_energy);

        Ok(Self {
            position,
            momentum,
            log_prob,
            gradient,
            energy,
            constrained_params: model_eval.constrained_params,
        })
    }

    /// Check for numerical divergence.
    ///
    /// A trajectory is considered divergent if the energy error exceeds
    /// the threshold, indicating numerical instability in the integration.
    ///
    /// # Arguments
    ///
    /// * `initial_energy` - Energy at the start of the trajectory
    /// * `threshold` - Maximum acceptable energy error
    ///
    /// # Returns
    ///
    /// `true` if the trajectory should be considered divergent
    pub fn is_divergent(&self, initial_energy: f64, threshold: f64) -> bool {
        // Only check for energy increases - decreases are fine
        let energy_error = self.energy - initial_energy;
        energy_error > threshold
    }

    /// Check the no-U-turn criterion.
    ///
    /// The no-U-turn criterion detects when the trajectory starts to double back
    /// by checking if the momentum is pointing away from the starting position.
    /// This is the core termination condition for NUTS.
    ///
    /// # Arguments
    ///
    /// * `start_position` - Starting position θ₀ of the trajectory
    ///
    /// # Returns
    ///
    /// `true` if a U-turn is detected (trajectory should terminate)
    ///
    /// # Errors
    ///
    /// Returns error if vector operations fail
    pub fn check_u_turn(&self, start_position: &ParameterVector) -> NutsResult<bool> {
        // Compute position difference: θ - θ₀
        // We'll compute this manually since subtract isn't available
        if self.position.dim() != start_position.dim() {
            return Err(NutsError::DimensionMismatch {
                expected: start_position.dim(),
                got: self.position.dim(),
            });
        }

        // Compute dot product (θ - θ₀)^T p manually
        let mut dot_product = 0.0;
        for i in 0..self.position.dim() {
            let pos_diff = self.position.as_slice().get(i).copied().unwrap_or(0.0)
                - start_position.as_slice().get(i).copied().unwrap_or(0.0);
            dot_product += pos_diff * self.momentum.as_slice().get(i).copied().unwrap_or(0.0);
        }

        // U-turn criterion: (θ - θ₀)^T p < 0
        Ok(dot_product < 0.0)
    }

    /// Get dimension of the parameter space.
    pub fn dimension(&self) -> usize {
        self.position.dim()
    }

    /// Check if all values are finite (for numerical stability).
    pub fn is_finite(&self) -> bool {
        self.energy.is_finite()
            && self.log_prob.is_finite()
            && self.position.as_slice().iter().all(|x| x.is_finite())
            && self.momentum.as_slice().iter().all(|x| x.is_finite())
            && self.gradient.as_slice().iter().all(|x| x.is_finite())
    }
}

/// Result of evaluating a probabilistic model at a given position.
/// 
/// Contains all computed values needed by NUTS: log probability,
/// gradients for HMC dynamics, and constrained parameters for user presentation.
#[derive(Debug, Clone)]
pub struct ModelEvaluation {
    /// Log probability of the model at the given position
    pub log_prob: f64,
    
    /// Gradient with respect to unconstrained parameters (includes Jacobian adjustment)
    pub gradient: ParameterVector,
    
    /// Parameters transformed to constrained space for user presentation
    pub constrained_params: ParameterVector,
}

/// Trait for models that can provide log-probability and gradients.
///
/// This trait defines the interface between NUTS and probability models,
/// allowing integration with various model types including autodiff models.
///
/// Note: We only require Send for basic NUTS operation. Sync can be added
/// when parallel chain support is implemented.
pub trait LogProbabilityModel: Send {
    /// Evaluate the model at the given unconstrained position.
    /// 
    /// Returns log probability, gradients, and constrained parameters
    /// in a single computation without redundant transforms.
    ///
    /// # Arguments
    ///
    /// * `position` - Unconstrained parameter values at which to evaluate
    ///
    /// # Returns
    ///
    /// `ModelEvaluation` containing log probability, gradient, and constrained parameters
    ///
    /// # Errors
    ///
    /// Returns error if model evaluation fails
    ///
    /// # Performance Note
    /// Returns `ParameterVector` instead of `Vec<f64>` to enable zero-allocation
    /// gradients for dimensions ≤ 32 through small-vector optimization.
    fn evaluate(&self, position: &ParameterVector) -> NutsResult<ModelEvaluation>;

    /// Get dimension of parameter space.
    fn dimension(&self) -> usize;
}

/// Sample momentum from the kinetic energy distribution N(0, M).
///
/// Uses Cholesky decomposition of the mass matrix M to generate samples
/// from the multivariate normal distribution p ~ N(0, M).
///
/// # Arguments
///
/// * `mass_matrix` - Mass matrix M
/// * `rng` - Random number generator
///
/// # Returns
///
/// Sampled momentum vector p ~ N(0, M)
///
/// # Errors
///
/// Returns error if sampling fails or Cholesky decomposition fails
pub fn sample_momentum(mass_matrix: &CovarianceMatrix, rng: &mut Rng) -> NutsResult<ParameterVector> {
    let dim = mass_matrix.dim();

    // Sample standard normal values
    let mut z = vec![0.0; dim];
    for z_i in z.iter_mut().take(dim) {
        *z_i = sample_standard_normal(rng);
    }

    // To sample p ~ N(0, M), we use p = L * z where L is Cholesky of M
    // and z ~ N(0, I)
    let mut mass_matrix_clone = mass_matrix.clone();
    let p = mass_matrix_clone.sample_multivariate_normal(&z)?;
    let momentum = ParameterVector::from_slice(&p);

    Ok(momentum)
}

/// Compute kinetic energy K(p) = (1/2) p^T M^(-1) p.
///
/// Uses the mass matrix M to compute the kinetic energy without explicitly
/// computing M^(-1), using Cholesky-based solve operations instead.
///
/// # Arguments
///
/// * `momentum` - Momentum vector p
/// * `mass_matrix` - Mass matrix M
///
/// # Returns
///
/// Kinetic energy value
///
/// # Errors
///
/// Returns error if computation fails
fn compute_kinetic_energy(momentum: &ParameterVector, mass_matrix: &CovarianceMatrix) -> NutsResult<f64> {
    // Compute K(p) = (1/2) * p^T * M^(-1) * p
    // Clone mass matrix to allow mutation for computation
    let mut mass_matrix_clone = mass_matrix.clone();
    let kinetic_energy = 0.5 * mass_matrix_clone.quadratic_form_inv(momentum.as_slice())?;

    Ok(kinetic_energy)
}

/// Sample from standard normal distribution using Box-Muller transform.
///
/// This provides a simple, efficient standard normal sampler for momentum generation.
/// Uses the Box-Muller transform for exact normal sampling.
///
/// # Arguments
///
/// * `rng` - Random number generator
///
/// # Returns
///
/// Sample from N(0, 1)
fn sample_standard_normal(rng: &mut Rng) -> f64 {
    // Box-Muller transform
    let u1 = rng.f64();
    let u2 = rng.f64();

    // Handle edge case where u1 = 0 (extremely rare)
    let u1 = if u1 == 0.0 { f64::EPSILON } else { u1 };

    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing)]
    use super::*;
    use approx::assert_relative_eq;

    // Note: Test for HamiltonianState creation with autodiff moved to integration tests
    // that use the NUTSAutodiffAdapter from aleator_autodiff::nuts_adapter

    #[test]
    fn test_divergence_detection() {
        // Create a mock state with high energy error
        let position = ParameterVector::from_slice(&[0.0]);
        let momentum = ParameterVector::from_slice(&[0.0]);
        let gradient = ParameterVector::from_slice(&[0.0]);

        let state = HamiltonianState {
            position: position.clone(),
            momentum,
            log_prob: 0.0,
            gradient,
            energy: 1500.0, // High energy
            constrained_params: position,
        };

        let initial_energy = 0.0;
        let threshold = 1000.0;

        assert!(state.is_divergent(initial_energy, threshold));
        assert!(!state.is_divergent(initial_energy, 2000.0)); // Higher threshold
    }

    #[test]
    fn test_u_turn_criterion() {
        let start_position = ParameterVector::from_slice(&[0.0]);

        // Create state that should trigger U-turn (momentum pointing backward)
        let current_position = ParameterVector::from_slice(&[1.0]);
        let momentum = ParameterVector::from_slice(&[-1.0]); // Pointing backward
        let gradient = ParameterVector::from_slice(&[0.0]);

        let state = HamiltonianState {
            position: current_position.clone(),
            momentum,
            log_prob: 0.0,
            gradient,
            energy: 0.0,
            constrained_params: current_position,
        };

        let u_turn = state.check_u_turn(&start_position).unwrap();
        assert!(u_turn); // Should detect U-turn

        // Test state that should NOT trigger U-turn
        let momentum_forward = ParameterVector::from_slice(&[1.0]);
        let state_forward = HamiltonianState {
            momentum: momentum_forward,
            ..state
        };

        let no_u_turn = state_forward.check_u_turn(&start_position).unwrap();
        assert!(!no_u_turn); // Should not detect U-turn
    }

    // Removed test_autodiff_adapter - see integration tests

    #[test]
    fn test_standard_normal_sampling() {
        let mut rng = fastrand::Rng::new();

        // Sample many values and check they look approximately normal
        let samples: Vec<f64> = (0..1000).map(|_| sample_standard_normal(&mut rng)).collect();

        let mean = samples.iter().sum::<f64>() / samples.len() as f64;
        let variance = samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / samples.len() as f64;

        // Should be approximately N(0, 1)
        assert!(mean.abs() < 0.2, "Mean should be close to 0, got {mean}");
        assert!(
            (variance - 1.0).abs() < 0.4,
            "Variance should be close to 1, got {variance}"
        );
    }

    #[test]
    fn test_momentum_sampling_with_mass_matrix() {
        let mut rng = fastrand::Rng::new();
        let mass_matrix = CovarianceMatrix::identity(2);

        // Test multiple samples to check statistical properties
        let mut samples = Vec::new();
        for _ in 0..100 {
            let momentum = sample_momentum(&mass_matrix, &mut rng).unwrap();
            samples.push(momentum.as_slice().to_vec());
        }

        // For identity mass matrix, should have unit variance
        let mean_0: f64 = samples.iter().map(|s| s[0]).sum::<f64>() / samples.len() as f64;
        let mean_1: f64 = samples.iter().map(|s| s[1]).sum::<f64>() / samples.len() as f64;

        // Means should be close to zero (within reasonable bounds for 100 samples)
        assert!(mean_0.abs() < 0.3, "Mean[0] should be close to 0, got {mean_0}");
        assert!(mean_1.abs() < 0.3, "Mean[1] should be close to 0, got {mean_1}");
    }

    #[test]
    fn test_kinetic_energy_computation() {
        let mass_matrix = CovarianceMatrix::identity(2);
        let momentum = ParameterVector::from_slice(&[1.0, 2.0]);

        let kinetic_energy = compute_kinetic_energy(&momentum, &mass_matrix).unwrap();

        // For identity matrix: K = 0.5 * (1^2 + 2^2) = 0.5 * 5 = 2.5
        assert_relative_eq!(kinetic_energy, 2.5, epsilon = 1e-10);
    }
}
