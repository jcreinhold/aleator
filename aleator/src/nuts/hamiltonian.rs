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

use crate::autodiff::{AutodiffResult, OptimizedGradientFunction};
use crate::metropolis_hastings::linalg::{CovarianceMatrix, ParameterVector};
use crate::nuts::{
    error::{NutsError, NutsResult},
    robust_evaluation::RobustEvaluator,
};
use fastrand::Rng;
use tracing::trace;

/// Hamiltonian state for NUTS sampling.
///
/// Represents the complete state (position + momentum) of the Hamiltonian system
/// with all necessary derived quantities for efficient NUTS operations.
#[derive(Clone, Debug)]
pub struct HamiltonianState {
    /// Position parameters θ
    pub position: ParameterVector,
    /// Momentum variables p
    pub momentum: ParameterVector,
    /// Log-probability at current position: log π(θ)
    pub log_prob: f64,
    /// Gradient of log-probability: ∇log π(θ)
    pub gradient: ParameterVector,
    /// Hamiltonian energy H(θ, p) = U(θ) + K(p)
    pub energy: f64,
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

        // Use robust evaluator for safe model evaluation
        let evaluator = RobustEvaluator::new();
        let (log_prob, gradient_vec) = evaluator.evaluate_safely(model, &position)?;
        let gradient = ParameterVector::from_slice(&gradient_vec);

        tracing::debug!(
            "Initial model evaluation: log_prob = {}, gradient = {:?}",
            log_prob,
            gradient_vec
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

        // Use robust evaluator for safe model evaluation
        let evaluator = RobustEvaluator::new();
        let (log_prob, gradient_vec) = evaluator.evaluate_safely(model, &position)?;
        let gradient = ParameterVector::from_slice(&gradient_vec);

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

/// Trait for models that can provide log-probability and gradients.
///
/// This trait defines the interface between NUTS and probability models,
/// allowing integration with various model types including autodiff models.
///
/// Note: We only require Send for basic NUTS operation. Sync can be added
/// when parallel chain support is implemented.
pub trait LogProbabilityModel: Send {
    /// Compute log-probability and gradient at given position.
    ///
    /// # Arguments
    ///
    /// * `position` - Parameter values at which to evaluate
    ///
    /// # Returns
    ///
    /// Tuple of (`log_probability`, `gradient_vector`)
    ///
    /// # Errors
    ///
    /// Returns error if model evaluation fails
    fn log_prob_and_gradient(&self, position: &ParameterVector) -> NutsResult<(f64, Vec<f64>)>;

    /// Get dimension of parameter space.
    fn dimension(&self) -> usize;
}

/// Adapter to integrate autodiff models with NUTS.
///
/// This adapter bridges aleator's autodiff system with the NUTS `LogProbabilityModel`
/// trait, providing efficient gradient computation with memory pooling.
pub struct AutodiffModelAdapter<F> {
    /// Optimized gradient function for repeated evaluations
    grad_fn: OptimizedGradientFunction<F>,
    /// Parameter space dimension
    dimension: usize,
}

impl<F> AutodiffModelAdapter<F>
where
    F: Fn(&[crate::autodiff::Variable]) -> AutodiffResult<crate::autodiff::Variable> + Send + Sync,
{
    /// Create new autodiff model adapter.
    ///
    /// # Arguments
    ///
    /// * `model` - Differentiable function using autodiff Variable types
    /// * `dimension` - Expected parameter space dimension
    ///
    /// # Returns
    ///
    /// New adapter instance with optimized gradient computation
    pub fn new(model: F, dimension: usize) -> Self {
        let grad_fn = crate::autodiff::create_nuts_gradient(model, dimension);

        Self { grad_fn, dimension }
    }

    /// Pre-warm the gradient function for optimal performance.
    ///
    /// This method runs the function once to populate memory pools
    /// and ensure optimal performance for subsequent calls.
    ///
    /// # Arguments
    ///
    /// * `test_params` - Test parameter values for warm-up
    ///
    /// # Errors
    ///
    /// Returns error if warm-up evaluation fails
    pub fn warm_up(&self, test_params: &[f64]) -> NutsResult<()> {
        self.grad_fn.warm_up(test_params).map_err(NutsError::AutodiffError)
    }
}

impl<F> LogProbabilityModel for AutodiffModelAdapter<F>
where
    F: Fn(&[crate::autodiff::Variable]) -> AutodiffResult<crate::autodiff::Variable> + Send + Sync,
{
    fn log_prob_and_gradient(&self, position: &ParameterVector) -> NutsResult<(f64, Vec<f64>)> {
        // Convert ParameterVector to Vec<f64> for autodiff interface
        let params: Vec<f64> = position.as_slice().to_vec();

        // Evaluate using optimized gradient function
        self.grad_fn.evaluate(&params).map_err(NutsError::AutodiffError)
    }

    fn dimension(&self) -> usize {
        self.dimension
    }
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
fn sample_momentum(mass_matrix: &CovarianceMatrix, rng: &mut Rng) -> NutsResult<ParameterVector> {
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
    use crate::autodiff::Variable;
    use approx::assert_relative_eq;

    /// Simple quadratic model for testing: f(x) = -0.5 * x^2
    #[allow(clippy::arithmetic_side_effects)]
    fn quadratic_model(vars: &[Variable]) -> AutodiffResult<Variable> {
        let x = vars[0].clone();
        Variable::constant(-0.5) * x.square()?
    }

    #[test]
    fn test_hamiltonian_state_creation() {
        let adapter = AutodiffModelAdapter::new(quadratic_model, 1);

        let position = ParameterVector::from_slice(&[2.0]);
        let mass_matrix = CovarianceMatrix::identity(1);
        let mut rng = fastrand::Rng::new();

        let state = HamiltonianState::new(position, &adapter, &mass_matrix, &mut rng);
        assert!(state.is_ok());

        let state = state.unwrap();
        assert_relative_eq!(state.log_prob, -2.0, epsilon = 1e-10); // -0.5 * 4 = -2
        assert_relative_eq!(state.gradient.as_slice()[0], -2.0, epsilon = 1e-10); // -x = -2
        assert!(state.is_finite());
    }

    #[test]
    fn test_divergence_detection() {
        // Create a mock state with high energy error
        let position = ParameterVector::from_slice(&[0.0]);
        let momentum = ParameterVector::from_slice(&[0.0]);
        let gradient = ParameterVector::from_slice(&[0.0]);

        let state = HamiltonianState {
            position,
            momentum,
            log_prob: 0.0,
            gradient,
            energy: 1500.0, // High energy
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
            position: current_position,
            momentum,
            log_prob: 0.0,
            gradient,
            energy: 0.0,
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

    #[test]
    fn test_autodiff_adapter() {
        let adapter = AutodiffModelAdapter::new(quadratic_model, 1);

        let position = ParameterVector::from_slice(&[3.0]);
        let result = adapter.log_prob_and_gradient(&position);

        assert!(result.is_ok());
        let (log_prob, gradient) = result.unwrap();

        assert_relative_eq!(log_prob, -4.5, epsilon = 1e-10); // -0.5 * 9 = -4.5
        assert_eq!(gradient.len(), 1);
        assert_relative_eq!(gradient[0], -3.0, epsilon = 1e-10); // -x = -3
    }

    #[test]
    fn test_standard_normal_sampling() {
        let mut rng = fastrand::Rng::new();

        // Sample many values and check they look approximately normal
        let samples: Vec<f64> = (0..1000).map(|_| sample_standard_normal(&mut rng)).collect();

        let mean = samples.iter().sum::<f64>() / samples.len() as f64;
        let variance = samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / samples.len() as f64;

        // Should be approximately N(0, 1)
        assert!(mean.abs() < 0.1, "Mean should be close to 0, got {mean}");
        assert!(
            (variance - 1.0).abs() < 0.2,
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
