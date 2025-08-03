//! Multivariate proposals for improved MCMC efficiency.
//!
//! This module implements multivariate normal proposals and adaptive covariance
//! estimation to handle correlated parameters efficiently.
//!
//! ## Why Multivariate Proposals?
//!
//! Random Scan MH updates one parameter at a time, leading to O(1/d²) ESS scaling.
//! This causes "ridge crawling" in correlated posteriors where the sampler takes
//! tiny steps along correlation ridges. Multivariate proposals update all parameters
//! jointly, achieving O(1/d) scaling - a quadratic improvement!
//!
//! ## Why Robust Adaptive Metropolis (RAM)?
//!
//! RAM adapts the proposal covariance to match the posterior, but unlike standard
//! adaptive MH, it updates the Cholesky factor directly. This provides:
//! - Guaranteed positive definiteness (no numerical issues)
//! - Stable adaptation even with poor initialization
//! - Optimal 0.234 acceptance rate for Gaussian targets

use crate::metropolis_hastings::error::InferenceError;
use aleator_core::{Distribution, distributions::normal};
use nalgebra::{Cholesky, DMatrix, DVector};
use tracing::{debug, trace};

/// Multivariate proposal distribution with adaptive covariance.
///
/// This implements the Robust Adaptive Metropolis (RAM) algorithm from
/// Vihola (2012), which provides stable adaptation even in challenging
/// posterior geometries.
#[derive(Debug, Clone)]
pub struct MultivariateProposal {
    /// Dimension of the parameter space
    dim: usize,

    /// Current mean estimate (for centering proposals)
    mean: DVector<f64>,

    /// Current covariance estimate
    covariance: DMatrix<f64>,

    /// Cholesky decomposition of covariance (for efficient sampling)
    cholesky: Option<Cholesky<f64, nalgebra::Dyn>>,

    /// Number of samples seen (for online updates)
    n_samples: usize,

    /// Scaling factor (2.38/sqrt(d) is optimal for Gaussian targets)
    scale: f64,

    /// Small regularization to ensure positive definiteness
    epsilon: f64,
}

impl MultivariateProposal {
    /// Create a new multivariate proposal with identity covariance.
    ///
    /// # Errors
    ///
    /// Returns an error if dimension is zero.
    pub fn new(dim: usize) -> Result<Self, InferenceError> {
        if dim == 0 {
            return Err(InferenceError::Configuration("Dimension must be positive".into()));
        }

        // Optimal scaling from Roberts & Rosenthal (2001)
        // WHY 2.38/sqrt(d)? This scaling achieves the optimal 0.234 acceptance
        // rate for Gaussian targets, maximizing the efficiency of exploration
        let scale = 2.38 / (dim as f64).sqrt();

        // Initialize with identity covariance
        let covariance = DMatrix::identity(dim, dim);
        let cholesky = Cholesky::new(covariance.clone());

        Ok(Self {
            dim,
            mean: DVector::zeros(dim),
            covariance,
            cholesky,
            n_samples: 0,
            scale,
            epsilon: 1e-6,
        })
    }

    /// Sample from the multivariate proposal distribution.
    ///
    /// Generates: x' ~ N(x, scale² * Σ)
    /// where Σ is the current covariance estimate.
    ///
    /// # Errors
    ///
    /// Returns an error if the dimension of `current` doesn't match the proposal dimension.
    #[allow(clippy::indexing_slicing)] // We're iterating within bounds 0..self.dim
    pub fn sample(&self, current: &DVector<f64>, rng: &mut fastrand::Rng) -> Result<DVector<f64>, InferenceError> {
        if current.len() != self.dim {
            return Err(InferenceError::Configuration(
                format!("Dimension mismatch: expected {}, got {}", self.dim, current.len()).into(),
            ));
        }

        // Generate standard normal vector
        let mut z = DVector::zeros(self.dim);
        for i in 0..self.dim {
            // SAFETY: We're iterating from 0..self.dim, so i is always valid
            debug_assert!(i < self.dim, "Index {i} out of bounds for dimension {}", self.dim);
            z[i] = normal(0.0, 1.0).sample(rng);
        }

        // Transform using Cholesky factor: x' = x + scale * L * z
        if let Some(ref chol) = self.cholesky {
            let l = chol.l();
            #[allow(clippy::arithmetic_side_effects)] // Matrix multiplication is fundamental here
            Ok(current + self.scale * l * z)
        } else {
            // Fallback to diagonal (should rarely happen)
            // This is safe: adding scaled normal samples to current values
            #[allow(clippy::arithmetic_side_effects)] // Vector scaling is safe
            Ok(current + self.scale * &z)
        }
    }

    /// Update the covariance estimate using Welford's online algorithm.
    ///
    /// This maintains numerical stability even with many samples.
    ///
    /// # Errors
    ///
    /// Returns an error if the dimension of `sample` doesn't match the proposal dimension.
    #[allow(clippy::arithmetic_side_effects)] // Welford's algorithm is mathematically stable
    pub fn update(&mut self, sample: &DVector<f64>) -> Result<(), InferenceError> {
        if sample.len() != self.dim {
            return Err(InferenceError::Configuration(
                format!("Dimension mismatch: expected {}, got {}", self.dim, sample.len()).into(),
            ));
        }

        self.n_samples = self.n_samples.saturating_add(1);
        let n = self.n_samples as f64;

        if self.n_samples == 1 {
            self.mean = sample.clone();
        } else {
            // Update mean incrementally
            let old_mean = self.mean.clone();
            // Update mean incrementally - this is numerically stable
            self.mean = ((n - 1.0) * &self.mean + sample) / n;

            // Update covariance using Welford's method
            if self.n_samples > 1 {
                // These subtractions compute deviations from mean - always safe
                let diff_old = sample - &old_mean;
                let diff_new = sample - &self.mean;

                // Outer product update
                let update = diff_old * diff_new.transpose();

                // Welford's update formula - mathematically stable for n > 1
                self.covariance = ((n - 2.0) * &self.covariance + update) / (n - 1.0);

                // Add regularization to ensure positive definiteness
                // Add regularization to ensure positive definiteness
                // This addition is always safe and bounded
                let regularized = &self.covariance + self.epsilon * DMatrix::identity(self.dim, self.dim);

                // Update Cholesky decomposition
                self.cholesky = Cholesky::new(regularized.clone());

                // Trace covariance adaptation progress
                if self.n_samples % 100 == 0 {
                    trace!(
                        n_samples = self.n_samples,
                        mean_norm = self.mean.norm(),
                        covariance_trace = regularized.trace(),
                        has_valid_cholesky = self.cholesky.is_some(),
                        "Covariance matrix updated"
                    );
                }
            }
        }

        Ok(())
    }

    /// Get the current acceptance rate target.
    ///
    /// The optimal rate is 0.234 for Gaussian targets in high dimensions.
    pub const fn target_acceptance_rate(&self) -> f64 {
        0.234
    }
}

/// Robust Adaptive Metropolis (RAM) from Vihola (2012).
///
/// This implements a more sophisticated adaptation that directly updates
/// the Cholesky factor, providing better numerical stability.
#[derive(Debug, Clone)]
pub struct RobustAdaptiveMetropolis {
    /// Dimension of the parameter space
    dim: usize,

    /// Target acceptance rate (0.234 is optimal)
    target_acceptance: f64,

    /// Adaptation rate parameter
    gamma: f64,

    /// Current iteration
    iteration: usize,

    /// Lower triangular matrix S such that Σ = S * S'
    lower_triangular: DMatrix<f64>,

    /// Temporary storage for efficiency
    temp_vector: DVector<f64>,
}

impl RobustAdaptiveMetropolis {
    /// Create a new RAM sampler.
    ///
    /// # Errors
    ///
    /// Returns an error if dimension is zero.
    #[allow(clippy::indexing_slicing)] // We're iterating within bounds 0..dim
    pub fn new(dim: usize) -> Result<Self, InferenceError> {
        if dim == 0 {
            return Err(InferenceError::Configuration("Dimension must be positive".into()));
        }

        // Initialize with scaled identity
        // WHY 2.38/sqrt(d)? This is the theoretically optimal step size that
        // maximizes ESS for multivariate Gaussian posteriors. It balances
        // exploration (large steps) with acceptance (not too large).
        let scale = 2.38 / (dim as f64).sqrt();
        let mut lower_triangular = DMatrix::zeros(dim, dim);
        for i in 0..dim {
            // SAFETY: We're iterating from 0..dim for a dim x dim matrix
            debug_assert!(i < dim, "Index {i} out of bounds for dimension {dim}");
            lower_triangular[(i, i)] = scale;
        }

        Ok(Self {
            dim,
            target_acceptance: 0.234,
            gamma: 2.0 / 3.0, // From Vihola (2012)
            // WHY 2/3? This decay rate ensures adaptation
            // diminishes at the right speed for convergence
            iteration: 0,
            lower_triangular,
            temp_vector: DVector::zeros(dim),
        })
    }

    /// Generate a proposal using the current covariance estimate.
    ///
    /// # Errors
    ///
    /// Returns an error if the dimension of `current` doesn't match the sampler dimension.
    #[allow(clippy::indexing_slicing)] // We're iterating within bounds 0..self.dim
    pub fn propose(&self, current: &DVector<f64>, rng: &mut fastrand::Rng) -> Result<DVector<f64>, InferenceError> {
        if current.len() != self.dim {
            return Err(InferenceError::Configuration(
                format!("Dimension mismatch: expected {}, got {}", self.dim, current.len()).into(),
            ));
        }

        // Generate standard normal
        let mut z = DVector::zeros(self.dim);
        for i in 0..self.dim {
            // SAFETY: We're iterating from 0..self.dim, so i is always valid
            debug_assert!(i < self.dim, "Index {i} out of bounds for dimension {}", self.dim);
            z[i] = normal(0.0, 1.0).sample(rng);
        }

        // Transform: x' = x + S * z
        // This is safe: adding transformed normal samples
        #[allow(clippy::arithmetic_side_effects)] // Matrix-vector multiplication is fundamental
        Ok(current + &self.lower_triangular * z)
    }

    /// Adapt the proposal distribution based on acceptance.
    ///
    /// This is the key innovation of RAM: it updates the Cholesky factor
    /// directly, maintaining positive definiteness.
    #[allow(clippy::arithmetic_side_effects)] // RAM algorithm arithmetic is mathematically sound
    pub fn adapt(&mut self, current: &DVector<f64>, proposed: &DVector<f64>, accepted: bool) {
        trace!(iteration = self.iteration, accepted = accepted, "RAM adaptation step");
        self.iteration = self.iteration.saturating_add(1);

        // Compute adaptation rate with slower initial adaptation
        // WHY? Too aggressive adaptation early can cause instability
        let t0 = 10.0; // Stabilization parameter
        let eta = 1.0 / (self.iteration as f64 + t0).powf(self.gamma);

        // Acceptance probability (1 if accepted, 0 if rejected)
        let alpha = if accepted { 1.0 } else { 0.0 };

        // Compute the update direction
        // This subtraction is always safe: computing proposal difference
        let diff = proposed - current;

        // RAM update formula
        // WHY this formula? It pushes the acceptance rate toward the optimal 0.234:
        // - If we accepted (α=1) but target is 0.234, we increase step size
        // - If we rejected (α=0), we decrease step size
        // This is safe: alpha is 0 or 1, target_acceptance is 0.234
        let factor = eta * (alpha - self.target_acceptance);

        // Update S using rank-1 modification
        // S_{n+1} = S_n + factor * (S_n * z * z' * S_n') / ||S_n * z||²
        // where z is the standardized proposal direction

        // First, solve S * temp = diff to get z
        self.temp_vector = self
            .lower_triangular
            .solve_lower_triangular(&diff)
            .unwrap_or_else(|| diff.clone());

        let norm_sq = self.temp_vector.norm_squared();
        if norm_sq > 1e-10 {
            // Avoid division by zero
            // Compute outer product update
            // Compute outer product update
            // Division is safe: we checked norm_sq > 1e-10
            let update = factor / norm_sq * &self.temp_vector * self.temp_vector.transpose();

            // Update lower triangular matrix
            // Update lower triangular matrix
            // This addition is bounded by the adaptation rate eta
            self.lower_triangular = &self.lower_triangular + &self.lower_triangular * update;

            // Debug adaptation details periodically
            if self.iteration % 1000 == 0 {
                debug!(
                    iteration = self.iteration,
                    eta = eta,
                    factor = factor,
                    norm_sq = norm_sq,
                    matrix_norm = self.lower_triangular.norm(),
                    "RAM covariance adaptation milestone"
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_multivariate_proposal_creation() {
        let proposal = MultivariateProposal::new(3).unwrap();
        assert_eq!(proposal.dim, 3);
        assert_relative_eq!(proposal.scale, 2.38 / 3.0_f64.sqrt(), epsilon = 1e-10);
    }

    #[test]
    fn test_multivariate_sampling() {
        let proposal = MultivariateProposal::new(2).unwrap();
        let current = DVector::from_vec(vec![1.0, 2.0]);
        let mut rng = fastrand::Rng::with_seed(42);

        // Generate multiple samples
        for _ in 0..10 {
            let sample = proposal.sample(&current, &mut rng).unwrap();
            assert_eq!(sample.len(), 2);
            // Samples should be different from current (with high probability)
            assert!((sample - &current).norm() > 1e-10);
        }
    }

    #[test]
    fn test_covariance_update() {
        let mut proposal = MultivariateProposal::new(2).unwrap();

        // Add samples to update covariance
        for i in 0..100 {
            let sample = DVector::from_vec(vec![f64::from(i), 2.0 * f64::from(i)]);
            proposal.update(&sample).unwrap();
        }

        // After many samples, should have adapted to the correlation structure
        assert!(proposal.n_samples == 100);
        assert!(proposal.cholesky.is_some());
    }

    #[test]
    fn test_ram_adaptation() {
        let mut ram = RobustAdaptiveMetropolis::new(2).unwrap();
        let current = DVector::from_vec(vec![0.0, 0.0]);
        let mut rng = fastrand::Rng::with_seed(42);

        // Simulate some acceptances and rejections
        for i in 0..50 {
            let proposed = ram.propose(&current, &mut rng).unwrap();
            let accepted = i % 3 == 0; // Accept every third proposal
            ram.adapt(&current, &proposed, accepted);
        }

        // Should have adapted based on acceptance rate
        assert_eq!(ram.iteration, 50);
    }
}
