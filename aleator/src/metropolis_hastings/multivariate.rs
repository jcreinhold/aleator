//! Multivariate proposals for improved MCMC efficiency.
//!
//! This module implements multivariate normal proposals and adaptive covariance
//! estimation to handle correlated parameters efficiently.

use crate::metropolis_hastings::error::InferenceError;
use aleator_core::{Distribution, distributions::normal};
use nalgebra::{Cholesky, DMatrix, DVector};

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
    pub fn new(dim: usize) -> Result<Self, InferenceError> {
        if dim == 0 {
            return Err(InferenceError::Configuration("Dimension must be positive".into()));
        }

        // Optimal scaling from Roberts & Rosenthal (2001)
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
    pub fn sample(&self, current: &DVector<f64>, rng: &mut fastrand::Rng) -> Result<DVector<f64>, InferenceError> {
        if current.len() != self.dim {
            return Err(InferenceError::Configuration(
                format!("Dimension mismatch: expected {}, got {}", self.dim, current.len()).into(),
            ));
        }

        // Generate standard normal vector
        let mut z = DVector::zeros(self.dim);
        for i in 0..self.dim {
            z[i] = normal(0.0, 1.0).sample(rng);
        }

        // Transform using Cholesky factor: x' = x + scale * L * z
        if let Some(ref chol) = self.cholesky {
            let l = chol.l();
            Ok(current + self.scale * l * z)
        } else {
            // Fallback to diagonal (should rarely happen)
            Ok(current + self.scale * &z)
        }
    }

    /// Update the covariance estimate using Welford's online algorithm.
    ///
    /// This maintains numerical stability even with many samples.
    pub fn update(&mut self, sample: &DVector<f64>) -> Result<(), InferenceError> {
        if sample.len() != self.dim {
            return Err(InferenceError::Configuration(
                format!("Dimension mismatch: expected {}, got {}", self.dim, sample.len()).into(),
            ));
        }

        self.n_samples += 1;
        let n = self.n_samples as f64;

        if self.n_samples == 1 {
            self.mean = sample.clone();
        } else {
            // Update mean incrementally
            let old_mean = self.mean.clone();
            self.mean = ((n - 1.0) * &self.mean + sample) / n;

            // Update covariance using Welford's method
            if self.n_samples > 1 {
                let diff_old = sample - &old_mean;
                let diff_new = sample - &self.mean;

                // Outer product update
                let update = diff_old * diff_new.transpose();

                self.covariance = ((n - 2.0) * &self.covariance + update) / (n - 1.0);

                // Add regularization to ensure positive definiteness
                let regularized = &self.covariance + self.epsilon * DMatrix::identity(self.dim, self.dim);

                // Update Cholesky decomposition
                self.cholesky = Cholesky::new(regularized);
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
    pub fn new(dim: usize) -> Result<Self, InferenceError> {
        if dim == 0 {
            return Err(InferenceError::Configuration("Dimension must be positive".into()));
        }

        // Initialize with scaled identity
        let scale = 2.38 / (dim as f64).sqrt();
        let mut lower_triangular = DMatrix::zeros(dim, dim);
        for i in 0..dim {
            lower_triangular[(i, i)] = scale;
        }

        Ok(Self {
            dim,
            target_acceptance: 0.234,
            gamma: 2.0 / 3.0, // From Vihola (2012)
            iteration: 0,
            lower_triangular,
            temp_vector: DVector::zeros(dim),
        })
    }

    /// Generate a proposal using the current covariance estimate.
    pub fn propose(&self, current: &DVector<f64>, rng: &mut fastrand::Rng) -> Result<DVector<f64>, InferenceError> {
        if current.len() != self.dim {
            return Err(InferenceError::Configuration(
                format!("Dimension mismatch: expected {}, got {}", self.dim, current.len()).into(),
            ));
        }

        // Generate standard normal
        let mut z = DVector::zeros(self.dim);
        for i in 0..self.dim {
            z[i] = normal(0.0, 1.0).sample(rng);
        }

        // Transform: x' = x + S * z
        Ok(current + &self.lower_triangular * z)
    }

    /// Adapt the proposal distribution based on acceptance.
    ///
    /// This is the key innovation of RAM: it updates the Cholesky factor
    /// directly, maintaining positive definiteness.
    pub fn adapt(&mut self, current: &DVector<f64>, proposed: &DVector<f64>, accepted: bool) {
        self.iteration += 1;

        // Compute adaptation rate
        let eta = (self.iteration as f64).powf(-self.gamma);

        // Acceptance probability (1 if accepted, 0 if rejected)
        let alpha = if accepted { 1.0 } else { 0.0 };

        // Compute the update direction
        let diff = proposed - current;

        // RAM update formula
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
            let update = factor / norm_sq * &self.temp_vector * self.temp_vector.transpose();

            // Update lower triangular matrix
            self.lower_triangular = &self.lower_triangular + &self.lower_triangular * update;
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
