//! Multivariate proposals for improved MCMC efficiency.
//!
//! This module implements multivariate normal proposals and adaptive covariance
//! estimation using optimized linear algebra operations.
//!
//! ## Performance Design
//!
//! This implementation provides:
//! - Zero heap allocations for problems < 32 parameters
//! - Direct memory layout for cache efficiency
//! - Specialized operations for MCMC use cases
//!
//! ## Why Multivariate Proposals?
//!
//! Random Scan MH updates one parameter at a time, leading to O(1/d²) ESS scaling.
//! Multivariate proposals update all parameters jointly, achieving O(1/d) scaling.

use crate::api::error::InferenceError;
use aleator_core::{Distribution, distributions::normal};
use aleator_linalg::{
    cholesky::{apply_lower_triangular, apply_lower_triangular_packed},
    matrix::CovarianceMatrix,
    ops::{axpy, copy, scale},
    vector::{ParameterVector, ParameterVectorView},
};
use tracing::{debug, instrument, trace};

/// Multivariate proposal distribution with adaptive covariance.
///
/// Why separate from RAM? This implements standard adaptive MH with
/// Welford's algorithm for stable covariance updates.
#[derive(Debug, Clone)]
#[allow(dead_code)] // Placeholder for future multivariate adaptive implementation
pub struct MultivariateProposal {
    /// Dimension of parameter space
    dim: usize,

    /// Current mean estimate (for centering proposals)
    mean: ParameterVector,

    /// Current covariance estimate
    covariance: CovarianceMatrix,

    /// Number of samples seen (for online updates)
    n_samples: usize,

    /// Scaling factor (2.38/sqrt(d) is optimal for Gaussian targets)
    scale: f64,

    /// Temporary storage for proposal generation
    temp_vector: ParameterVector,
}

impl MultivariateProposal {
    /// Create a new multivariate proposal with identity covariance.
    ///
    /// # Errors
    ///
    /// Returns error if dimension is zero.
    #[instrument(level = "debug")]
    pub fn new(dim: usize) -> Result<Self, InferenceError> {
        if dim == 0 {
            return Err(InferenceError::Configuration("Dimension must be positive".into()));
        }

        // Why 2.38/sqrt(d)? Theoretical optimal for Gaussian posteriors
        let scale = 2.38 / (dim as f64).sqrt();

        debug!(dim, scale, "Creating multivariate proposal");

        Ok(Self {
            dim,
            mean: ParameterVector::zeros(dim),
            covariance: CovarianceMatrix::identity(dim),
            n_samples: 0,
            scale,
            temp_vector: ParameterVector::zeros(dim),
        })
    }

    /// Generate a sample from the proposal distribution.
    ///
    /// # Algorithm
    ///
    /// 1. Generate z ~ N(0, I)
    /// 2. Transform: x' = current + scale * L * z
    ///
    /// Where L is the Cholesky factor of the covariance.
    ///
    /// # Errors
    ///
    /// Returns error if dimension mismatch or Cholesky decomposition fails.
    #[instrument(level = "trace", skip_all, fields(dim = self.dim))]
    pub fn sample(
        &mut self,
        current: &ParameterVectorView,
        rng: &mut fastrand::Rng,
    ) -> Result<ParameterVector, InferenceError> {
        if current.dim() != self.dim {
            return Err(InferenceError::Configuration(
                format!("Dimension mismatch: expected {}, got {}", self.dim, current.dim()).into(),
            ));
        }

        // Generate standard normal vector
        trace!("Generating standard normal vector");
        for i in 0..self.dim {
            if let Some(elem) = self.temp_vector.get_mut(i) {
                *elem = normal(0.0, 1.0).sample(rng);
            }
        }

        // Apply transformation: result = current + scale * L * z
        let mut result = ParameterVector::zeros(self.dim);

        // First: result = L * z
        // Check if we're using packed format (SmallCovariance)
        let is_small = matches!(&self.covariance, CovarianceMatrix::Small(_));

        // Get Cholesky factor
        let cholesky = self.covariance.cholesky_factor()?;

        if is_small {
            apply_lower_triangular_packed(cholesky, self.temp_vector.as_slice(), result.as_mut_slice(), self.dim);
        } else {
            apply_lower_triangular(cholesky, &self.temp_vector, &mut result, self.dim);
        }

        // Then: result = current + scale * result
        axpy(1.0, current.as_slice(), self.scale, &mut result);

        trace!("Generated proposal");
        Ok(result)
    }

    /// Update covariance estimate using Welford's online algorithm.
    ///
    /// Why Welford's? Numerically stable even with many samples, single pass.
    ///
    /// # Errors
    ///
    /// Returns error if dimension mismatch.
    #[instrument(level = "trace", skip_all, fields(n_samples = self.n_samples))]
    pub fn update(&mut self, sample: &ParameterVectorView) -> Result<(), InferenceError> {
        if sample.dim() != self.dim {
            return Err(InferenceError::Configuration(
                format!("Dimension mismatch: expected {}, got {}", self.dim, sample.dim()).into(),
            ));
        }

        self.n_samples = self.n_samples.saturating_add(1);
        let n = self.n_samples as f64;

        if self.n_samples == 1 {
            // First sample: just copy
            self.mean.clone_from_slice(sample.as_slice());
        } else {
            // Welford's update
            // old_mean = mean
            self.temp_vector.clone_from_slice(&self.mean);

            // mean = ((n-1) * mean + sample) / n
            scale((n - 1.0) / n, &mut self.mean);
            axpy(1.0 / n, sample.as_slice(), 1.0, &mut self.mean);

            if self.n_samples > 1 {
                // Update covariance
                // diff_old = sample - old_mean
                let mut diff_old = ParameterVector::zeros(self.dim);
                copy(sample.as_slice(), &mut diff_old);
                axpy(-1.0, &self.temp_vector, 1.0, &mut diff_old);

                // diff_new = sample - new_mean
                let mut diff_new = ParameterVector::zeros(self.dim);
                copy(sample.as_slice(), &mut diff_new);
                axpy(-1.0, &self.mean, 1.0, &mut diff_new);

                // C = ((n-2) * C + diff_old * diff_new') / (n-1)
                let scale_old = (n - 2.0) / (n - 1.0);
                let scale_new = 1.0 / (n - 1.0);

                // Scale existing covariance
                match &mut self.covariance {
                    CovarianceMatrix::Small(c) => {
                        // For packed format, scale all elements
                        for elem in &mut c.data {
                            *elem *= scale_old;
                        }
                        c.update(&diff_old, scale_new);
                    }
                    CovarianceMatrix::Large(c) => {
                        for elem in &mut c.data {
                            *elem *= scale_old;
                        }
                        c.update(&diff_old, scale_new);
                    }
                }

                // Add regularization
                self.covariance.add_regularization(self.covariance.epsilon());

                // Log progress occasionally
                if self.n_samples % 100 == 0 {
                    trace!(n_samples = self.n_samples, "Covariance matrix updated");
                }
            }
        }

        Ok(())
    }

    /// Get the optimal acceptance rate target.
    #[allow(clippy::unused_self)] // Consistent API even if not using self
    pub const fn target_acceptance_rate(&self) -> f64 {
        0.234 // Optimal for Gaussian targets
    }
}
#[cfg(test)]
mod tests {
    #![allow(clippy::indexing_slicing, clippy::unwrap_used)]
    use super::*;

    #[test]
    fn test_multivariate_proposal_creation() {
        let proposal = MultivariateProposal::new(3).unwrap();
        assert_eq!(proposal.dim, 3);
    }

    #[test]
    fn test_multivariate_sampling() {
        let mut proposal = MultivariateProposal::new(2).unwrap();
        let current = ParameterVector::from_slice(&[1.0, 2.0]);
        let current_view = ParameterVectorView::new(&current);
        let mut rng = fastrand::Rng::with_seed(42);

        let sample = proposal.sample(&current_view, &mut rng).unwrap();
        assert_eq!(sample.dim(), 2);

        // Should be different from current (with high probability)
        assert!((sample[0] - 1.0).abs() > 1e-10 || (sample[1] - 2.0).abs() > 1e-10);
    }

    #[test]
    fn test_covariance_update() {
        let mut proposal = MultivariateProposal::new(2).unwrap();

        // Add samples that should create correlation
        for i in 0..100 {
            let sample = vec![f64::from(i), 2.0 * f64::from(i)];
            let view = ParameterVectorView::new(&sample);
            proposal.update(&view).unwrap();
        }

        // Mean should be approximately [49.5, 99]
        assert!((proposal.mean[0] - 49.5).abs() < 1.0);
        assert!((proposal.mean[1] - 99.0).abs() < 2.0);
    }
}
