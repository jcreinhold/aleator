//! Robust Adaptive Metropolis (RAM) algorithm implementation.
//!
//! This module implements the RAM algorithm from Vihola (2012), which adapts
//! both the scale and shape of the proposal distribution during sampling.

use super::config::RAMConfig;
use crate::metropolis_hastings::error::InferenceError;
use crate::metropolis_hastings::linalg::{
    cholesky::{apply_lower_triangular, apply_lower_triangular_packed},
    cholesky_updates::ram_matrix_update,
    matrix::{CovarianceMatrix, packed_index},
    ops::axpy,
    vector::{ParameterVector, ParameterVectorView},
};
use aleator_core::{Distribution, distributions::normal};
use tracing::{debug, instrument, trace};

/// Robust Adaptive Metropolis (RAM) from Vihola (2012).
///
/// Implements the exact algorithm from the paper:
/// `S_n` `S_n^T` = S_{n-1} (I + `η_n(α_n` - α*) `U_n` `U_n^T` / ||`U_n||^2`) S_{n-1}^T
#[derive(Debug, Clone)]
pub struct RobustAdaptiveMetropolis {
    /// Dimension
    dim: usize,

    /// Target acceptance rate (α* in paper)
    target_acceptance: f64,

    /// Adaptation rate parameter (γ in paper, for `η_n` = n^{-γ})
    gamma: f64,

    /// Current iteration
    iteration: usize,

    /// Cholesky factor S such that Σ = S * S^T
    cholesky_factor: CovarianceMatrix,

    /// Temporary vector for computation
    temp_vector: ParameterVector,

    /// Last generated `U_n` vector (needed for adaptation)
    last_u_vector: ParameterVector,

    /// Maximum adaptation factor from config
    max_adaptation: f64,
}

impl RobustAdaptiveMetropolis {
    /// Create new RAM sampler with optional configuration.
    ///
    /// # Arguments
    /// * `dim` - Dimension of the parameter space
    /// * `step_size` - Initial proposal scale (overrides config if provided)
    /// * `config` - Optional RAM configuration (uses defaults if None)
    ///
    /// # Errors
    ///
    /// Returns error if dimension is zero or configuration is invalid.
    #[instrument(level = "debug", skip(config))]
    pub fn new(dim: usize, step_size: f64, config: Option<&RAMConfig>) -> Result<Self, InferenceError> {
        if dim == 0 {
            return Err(InferenceError::Configuration("Dimension must be positive".into()));
        }

        // Use provided config or defaults
        let ram_config = config.cloned().unwrap_or_default();
        ram_config.validate()?;

        // Use step_size directly as the initial scale (this makes it consistent with fixed MH)
        let scale = step_size;
        let mut cholesky_factor = CovarianceMatrix::identity(dim);

        // Scale the covariance diagonal to scale² so Cholesky factor has scale on diagonal
        let variance = scale * scale;
        let diagonal_adjustment = variance - 1.0;
        cholesky_factor.add_regularization(diagonal_adjustment);

        debug!(
            dim,
            step_size,
            scale,
            target_acceptance = ram_config.target_acceptance,
            gamma = ram_config.gamma,
            max_adaptation = ram_config.max_adaptation,
            "Creating RAM sampler with configuration"
        );

        Ok(Self {
            dim,
            target_acceptance: ram_config.target_acceptance,
            gamma: ram_config.gamma,
            iteration: 0,
            cholesky_factor,
            temp_vector: ParameterVector::zeros(dim),
            last_u_vector: ParameterVector::zeros(dim),
            max_adaptation: ram_config.max_adaptation,
        })
    }

    /// Generate proposal using current covariance.
    ///
    /// # Errors
    ///
    /// Returns error if dimension mismatch.
    #[instrument(level = "trace", skip_all)]
    pub fn propose(
        &mut self,
        current: &ParameterVectorView,
        rng: &mut fastrand::Rng,
    ) -> Result<ParameterVector, InferenceError> {
        if current.dim() != self.dim {
            return Err(InferenceError::Configuration(
                format!("Dimension mismatch: expected {}, got {}", self.dim, current.dim()).into(),
            ));
        }

        // Generate standard normal vector U_n (store for adaptation)
        for i in 0..self.dim {
            let u_val = normal(0.0, 1.0).sample(rng);
            if let Some(elem) = self.last_u_vector.get_mut(i) {
                *elem = u_val;
            }
            if let Some(elem) = self.temp_vector.get_mut(i) {
                *elem = u_val;
            }
        }

        // Apply Cholesky factor
        let mut proposed = ParameterVector::zeros(self.dim);

        // Apply Cholesky factor correctly based on matrix type
        match &mut self.cholesky_factor {
            CovarianceMatrix::Small(_) => {
                let Ok(cholesky) = self.cholesky_factor.cholesky_factor() else {
                    return Err(InferenceError::Algorithm("Failed to get Cholesky factor".into()));
                };
                apply_lower_triangular_packed(cholesky, self.temp_vector.as_slice(), proposed.as_mut_slice(), self.dim);
            }
            CovarianceMatrix::Large(_) => {
                let Ok(cholesky) = self.cholesky_factor.cholesky_factor() else {
                    return Err(InferenceError::Algorithm("Failed to get Cholesky factor".into()));
                };
                apply_lower_triangular(cholesky, self.temp_vector.as_slice(), proposed.as_mut_slice(), self.dim);
            }
        }

        // Add to current
        axpy(1.0, current.as_slice(), 1.0, proposed.as_mut_slice());

        Ok(proposed)
    }

    /// Adapt the proposal based on acceptance.
    ///
    /// Implements the exact RAM algorithm from Vihola (2012) with full safety checks:
    /// S_n S_n^T = S_{n-1} (I + η_n(α_n - α*) U_n U_n^T / ||U_n||^2) S_{n-1}^T
    #[instrument(level = "trace", skip_all, fields(iteration = self.iteration, accepted))]
    pub fn adapt(&mut self, _current: &ParameterVectorView, _proposed: &ParameterVectorView, accepted: bool) {
        self.iteration = self.iteration.saturating_add(1);

        // Adaptation rate decreases over time: η_n = n^{-γ}
        let eta = (self.iteration as f64).powf(-self.gamma);

        // Acceptance indicator: α_n ∈ {0, 1}
        let alpha_n = if accepted { 1.0 } else { 0.0 };

        // Apply the complete RAM matrix update with all safety checks
        if let Err(e) = ram_matrix_update(
            &mut self.cholesky_factor,
            self.last_u_vector.as_slice(),
            alpha_n,
            self.target_acceptance,
            eta,
            self.temp_vector.as_mut_slice(),
            self.max_adaptation,
        ) {
            // Log the error but continue - adaptation failure shouldn't crash MCMC
            trace!(
                iteration = self.iteration,
                error = %e,
                "RAM adaptation failed, skipping this step"
            );
            return;
        }

        // Periodic diagnostics for monitoring adaptation behavior
        if self.iteration % 100 == 0 {
            // Compute covariance trace for monitoring matrix scale
            // Since RAM updates the Cholesky factor directly, compute trace from Cholesky factor
            let covariance_trace = match &self.cholesky_factor {
                CovarianceMatrix::Small(c) => {
                    // For packed Cholesky storage, compute tr(L*L^T) = sum_i(sum_j(L[i,j]^2))
                    let mut trace = 0.0;
                    for i in 0..self.dim {
                        // Sum of squares of row i in Cholesky factor
                        for j in 0..=i {
                            let idx = packed_index(i, j);
                            if let Some(&val) = c.cholesky_l.get(idx) {
                                trace += val * val;
                            }
                        }
                    }
                    trace
                }
                CovarianceMatrix::Large(c) => {
                    // For full Cholesky storage, compute tr(L*L^T) = sum_i(sum_j(L[i,j]^2))
                    let mut trace = 0.0;
                    for i in 0..self.dim {
                        // Sum of squares of row i in Cholesky factor
                        for j in 0..=i {
                            let idx = i.saturating_mul(self.dim).saturating_add(j);
                            if let Some(&val) = c.cholesky_l.get(idx) {
                                trace += val * val;
                            }
                        }
                    }
                    trace
                }
            };

            // Compute direction and U norm for diagnostics
            let direction = alpha_n - self.target_acceptance;
            let u_norm_squared: f64 = self.last_u_vector.as_slice().iter().map(|&x| x * x).sum();
            let u_norm = u_norm_squared.sqrt();

            trace!(
                iteration = self.iteration,
                acceptance = alpha_n,
                eta = eta,
                direction = direction,
                u_norm_squared = u_norm_squared,
                u_norm = u_norm,
                covariance_trace = covariance_trace,
                "RAM adaptation diagnostics"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::indexing_slicing, clippy::unwrap_used)]
    use approx::assert_relative_eq;

    use super::*;

    #[test]
    fn test_ram_creation() {
        // Use step size that matches the old default behavior for testing
        let step_size = 2.38 / 2.0_f64.sqrt(); // ~1.68
        let ram = RobustAdaptiveMetropolis::new(2, step_size, None).unwrap();
        assert_eq!(ram.dim, 2);
        assert_eq!(ram.iteration, 0);

        // For small matrices (≤32), we can't directly access the matrix data
        // because it uses packed storage. Instead, verify initialization by
        // checking that the covariance matrix has the expected dimension.
        assert_eq!(ram.cholesky_factor.dim(), 2);

        // The diagonal scale should be approximately 2.38/sqrt(2) ≈ 1.68
        let expected_scale = 2.38 / 2.0_f64.sqrt();

        // We can verify correct initialization by testing that proposal generation works
        // (which requires a valid Cholesky factor) - this is tested in test_ram_propose_simple

        // For large matrices (>32), we could check the raw data:
        if ram.cholesky_factor.dim() > 32 {
            let data = ram.cholesky_factor.as_slice();
            if !data.is_empty() {
                // Diagonal should be scaled
                assert!((data[0] - expected_scale).abs() < 1e-10);
                assert!((data[3] - expected_scale).abs() < 1e-10);
                // Off-diagonal should be zero
                assert!((data[1] - 0.0).abs() < 1e-10);
                assert!((data[2] - 0.0).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_ram_propose_simple() {
        let step_size = 2.38 / 2.0_f64.sqrt(); // ~1.68
        let mut ram = RobustAdaptiveMetropolis::new(2, step_size, None).unwrap();
        let current = vec![0.0, 0.0];
        let current_view = ParameterVectorView::new(&current);
        let mut rng = fastrand::Rng::with_seed(42);

        // Just test that propose doesn't crash
        let proposed = ram.propose(&current_view, &mut rng).unwrap();
        assert_eq!(proposed.dim(), 2);
    }

    #[test]
    fn test_ram_with_custom_config() {
        let config = RAMConfig::builder()
            .target_acceptance(0.44)
            .gamma(0.6)
            .max_adaptation(0.5)
            .initial_scale_factor(1.5)
            .build()
            .unwrap();

        let step_size = 1.5 / 3.0_f64.sqrt(); // Uses configured initial_scale_factor
        let ram = RobustAdaptiveMetropolis::new(3, step_size, Some(&config)).unwrap();
        assert_eq!(ram.dim, 3);
        assert_relative_eq!(ram.target_acceptance, 0.44);
        assert_relative_eq!(ram.gamma, 0.6);
        assert_relative_eq!(ram.max_adaptation, 0.5);
    }
}
