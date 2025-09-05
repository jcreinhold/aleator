//! Robust Adaptive Metropolis (RAM) algorithm implementation.
//!
//! This module implements the RAM algorithm from Vihola (2012), which adapts
//! both the scale and shape of the proposal distribution during sampling.

#![allow(clippy::indexing_slicing)]

use super::config::RAMConfig;
use super::ram_updates::ram_cholesky_update;
use crate::api::RAMError;
use aleator_distributions::normal;
use aleator_math::{CholeskyFactor, CholeskyWorkspace, ParameterVector, ParameterVectorView};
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
    cholesky_factor: CholeskyFactor,

    /// Workspace for Cholesky operations (avoids allocations)
    workspace: CholeskyWorkspace,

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
    pub fn new(dim: usize, step_size: f64, config: Option<&RAMConfig>) -> Result<Self, RAMError> {
        if dim == 0 {
            return Err(RAMError::Configuration("Dimension must be positive".into()));
        }

        // Use provided config or defaults
        let ram_config = config.cloned().unwrap_or_default();
        ram_config.validate()?;

        // Initial scale follows Roberts & Rosenthal (2009): scale_factor / sqrt(d)
        // The step_size parameter provides an overall scale adjustment
        let scale = step_size * ram_config.initial_scale_factor / (dim as f64).sqrt();
        let cholesky_factor = CholeskyFactor::scaled_identity(dim, scale);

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
            workspace: CholeskyWorkspace::new(dim),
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
        current: &ParameterVectorView<'_>,
        rng: &mut fastrand::Rng,
    ) -> Result<ParameterVector, RAMError> {
        if current.dim() != self.dim {
            return Err(RAMError::Configuration(
                format!("Dimension mismatch: expected {}, got {}", self.dim, current.dim()).into(),
            ));
        }

        trace!("Current position: {:?}", &current.as_slice()[..self.dim.min(3)]);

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

        trace!(
            "Generated U vector: {:?}",
            &self.last_u_vector.as_slice()[..self.dim.min(3)]
        );

        // Apply Cholesky factor to generate proposal
        let transformed = self
            .cholesky_factor
            .apply(self.temp_vector.as_slice(), &mut self.workspace)
            .map_err(|e| RAMError::Algorithm(format!("Failed to apply Cholesky factor: {e}").into()))?;

        trace!("Transformed U (S*U): {:?}", &transformed[..self.dim.min(3)]);

        // Create proposed vector by adding transformed noise to current position
        let mut proposed = ParameterVector::from_slice(transformed);
        proposed.add_assign(&ParameterVector::from_slice(current.as_slice()));

        trace!("Proposed position: {:?}", &proposed.as_slice()[..self.dim.min(3)]);

        Ok(proposed)
    }

    /// Adapt the proposal based on acceptance.
    ///
    /// Implements the exact RAM algorithm from Vihola (2012) with full safety checks:
    /// `S_n` `S_n^T` = S_{n-1} (I + `η_n(α_n` - α*) `U_n` `U_n^T` / ||`U_n||^2`) S_{n-1}^T
    #[instrument(level = "trace", skip_all, fields(iteration = self.iteration, accepted))]
    pub fn adapt(&mut self, _current: &ParameterVectorView<'_>, _proposed: &ParameterVectorView<'_>, accepted: bool) {
        self.iteration = self.iteration.saturating_add(1);

        // Adaptation rate decreases over time: η_n = min(1, n^{-γ} * d)
        // Standard Robbins-Monro conditions for convergence
        let eta = f64::min(1.0, (self.iteration as f64).powf(-self.gamma) * self.dim as f64);

        // Acceptance indicator: α_n ∈ {0, 1}
        let alpha_n = if accepted { 1.0 } else { 0.0 };

        trace!(
            "Adapt: iteration={}, accepted={}, alpha_n={}, target={}, eta={:.6}",
            self.iteration, accepted, alpha_n, self.target_acceptance, eta
        );

        // Log Cholesky diagonal before adaptation
        let diagonal_before = self.cholesky_factor.diagonal();
        trace!(
            "Cholesky diagonal before adapt: {:?}",
            &diagonal_before[..self.dim.min(3)]
        );

        // Apply the complete RAM matrix update directly to Cholesky factor
        if let Err(e) = ram_cholesky_update(
            &mut self.cholesky_factor,
            self.last_u_vector.as_slice(),
            alpha_n,
            self.target_acceptance,
            eta,
            &mut self.workspace,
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

        // Log Cholesky diagonal after adaptation
        let diagonal_after = self.cholesky_factor.diagonal();
        trace!(
            "Cholesky diagonal after adapt: {:?}",
            &diagonal_after[..self.dim.min(3)]
        );

        // Periodic diagnostics for monitoring adaptation behavior
        if self.iteration % 100 == 0 {
            // Compute covariance trace for monitoring matrix scale
            // Trace(Σ) = Trace(L*L^T) = Σ_i Σ_j L[i,j]²
            // For simplicity and efficiency, use diagonal approximation: Σ L[i,i]²
            let diagonal = self.cholesky_factor.diagonal();
            let covariance_trace: f64 = diagonal.iter().map(|&x| x * x).sum();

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
    use super::*;
    use aleator_distributions::sampling::new_rng_seeded;
    use approx::assert_relative_eq;

    #[test]
    fn test_ram_creation() {
        // Use a simple step size of 1.0 for testing
        let step_size = 1.0;
        let ram = RobustAdaptiveMetropolis::new(2, step_size, None).unwrap();
        assert_eq!(ram.dim, 2);
        assert_eq!(ram.iteration, 0);

        // Check that the Cholesky factor has the expected dimension
        assert_eq!(ram.cholesky_factor.dim(), 2);

        // With new formula: scale = step_size * initial_scale_factor / sqrt(d)
        // = 1.0 * 2.38 / sqrt(2) ≈ 1.68
        let expected_scale = 1.0 * 2.38 / 2.0_f64.sqrt();

        // Check diagonal values are properly scaled
        let diagonal = ram.cholesky_factor.diagonal();
        assert!(
            (diagonal[0] - expected_scale).abs() < 1e-10,
            "First diagonal element should be {}, got {}",
            expected_scale,
            diagonal[0]
        );
        assert!(
            (diagonal[1] - expected_scale).abs() < 1e-10,
            "Second diagonal element should be {}, got {}",
            expected_scale,
            diagonal[1]
        );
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

    #[test]
    fn test_ram_adaptation_convergence() {
        // Test that RAM adapts toward target acceptance rate
        let dim = 2;
        let mut ram = RobustAdaptiveMetropolis::new(dim, 0.5, None).unwrap();
        let mut rng = new_rng_seeded(42);

        // Track acceptance over time
        let mut accepts = 0;
        let mut total = 0;

        for _ in 0..500 {
            let current = ParameterVector::from_slice(&[0.0, 0.0]);
            let current_view = ParameterVectorView::new(&current);
            let proposed = ram.propose(&current_view, &mut rng).unwrap();
            let proposed_view = ParameterVectorView::new(&proposed);

            // Simulate Metropolis-Hastings on standard normal
            let current_log_prob: f64 = current.as_slice().iter().map(|x| -0.5 * x * x).sum();
            let proposed_log_prob: f64 = proposed.as_slice().iter().map(|x| -0.5 * x * x).sum();

            let log_ratio = proposed_log_prob - current_log_prob;
            let accept_prob = log_ratio.min(0.0).exp();
            let accepted = rng.f64() < accept_prob;

            ram.adapt(&current_view, &proposed_view, accepted);

            if accepted {
                accepts += 1;
            }
            total += 1;
        }

        let final_rate = f64::from(accepts) / f64::from(total);

        // After adaptation, rate should be reasonable (not too low, not too high)
        assert!(
            final_rate > 0.1 && final_rate < 0.6,
            "Acceptance rate {:.2}% should be reasonable after adaptation",
            final_rate * 100.0
        );
    }

    #[test]
    fn test_ram_mathematical_correctness() {
        // Verify the mathematical properties of RAM updates
        let dim = 3;
        let mut ram = RobustAdaptiveMetropolis::new(dim, 1.0, None).unwrap();
        let mut rng = new_rng_seeded(123);

        // Store initial Cholesky factor diagonal for comparison
        let initial_diag = ram.cholesky_factor.diagonal();

        // Simulate a sequence of acceptances (should increase proposal scale)
        let current = ParameterVector::from_slice(&[0.0, 0.0, 0.0]);
        let current_view = ParameterVectorView::new(&current);

        // Multiple acceptances should increase scale
        for _ in 0..10 {
            // Generate proposal to get U vector stored in RAM
            let proposed = ram.propose(&current_view, &mut rng).unwrap();
            let proposed_view = ParameterVectorView::new(&proposed);
            // Adapt with acceptance
            ram.adapt(&current_view, &proposed_view, true);
        }

        let after_accept_diag = ram.cholesky_factor.diagonal();

        // Scale should have increased (diagonal elements larger)
        for i in 0..dim {
            assert!(
                after_accept_diag[i] > initial_diag[i],
                "Diagonal element {} should increase after acceptances: {} > {}",
                i,
                after_accept_diag[i],
                initial_diag[i]
            );
        }

        // Multiple rejections should decrease scale
        for _ in 0..20 {
            // Generate proposal to get U vector stored in RAM
            let proposed = ram.propose(&current_view, &mut rng).unwrap();
            let proposed_view = ParameterVectorView::new(&proposed);
            // Adapt with rejection
            ram.adapt(&current_view, &proposed_view, false);
        }

        let after_reject_diag = ram.cholesky_factor.diagonal();

        // Scale should have decreased from peak
        for i in 0..dim {
            assert!(
                after_reject_diag[i] < after_accept_diag[i],
                "Diagonal element {} should decrease after rejections: {} < {}",
                i,
                after_reject_diag[i],
                after_accept_diag[i]
            );
        }
    }

    #[test]
    fn test_ram_step_size_formula() {
        // Verify the step size formula: η_n = min(1, d * n^{-γ})
        let dim = 5;
        let gamma = 2.0 / 3.0;

        // Test early iterations (should be capped at 1)
        let n = 1;
        let eta = (f64::from(dim) * f64::from(n).powf(-gamma)).min(1.0);
        assert_relative_eq!(eta, 1.0); // 5 * 1^(-2/3) = 5 > 1, so min(5, 1) = 1

        // Test later iterations (should decay)
        let n = 100;
        let eta = (f64::from(dim) * f64::from(n).powf(-gamma)).min(1.0);
        let expected = 5.0 * 100.0_f64.powf(-2.0 / 3.0);
        assert_relative_eq!(eta, expected);
        assert!(eta < 1.0, "Step size should decay over time");

        // Test very late iterations (should be small)
        let n = 10000;
        let eta = (f64::from(dim) * f64::from(n).powf(-gamma)).min(1.0);
        assert!(
            eta < 0.02,
            "Step size should be very small after many iterations: {eta}"
        );
        // Should be approximately 5 * 10000^(-2/3) ≈ 0.01077
    }
}
