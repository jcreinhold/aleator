//! Dual averaging algorithm for adaptive step size tuning.
//!
//! Implements Nesterov's primal-dual averaging method for optimizing step size
//! toward target acceptance rate. Based on Hoffman & Gelman (2014) with proven
//! convergence properties.

use crate::nuts::error::{NutsError, NutsResult};

/// Dual averaging algorithm for adaptive step size tuning.
///
/// This implements Algorithm 6 from Hoffman & Gelman (2014) for automatically
/// tuning the step size during NUTS warmup to achieve a target acceptance rate.
/// The algorithm uses dual averaging to balance exploration (large steps) with
/// acceptance (small steps) by maintaining running averages of acceptance errors.
#[derive(Clone, Debug)]
pub struct DualAveraging {
    /// Target acceptance probability δ (typically 0.8 for NUTS)
    target_accept_prob: f64,
    /// Dual averaging parameter γ (controls step size adaptation rate)
    gamma: f64,
    /// Regularization parameter t₀ (stabilizes early iterations)
    t0: f64,
    /// Forgetting rate κ (controls averaging window decay)
    kappa: f64,
    /// Log of initial step size guess μ (biased upward from μ = log(10ε₀))
    log_step_size_bar: f64,
    /// Current iteration number (starts at 0)
    iteration: usize,
    /// Running average of subgradients (NumPyro style)
    g_avg: f64,
    /// Running average of log step size (shrunk toward `log_step_size_bar`)
    log_step_size_avg: f64,
}

impl DualAveraging {
    /// Create new dual averaging instance with custom parameters.
    ///
    /// # Arguments
    /// * `initial_step_size` - Initial guess for step size ε₀
    /// * `target_accept_prob` - Target acceptance probability δ (typically 0.8)
    /// * `gamma` - Dual averaging parameter (typically 0.05)
    /// * `t0` - Regularization parameter (typically 10.0)
    /// * `kappa` - Forgetting rate (typically 0.75)
    ///
    /// # Returns
    /// New `DualAveraging` instance ready for adaptation.
    ///
    /// # Errors
    /// Returns error if parameters are invalid (negative step size, invalid probability ranges).
    pub fn new(initial_step_size: f64, target_accept_prob: f64, gamma: f64, t0: f64, kappa: f64) -> NutsResult<Self> {
        if initial_step_size <= 0.0 {
            return Err(NutsError::InvalidStepSize {
                step_size: initial_step_size,
            });
        }
        if !(0.0..=1.0).contains(&target_accept_prob) {
            return Err(NutsError::InvalidConfiguration {
                message: format!("target_accept_prob must be in [0,1], got {target_accept_prob}"),
            });
        }
        if gamma <= 0.0 {
            return Err(NutsError::InvalidConfiguration {
                message: format!("gamma must be positive, got {gamma}"),
            });
        }
        if t0 <= 0.0 {
            return Err(NutsError::InvalidConfiguration {
                message: format!("t0 must be positive, got {t0}"),
            });
        }
        if !(0.0..=1.0).contains(&kappa) {
            return Err(NutsError::InvalidConfiguration {
                message: format!("kappa must be in [0,1], got {kappa}"),
            });
        }

        // Apply upward bias to prevent step size from crashing to zero
        // Following Stan's approach: mu = log(10 * initial_step_size)
        let log_step_size_bar = 10.0f64.ln() + initial_step_size.ln();

        Ok(Self {
            target_accept_prob,
            gamma,
            t0,
            kappa,
            log_step_size_bar,
            iteration: 0,
            g_avg: 0.0,
            log_step_size_avg: log_step_size_bar,
        })
    }

    /// Update step size based on acceptance probability.
    ///
    /// Implements NumPyro's dual averaging approach:
    /// 1. Update weighted average: g_avg = (1 - 1/(t+t₀)) * g_avg + g/(t+t₀)
    /// 2. Compute step size: x_t = μ - √t/γ * g_avg
    /// 3. Update average: x̄_t = (1-η_t) * x̄_{t-1} + η_t * x_t
    ///
    /// # Arguments
    /// * `accept_prob` - Acceptance probability from current iteration
    ///
    /// # Returns
    /// Tuple of (`current_step_size`, `averaged_step_size`)
    ///
    /// # Errors
    /// Returns error if step size grows too large (> 1e7), indicating improper posterior
    pub fn update(&mut self, accept_prob: f64) -> NutsResult<(f64, f64)> {
        self.iteration = self.iteration.saturating_add(1);
        let t = self.iteration as f64;

        // Compute subgradient (error signal)
        let g = self.target_accept_prob - accept_prob;

        // Update weighted running average of subgradients (NumPyro style)
        // g_avg = (1 - 1/(t+t₀)) * g_avg + g/(t+t₀)
        let weight = 1.0 / (t + self.t0);
        self.g_avg = (1.0 - weight) * self.g_avg + weight * g;

        // Compute current step size: x_t = μ - √t/γ * g_avg
        let log_step_size = self.log_step_size_bar - (t.sqrt() / self.gamma) * self.g_avg;

        // Update running average: x̄_t = (1-η_t) * x̄_{t-1} + η_t * x_t
        let eta = t.powf(-self.kappa);
        self.log_step_size_avg = (1.0 - eta) * self.log_step_size_avg + eta * log_step_size;

        // Check for extreme step sizes following Stan's approach
        // Stan throws an error when step size exceeds 1e7, indicating improper posterior
        let max_log_step_size = (1e7_f64).ln(); // Stan's maximum: 1e7

        let current_step_size = log_step_size.exp();
        let avg_step_size = self.log_step_size_avg.exp();

        // Check if step size has grown too large (Stan's approach)
        if log_step_size > max_log_step_size {
            return Err(NutsError::InvalidConfiguration {
                message: format!(
                    "Step size grew too large ({:.2e}). This typically indicates an improper posterior. \
                     Please check your model specification.",
                    current_step_size
                ),
            });
        }

        if self.log_step_size_avg > max_log_step_size {
            return Err(NutsError::InvalidConfiguration {
                message: format!(
                    "Average step size grew too large ({:.2e}). This typically indicates an improper posterior. \
                     Please check your model specification.",
                    avg_step_size
                ),
            });
        }

        Ok((current_step_size, avg_step_size))
    }

    /// Get current adapted step size for use after warmup.
    ///
    /// Returns the shrunk step size estimate `ε̄_t` which is used as the
    /// final step size after adaptation completes, with bounds applied
    /// to prevent numerical issues.
    pub fn final_step_size(&self) -> f64 {
        // Apply same bounds as in update() to ensure consistency
        // Stan doesn't enforce a minimum, only checks for 0 and has max of 1e7
        let max_log_step_size = (1e7_f64).ln(); // Stan's maximum: 1e7
        let bounded_log_step_size = self.log_step_size_avg.min(max_log_step_size);
        bounded_log_step_size.exp()
    }

    /// Reset adapter for new adaptation window.
    ///
    /// # Arguments
    /// * `new_initial_step_size` - New initial step size guess
    ///
    /// # Errors
    /// Returns error if the new step size is not positive.
    pub fn reset(&mut self, new_initial_step_size: f64) -> NutsResult<()> {
        if new_initial_step_size <= 0.0 {
            return Err(NutsError::InvalidStepSize {
                step_size: new_initial_step_size,
            });
        }

        self.log_step_size_bar = (10.0 * new_initial_step_size).ln();
        self.iteration = 0;
        self.g_avg = 0.0;
        self.log_step_size_avg = self.log_step_size_bar;
        Ok(())
    }

    /// Get current iteration count.
    pub const fn iteration(&self) -> usize {
        self.iteration
    }

    /// Get current average subgradient for diagnostics.
    pub const fn g_avg(&self) -> f64 {
        self.g_avg
    }

    /// Get target acceptance probability.
    pub const fn target_accept_prob(&self) -> f64 {
        self.target_accept_prob
    }
}

/// Default parameters from Hoffman & Gelman (2014) and Stan implementation.
///
/// These values are proven to work well across a wide range of problems:
/// - δ = 0.8: Target acceptance rate balances exploration vs acceptance
/// - γ = 0.05: Conservative adaptation rate prevents instability
/// - t₀ = 10.0: Stabilizes early iterations
/// - κ = 0.75: Balances recent vs historical step size information
impl Default for DualAveraging {
    fn default() -> Self {
        // These parameters are proven to work well and are validated as safe
        let log_step_size_bar = (10.0_f64 * 1.0_f64).ln(); // μ = log(10 * ε₀) with bias

        Self {
            target_accept_prob: 0.8,
            gamma: 0.05,
            t0: 10.0,
            kappa: 0.75,
            log_step_size_bar,
            iteration: 0,
            g_avg: 0.0,
            log_step_size_avg: log_step_size_bar,
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing, clippy::arithmetic_side_effects)]
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_dual_averaging_creation() {
        let da = DualAveraging::new(1.0, 0.8, 0.05, 10.0, 0.75).unwrap();
        assert_relative_eq!(da.target_accept_prob(), 0.8);
        assert_eq!(da.iteration(), 0);
        assert!(da.final_step_size() > 0.0); // Should be positive
    }

    #[test]
    fn test_dual_averaging_invalid_params() {
        assert!(DualAveraging::new(-1.0, 0.8, 0.05, 10.0, 0.75).is_err());
        assert!(DualAveraging::new(1.0, 1.5, 0.05, 10.0, 0.75).is_err());
        assert!(DualAveraging::new(1.0, 0.8, -0.05, 10.0, 0.75).is_err());
        assert!(DualAveraging::new(1.0, 0.8, 0.05, -10.0, 0.75).is_err());
        assert!(DualAveraging::new(1.0, 0.8, 0.05, 10.0, 1.5).is_err());
    }

    #[test]
    fn test_dual_averaging_update() {
        let mut da = DualAveraging::new(1.0, 0.8, 0.05, 10.0, 0.75).unwrap();

        // Test high acceptance rate - should try to increase step size
        let (current, _averaged) = da.update(0.95).unwrap();
        assert!(current > 1.0, "Step size should increase with high acceptance rate");
        assert_eq!(da.iteration(), 1);

        // Test low acceptance rate - should decrease step size
        let (current2, _) = da.update(0.3).unwrap();
        assert!(current2 < current, "Step size should decrease with low acceptance");
        assert_eq!(da.iteration(), 2);
    }

    #[test]
    fn test_dual_averaging_convergence() {
        let mut da = DualAveraging::new(1.0, 0.8, 0.05, 10.0, 0.75).unwrap();

        // Simulate consistent acceptance rate at target
        for _ in 0..100 {
            da.update(0.8).unwrap();
        }

        // Step size should stabilize near reasonable value
        let final_step_size = da.final_step_size();
        assert!(
            (0.1..=10.0).contains(&final_step_size),
            "Final step size {final_step_size} should be reasonable"
        );
    }

    #[test]
    fn test_dual_averaging_reset() {
        let mut da = DualAveraging::new(1.0, 0.8, 0.05, 10.0, 0.75).unwrap();

        // Update a few times
        da.update(0.5).unwrap();
        da.update(0.9).unwrap();
        assert_eq!(da.iteration(), 2);

        // Reset and verify state
        da.reset(2.0).unwrap();
        assert_eq!(da.iteration(), 0);
        assert!(da.final_step_size() > 0.0); // Should be positive
        assert_relative_eq!(da.g_avg(), 0.0, epsilon = 1e-10);

        // Invalid reset should fail
        assert!(da.reset(-1.0).is_err());
    }

    #[test]
    fn test_default_dual_averaging() {
        let da = DualAveraging::default();
        assert_relative_eq!(da.target_accept_prob(), 0.8);
        assert_eq!(da.iteration(), 0);
    }

    #[test]
    fn test_step_size_explosion_detection() {
        use tracing::{debug, info};
        use tracing_subscriber;

        // Set up subscriber for this test
        let _guard = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::DEBUG)
            .with_test_writer()
            .try_init();

        // Test that we detect when step size grows too large
        let mut da = DualAveraging::new(1e6, 0.8, 0.05, 10.0, 0.75).unwrap(); // Start with large step size

        info!("Starting step size: {:.2e}", da.final_step_size());

        // Very high acceptance should cause step size to explode
        for i in 0..50 {
            match da.update(0.99) {
                Ok((current, avg)) => {
                    debug!("Iteration {}: current={:.2e}, avg={:.2e}", i, current, avg);
                    if i > 40 {
                        // If we've gone 40+ iterations without explosion, something's wrong
                        debug!("Step size isn't exploding as expected");
                    }
                    continue;
                }
                Err(e) => {
                    // Should get an error about step size being too large
                    info!("Got expected error at iteration {}: {}", i, e);
                    assert!(e.to_string().contains("Step size grew too large"));
                    assert!(e.to_string().contains("improper posterior"));
                    return; // Test passed
                }
            }
        }

        panic!("Expected step size explosion error but didn't get one");
    }
}
