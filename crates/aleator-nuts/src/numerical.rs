//! Robust model evaluation for NUTS sampling.
//!
//! This module provides defensive evaluation of log probability models
//! to prevent crashes from non-finite values (NaN, ±∞) that can occur
//! during sampling. It includes gradient clipping and graceful handling
//! of numerical edge cases.

use crate::{
    dynamics::{LogProbabilityModel, ModelEvaluation},
    error::{NutsError, NutsResult},
};
use aleator_linalg::ParameterVector;
use tracing::warn;

/// Robust evaluator for safe model evaluation.
///
/// Wraps model evaluation with defensive checks to prevent numerical
/// failures that commonly occur in production Bayesian models.
#[derive(Debug, Clone)]
pub struct RobustEvaluator {
    /// Maximum allowed gradient norm before clipping
    max_gradient_norm: f64,
    /// Value to return for non-finite log probabilities
    non_finite_log_prob: f64,
}

impl RobustEvaluator {
    /// Create new robust evaluator with default settings.
    ///
    /// Default settings:
    /// - `max_gradient_norm`: 1e8 (prevents extreme gradients)
    /// - `non_finite_log_prob`: -1e100 (extremely low but finite)
    pub const fn new() -> Self {
        Self {
            max_gradient_norm: 1e8,
            non_finite_log_prob: -1e100,
        }
    }

    /// Create robust evaluator with custom settings.
    ///
    /// # Arguments
    ///
    /// * `max_gradient_norm` - Maximum gradient norm before clipping
    /// * `non_finite_log_prob` - Value for non-finite log probabilities
    ///
    /// # Returns
    ///
    /// Configured robust evaluator
    ///
    /// # Errors
    ///
    /// Returns error if parameters are invalid
    pub fn with_settings(max_gradient_norm: f64, non_finite_log_prob: f64) -> NutsResult<Self> {
        if max_gradient_norm <= 0.0 {
            return Err(NutsError::InvalidConfiguration {
                message: "max_gradient_norm must be positive".to_string(),
            });
        }
        if non_finite_log_prob >= 0.0 {
            return Err(NutsError::InvalidConfiguration {
                message: "non_finite_log_prob must be negative".to_string(),
            });
        }
        Ok(Self {
            max_gradient_norm,
            non_finite_log_prob,
        })
    }

    /// Evaluate model safely with non-finite value handling.
    ///
    /// This method:
    /// 1. Checks position for non-finite values before evaluation
    /// 2. Evaluates the model
    /// 3. Handles non-finite log probabilities
    /// 4. Clips extreme gradients
    /// 5. Logs warnings for debugging
    ///
    /// # Arguments
    ///
    /// * `model` - Log probability model to evaluate
    /// * `position` - Parameter values to evaluate at
    ///
    /// # Returns
    ///
    /// Tuple of (`log_prob`, gradient) with non-finite values handled
    ///
    /// # Errors
    ///
    /// Returns error only for unrecoverable failures
    pub fn evaluate_safely(
        &self,
        model: &dyn LogProbabilityModel,
        position: &ParameterVector,
    ) -> NutsResult<(f64, ParameterVector)> {
        // Check position components for non-finite values
        if !Self::is_position_finite(position) {
            warn!("Non-finite position values detected, returning extremely low log probability");
            return Ok((self.non_finite_log_prob, ParameterVector::zeros(position.dim())));
        }

        // Evaluate model
        let ModelEvaluation { log_prob, gradient, .. } = match model.evaluate(position) {
            Ok(result) => result,
            Err(e) => {
                warn!("Model evaluation failed: {}, returning safe values", e);
                return Ok((self.non_finite_log_prob, ParameterVector::zeros(position.dim())));
            }
        };

        // Handle non-finite log probability
        let safe_log_prob = if log_prob.is_finite() {
            log_prob
        } else {
            warn!("Non-finite log probability detected: {}, using safe value", log_prob);
            self.non_finite_log_prob
        };

        // Handle non-finite gradients and clip if necessary
        let safe_gradient = self.process_gradient(&gradient)?;

        Ok((safe_log_prob, safe_gradient))
    }

    /// Check if all position components are finite.
    fn is_position_finite(position: &ParameterVector) -> bool {
        position.as_slice().iter().all(|&x| x.is_finite())
    }

    /// Process gradient vector: handle non-finite values and clip norm.
    fn process_gradient(&self, gradient: &ParameterVector) -> NutsResult<ParameterVector> {
        // First pass: check for non-finite values
        let has_non_finite = gradient.as_slice().iter().any(|&g| !g.is_finite());

        if has_non_finite {
            warn!("Non-finite gradient components detected, zeroing gradient");
            // Zero out entire gradient if any component is non-finite
            return Ok(ParameterVector::zeros(gradient.dim()));
        }

        // Compute gradient norm
        let grad_norm_sq: f64 = gradient.as_slice().iter().map(|&g| g * g).sum();
        let grad_norm = grad_norm_sq.sqrt();

        // Clip gradient if norm exceeds threshold
        if grad_norm > self.max_gradient_norm {
            warn!(
                "Gradient norm {} exceeds maximum {}, clipping",
                grad_norm, self.max_gradient_norm
            );

            let scale = self.max_gradient_norm / grad_norm;
            let clipped_vec: Vec<f64> = gradient.as_slice().iter().map(|&g| g * scale).collect();

            Ok(ParameterVector::from_slice(&clipped_vec))
        } else {
            Ok(gradient.clone())
        }
    }

    /// Compute safe Hamiltonian energy with overflow protection.
    ///
    /// # Arguments
    ///
    /// * `potential_energy` - U(θ) = -log π(θ)
    /// * `kinetic_energy` - K(p) = 0.5 * p^T * M^(-1) * p
    ///
    /// # Returns
    ///
    /// Total energy capped at reasonable maximum to prevent overflow
    pub fn safe_energy(&self, potential_energy: f64, kinetic_energy: f64) -> f64 {
        let total_energy = potential_energy + kinetic_energy;

        // Cap energy at large but finite value
        if total_energy > 1e100 {
            warn!("Energy {} exceeds safe maximum, capping at 1e100", total_energy);
            1e100
        } else if !total_energy.is_finite() {
            warn!("Non-finite energy detected, using 1e100");
            1e100
        } else {
            total_energy
        }
    }
}

impl Default for RobustEvaluator {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing, clippy::arithmetic_side_effects)]
    use super::*;
    use approx::assert_relative_eq;
    use std::f64;

    struct MockModel {
        log_prob: f64,
        gradient: Vec<f64>,
    }

    impl LogProbabilityModel for MockModel {
        fn evaluate(&self, position: &ParameterVector) -> NutsResult<ModelEvaluation> {
            Ok(ModelEvaluation {
                log_prob: self.log_prob,
                gradient: ParameterVector::from_slice(&self.gradient),
                constrained_params: position.clone(), // Mock model has no constraints
            })
        }

        fn dimension(&self) -> usize {
            self.gradient.len()
        }
    }

    #[test]
    fn test_robust_evaluator_creation() {
        let evaluator = RobustEvaluator::new();
        assert_relative_eq!(evaluator.max_gradient_norm, 1e8);
        assert_relative_eq!(evaluator.non_finite_log_prob, -1e100);

        // Custom settings
        let custom = RobustEvaluator::with_settings(1e6, -1e50).unwrap();
        assert_relative_eq!(custom.max_gradient_norm, 1e6);
        assert_relative_eq!(custom.non_finite_log_prob, -1e50);

        // Invalid settings
        assert!(RobustEvaluator::with_settings(-1.0, -1e50).is_err());
        assert!(RobustEvaluator::with_settings(1e6, 1.0).is_err());
    }

    #[test]
    fn test_finite_evaluation() {
        let evaluator = RobustEvaluator::new();
        let model = MockModel {
            log_prob: -5.0,
            gradient: vec![1.0, -2.0, 3.0],
        };
        let position = ParameterVector::from_slice(&[0.5, 1.0, -0.5]);

        let (log_prob, gradient) = evaluator.evaluate_safely(&model, &position).unwrap();
        assert_relative_eq!(log_prob, -5.0);
        assert_eq!(gradient.as_slice(), &[1.0, -2.0, 3.0]);
    }

    #[test]
    fn test_non_finite_log_prob() {
        let evaluator = RobustEvaluator::new();
        let model = MockModel {
            log_prob: f64::NAN,
            gradient: vec![1.0, 2.0],
        };
        let position = ParameterVector::from_slice(&[1.0, 2.0]);

        let (log_prob, gradient) = evaluator.evaluate_safely(&model, &position).unwrap();
        assert_relative_eq!(log_prob, -1e100);
        assert_eq!(gradient.as_slice(), &[1.0, 2.0]);
    }

    #[test]
    fn test_non_finite_gradient() {
        let evaluator = RobustEvaluator::new();
        let model = MockModel {
            log_prob: -5.0,
            gradient: vec![1.0, f64::INFINITY, -3.0],
        };
        let position = ParameterVector::from_slice(&[1.0, 2.0, 3.0]);

        let (log_prob, gradient) = evaluator.evaluate_safely(&model, &position).unwrap();
        assert_relative_eq!(log_prob, -5.0);
        assert_eq!(gradient.as_slice(), &[0.0, 0.0, 0.0]); // Zeroed due to non-finite
    }

    #[test]
    fn test_gradient_clipping() {
        let evaluator = RobustEvaluator::with_settings(10.0, -1e100).unwrap();
        let model = MockModel {
            log_prob: -5.0,
            gradient: vec![6.0, 8.0], // norm = 10, at threshold
        };
        let position = ParameterVector::from_slice(&[1.0, 2.0]);

        let (_, gradient) = evaluator.evaluate_safely(&model, &position).unwrap();
        assert_eq!(gradient.as_slice(), &[6.0, 8.0]); // Not clipped, exactly at threshold

        // Test clipping
        let model2 = MockModel {
            log_prob: -5.0,
            gradient: vec![12.0, 16.0], // norm = 20, exceeds threshold
        };
        let (_, gradient2) = evaluator.evaluate_safely(&model2, &position).unwrap();
        // Should be scaled down by factor of 10/20 = 0.5
        assert!((gradient2[0] - 6.0).abs() < 1e-10);
        assert!((gradient2[1] - 8.0).abs() < 1e-10);
    }

    #[test]
    fn test_non_finite_position() {
        let evaluator = RobustEvaluator::new();
        let model = MockModel {
            log_prob: -5.0,
            gradient: vec![1.0, 2.0],
        };
        let position = ParameterVector::from_slice(&[1.0, f64::NAN]);

        let (log_prob, gradient) = evaluator.evaluate_safely(&model, &position).unwrap();
        assert_relative_eq!(log_prob, -1e100);
        assert_eq!(gradient.as_slice(), &[0.0, 0.0]);
    }

    #[test]
    fn test_safe_energy() {
        let evaluator = RobustEvaluator::new();

        // Normal case
        assert_relative_eq!(evaluator.safe_energy(5.0, 3.0), 8.0);

        // Overflow case
        assert_relative_eq!(evaluator.safe_energy(5e99, 5e99), 1e100);

        // Non-finite case
        assert_relative_eq!(evaluator.safe_energy(f64::INFINITY, 1.0), 1e100);
    }
}
