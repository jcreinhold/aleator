//! Model interface for NUTS sampling.
//!
//! This module defines the trait that models must implement to work with NUTS.

use crate::linalg::ParameterVector;
use crate::nuts::error::NutsResult;

/// Trait for models that can compute log-probability and gradients.
///
/// This is the core interface that allows NUTS to work with different
/// types of probabilistic models.
pub trait LogProbabilityModel: Send + Sync {
    /// Compute log-probability and gradient at the given position.
    ///
    /// # Arguments
    ///
    /// * `position` - Parameter values where to evaluate
    ///
    /// # Returns
    ///
    /// Tuple of (log_probability, gradient)
    ///
    /// # Errors
    ///
    /// Returns error if evaluation fails (e.g., numerical issues, domain errors)
    fn log_prob_and_gradient(&self, position: &ParameterVector) -> NutsResult<(f64, ParameterVector)>;

    /// Get the dimension of the parameter space.
    fn dimension(&self) -> usize;
}