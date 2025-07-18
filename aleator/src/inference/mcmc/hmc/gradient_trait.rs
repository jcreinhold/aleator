//! Gradient computation trait that works with any backend
//!
//! This module defines the core gradient computation interface
//! that can be implemented for different backends.

use crate::context::ContextError;
use aleator_core::backend::ComputationBackend;
use thiserror::Error;

/// Errors that can occur during gradient computation
#[derive(Debug, Error)]
pub enum GradientError {
    /// Error from probabilistic context evaluation
    #[error("Context error: {0}")]
    Context(#[from] ContextError),

    /// Gradient computation failed
    #[error("Gradient computation failed: {details}")]
    ComputationFailed {
        /// Details about the computation failure
        details: String,
    },

    /// Parameter dimension mismatch
    #[error("Parameter dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch {
        /// Expected dimension
        expected: usize,
        /// Actual dimension
        actual: usize,
    },

    /// Gradient contains NaN or infinite values
    #[error("Gradient contains NaN or infinite values")]
    InvalidGradient,
}

/// Gradient computation for probabilistic programs
pub trait GradientComputer<B: ComputationBackend>: Send + Sync {
    /// Compute log probability and gradient at given parameters
    ///
    /// # Errors
    ///
    /// Returns [`GradientError`] if gradient computation fails due to:
    /// - Invalid parameter dimensions
    /// - Numerical instability (NaN/infinite values)
    /// - Context evaluation errors
    fn compute_log_prob_and_gradient(
        &self,
        parameters: &[B::Scalar],
    ) -> Result<(B::Scalar, Vec<B::Scalar>), GradientError>;

    /// Compute only gradient (when log probability is not needed)
    ///
    /// # Errors
    ///
    /// Returns [`GradientError`] if gradient computation fails due to:
    /// - Invalid parameter dimensions
    /// - Numerical instability (NaN/infinite values)
    /// - Context evaluation errors
    fn compute_gradient(&self, parameters: &[B::Scalar]) -> Result<Vec<B::Scalar>, GradientError> {
        let (_, gradient) = self.compute_log_prob_and_gradient(parameters)?;
        Ok(gradient)
    }

    /// Get parameter dimension
    fn parameter_dimension(&self) -> usize;
}
