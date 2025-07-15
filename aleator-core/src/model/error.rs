//! Error types for model definition and inference.

use thiserror::Error;

/// Errors that can occur during model definition and inference.
#[derive(Debug, Error)]
pub enum ModelError {
    /// Invalid distribution parameter.
    #[error("Invalid parameter for {distribution}: {message}. {help}")]
    InvalidParameter {
        /// The distribution name.
        distribution: String,
        /// Error message.
        message: String,
        /// Help text for fixing the error.
        help: String,
    },

    /// Missing required field in builder.
    #[error("Missing required field: {0}")]
    MissingField(String),

    /// Type mismatch in model.
    #[error("Type mismatch: expected {expected}, got {actual}")]
    TypeMismatch {
        /// Expected type.
        expected: String,
        /// Actual type.
        actual: String,
    },

    /// Numerical computation error.
    #[error("Numerical error: {0}")]
    NumericalError(String),

    /// Inference failed.
    #[error("Inference error: {0}")]
    InferenceError(String),

    /// Invalid model structure.
    #[error("Invalid model structure: {0}")]
    InvalidModel(String),

    /// Convergence failure.
    #[error("Failed to converge after {iterations} iterations")]
    ConvergenceFailed {
        /// Number of iterations attempted.
        iterations: usize,
    },

    /// Invalid configuration.
    #[error("Invalid configuration: {0}")]
    InvalidConfig(String),

    /// Distribution error.
    #[error("Distribution error: {0}")]
    Distribution(#[from] crate::distributions::DistributionError),

    /// Program error from executor.
    #[error("Program execution error: {0}")]
    ProgramError(String),
}

impl ModelError {
    /// Create an invalid parameter error with helpful guidance.
    pub fn invalid_parameter(
        distribution: impl Into<String>,
        message: impl Into<String>,
        help: impl Into<String>,
    ) -> Self {
        Self::InvalidParameter {
            distribution: distribution.into(),
            message: message.into(),
            help: help.into(),
        }
    }

    /// Create a numerical error.
    pub fn numerical(message: impl Into<String>) -> Self {
        Self::NumericalError(message.into())
    }

    /// Create an inference error.
    pub fn inference(message: impl Into<String>) -> Self {
        Self::InferenceError(message.into())
    }
}
