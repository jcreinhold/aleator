//! Error types for distribution operations.

use thiserror::Error;

/// Errors that can occur when working with distributions.
#[derive(Debug, Error, Clone)]
pub enum DistributionError {
    /// Invalid parameter provided to distribution constructor
    #[error("Invalid parameter: {0}")]
    InvalidParameter(String),

    /// Sampling failed for some reason
    #[error("Sampling failed: {0}")]
    SamplingError(String),

    /// Value is outside the support of the distribution
    #[error("Value {value} is outside the support of {distribution}")]
    OutsideSupport { value: f64, distribution: String },

    /// Numerical computation resulted in invalid value
    #[error("Numerical error: {0}")]
    NumericalError(String),

    /// Operation not supported for this distribution
    #[error("Operation not supported: {0}")]
    NotSupported(String),
}
