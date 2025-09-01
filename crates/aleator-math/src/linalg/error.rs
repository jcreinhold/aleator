//! Error types for linear algebra operations.

use std::borrow::Cow;
use thiserror::Error;

/// Error type for linear algebra operations.
#[derive(Debug, Error)]
pub enum LinalgError {
    /// Invalid matrix dimensions.
    #[error("Invalid matrix dimensions: {0}")]
    InvalidDimensions(Cow<'static, str>),

    /// Numerical instability detected.
    #[error("Numerical instability: {0}")]
    NumericalInstability(&'static str),

    /// Matrix decomposition failed.
    #[error("Matrix decomposition failed: {0}")]
    DecompositionFailed(&'static str),

    /// Invalid operation on matrix.
    #[error("Invalid matrix operation: {0}")]
    InvalidOperation(Cow<'static, str>),

    /// Matrix is not positive definite.
    #[error("Matrix is not positive definite")]
    NotPositiveDefinite,

    /// Cholesky factor update failed.
    #[error("Cholesky update failed: {0}")]
    CholeskyUpdateFailed(&'static str),

    /// Dimension mismatch between vectors/matrices.
    #[error("Dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch { expected: usize, actual: usize },

    /// Invalid parameter value.
    #[error("Invalid parameter: {0}")]
    InvalidParameter(Cow<'static, str>),
}

impl LinalgError {
    /// Create a configuration error with a static message.
    pub fn invalid_dimensions(msg: &'static str) -> Self {
        Self::InvalidDimensions(Cow::Borrowed(msg))
    }

    /// Create a configuration error with an owned message.
    pub fn invalid_dimensions_owned(msg: String) -> Self {
        Self::InvalidDimensions(Cow::Owned(msg))
    }

    /// Create an invalid operation error with a static message.
    pub fn invalid_operation(msg: &'static str) -> Self {
        Self::InvalidOperation(Cow::Borrowed(msg))
    }

    /// Create an invalid operation error with an owned message.
    pub fn invalid_operation_owned(msg: String) -> Self {
        Self::InvalidOperation(Cow::Owned(msg))
    }
}
