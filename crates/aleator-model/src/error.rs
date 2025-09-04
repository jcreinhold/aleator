//! Core error type for context operations.
//!
//! This module contains only the minimal error type needed by the Context trait.
//! Algorithm-specific errors should be defined in their respective modules.

/// Error type for context operations.
///
/// Represents errors that can occur during probabilistic program execution
/// within a context. This is intentionally minimal - algorithms should define
/// their own richer error types that can wrap or extend this.
#[derive(Debug, thiserror::Error)]
pub enum ContextError {
    /// Error from a distribution operation.
    #[error("distribution error: {0}")]
    Distribution(String),

    /// Address provided is invalid or malformed.
    #[error("invalid address: {0}")]
    InvalidAddress(String),

    /// Custom error from user code.
    #[error("custom error: {0}")]
    Custom(String),

    /// Context is in an invalid state for the requested operation.
    #[error("invalid state: {0}")]
    InvalidState(String),

    /// Required address not found in trace.
    #[error("address not found: {0}")]
    AddressNotFound(String),

    /// Failed to update trace.
    #[error("trace update failed: {0}")]
    TraceUpdateFailed(String),

    /// Non-finite value encountered.
    #[error("non-finite value: {0}")]
    NonFiniteValue(&'static str),

    /// Duplicate parameter name in model.
    #[error("duplicate parameter name: {0}")]
    DuplicateName(String),

    /// Randomness persistence violation (Mathematical Framework)
    ///
    /// Mathematical correspondence: Violation of Property 1 (Randomness Persistence)
    /// This occurs when attempting to overwrite R(ℓ) for ℓ ∈ dom(R).
    #[error("randomness persistence violation: {0}")]
    RandomnessPersistenceViolation(String),

    /// Type mismatch in value retrieval (Mathematical Framework)
    ///
    /// This occurs when trying to extract a value of the wrong type from
    /// the R or I mappings.
    #[error("type mismatch at label '{label}': expected {expected}, found {found}")]
    TypeMismatch {
        label: String,
        expected: &'static str,
        found: &'static str,
    },

    /// Gradient computation error (Mathematical Framework)
    ///
    /// This occurs when gradient computation fails, typically due to
    /// numerical issues or unsupported operations.
    #[error("gradient error: {0}")]
    GradientError(String),
}

impl ContextError {
    /// Create a custom error with a message.
    pub fn custom(msg: impl Into<String>) -> Self {
        Self::Custom(msg.into())
    }

    /// Create an invalid address error.
    pub fn invalid_address(addr: impl Into<String>) -> Self {
        Self::InvalidAddress(addr.into())
    }

    /// Create an invalid state error.
    pub fn invalid_state(msg: impl Into<String>) -> Self {
        Self::InvalidState(msg.into())
    }

    /// Create a type mismatch error.
    pub fn type_mismatch(label: impl Into<String>, expected: &'static str, found: &'static str) -> Self {
        Self::TypeMismatch {
            label: label.into(),
            expected,
            found,
        }
    }

    /// Create a gradient computation error.
    pub fn gradient_error(msg: impl Into<String>) -> Self {
        Self::GradientError(msg.into())
    }
}
