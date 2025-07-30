//! Error types for context operations.

use thiserror::Error;

use std::borrow::Cow;

/// Error type for context operations.
#[derive(Debug, Error)]
pub enum ContextError {
    /// Address not found in trace.
    #[error("Address not found: {0}")]
    AddressNotFound(Cow<'static, str>),

    /// Duplicate address in trace.
    #[error("Duplicate address: {0}")]
    DuplicateAddress(Cow<'static, str>),

    /// Invalid trace state.
    #[error("Invalid trace state: {0}")]
    InvalidState(&'static str),

    /// Invalid log probability (NaN or negative infinity).
    #[error("Invalid log probability: {0} (must be finite and not -inf)")]
    InvalidLogProb(f64),

    /// Numerical instability detected.
    #[error("Numerical instability: {0}")]
    NumericalInstability(&'static str),

    /// Distribution error.
    #[error("Distribution error: {0}")]
    Distribution(&'static str),

    /// RNG error.
    #[error("RNG error: {0}")]
    Rng(&'static str),

    /// Concurrency error (lock poisoned).
    #[error("Concurrency error: failed to acquire lock")]
    ConcurrencyError,

    /// Trace update failed.
    #[error("Failed to update trace value")]
    TraceUpdateFailed,

    /// Trace rollback failed.
    #[error("Failed to rollback trace to previous state")]
    TraceRollbackFailed,
}
