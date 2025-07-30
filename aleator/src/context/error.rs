//! Error types for context operations.

use thiserror::Error;

/// Error type for context operations.
#[derive(Debug, Error)]
pub enum ContextError {
    /// Address not found in trace.
    #[error("Address not found: {0}")]
    AddressNotFound(String),

    /// Duplicate address in trace.
    #[error("Duplicate address: {0}")]
    DuplicateAddress(String),

    /// Invalid trace state.
    #[error("Invalid trace state: {0}")]
    InvalidState(String),

    /// Invalid log probability (NaN or negative infinity).
    #[error("Invalid log probability: {0} (must be finite and not -inf)")]
    InvalidLogProb(f64),

    /// Numerical instability detected.
    #[error("Numerical instability: {0}")]
    NumericalInstability(String),

    /// Distribution error.
    #[error("Distribution error: {0}")]
    Distribution(String),

    /// RNG error.
    #[error("RNG error: {0}")]
    Rng(String),

    /// Concurrency error (lock poisoned).
    #[error("Concurrency error: {0}")]
    ConcurrencyError(String),
}
