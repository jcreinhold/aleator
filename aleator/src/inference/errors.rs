//! Error types for inference operations.

use crate::context::ContextError;
use thiserror::Error;

/// Error type for inference operations.
#[derive(Debug, Error)]
pub enum InferenceError {
    /// Context error during program execution.
    #[error("Context error: {0}")]
    Context(#[from] ContextError),

    /// Invalid configuration.
    #[error("Invalid configuration: {0}")]
    Configuration(String),

    /// Inference algorithm error.
    #[error("Inference error: {0}")]
    Algorithm(String),

    /// Numerical instability.
    #[error("Numerical instability: {0}")]
    NumericalInstability(String),

    /// Invalid step size for MCMC algorithms.
    #[error("Invalid step size: {0} (must be positive and finite)")]
    InvalidStepSize(f64),

    /// Invalid number of chains.
    #[error("Invalid number of chains: {0} (must be > 0)")]
    InvalidChains(usize),

    /// Invalid sample count.
    #[error("Invalid sample count (warmup and samples must be > 0)")]
    InvalidSampleCount,

    /// Invalid thin parameter.
    #[error("Invalid thin parameter: {0} (must be > 0)")]
    InvalidThin(usize),

    /// Convergence diagnostic error.
    #[error("Diagnostics error: {0}")]
    Diagnostics(String),
}
