//! Error types specific to Sequential Monte Carlo.

use aleator_model::ContextError;
use thiserror::Error;

/// Error type for SMC operations.
#[derive(Debug, Error)]
pub enum SMCError {
    /// Context error during program execution.
    #[error("Context error: {0}")]
    Context(#[from] ContextError),

    /// Invalid configuration.
    #[error("Invalid configuration: {0}")]
    Configuration(String),

    /// SMC algorithm-specific error.
    #[error("SMC algorithm error: {0}")]
    Algorithm(String),

    /// Particle degeneration (all weights near zero).
    #[error("Particle degeneration: effective sample size too low")]
    ParticleDegeneration,

    /// Invalid number of particles.
    #[error("Invalid number of particles: {0} (must be > 0)")]
    InvalidParticleCount(usize),

    /// Resampling error.
    #[error("Resampling error: {0}")]
    Resampling(String),
}
