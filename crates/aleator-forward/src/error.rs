//! Error types specific to forward sampling.

use aleator_model::ContextError;
use std::fmt;
use thiserror::Error;

/// Error type for forward sampling operations.
#[derive(Debug, Error)]
pub enum ForwardSamplingError {
    /// Context error during program execution.
    #[error("Context error: {0}")]
    Context(#[from] ContextError),

    /// Invalid configuration.
    #[error("Invalid configuration: {0}")]
    Configuration(String),

    /// Program execution error.
    #[error(transparent)]
    ProgramExecution(#[from] ProgramExecutionError),
}

/// Error for program execution in forward sampling.
#[derive(Debug)]
pub struct ProgramExecutionError {
    /// Context describing where the program execution failed.
    pub context: &'static str,
    /// The underlying error that caused the execution failure.
    pub source: Box<dyn std::error::Error + Send + Sync>,
}

impl fmt::Display for ProgramExecutionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.context, self.source)
    }
}

impl std::error::Error for ProgramExecutionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&*self.source)
    }
}
