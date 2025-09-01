//! Error types for RAM operations.

use aleator_math::LinalgError;
use aleator_model::ContextError;
use std::borrow::Cow;
use thiserror::Error;

/// Error type for RAM operations.
#[derive(Debug, Error)]
pub enum RAMError {
    /// Context error during program execution.
    #[error("Context error: {0}")]
    Context(#[from] ContextError),

    /// Invalid configuration.
    #[error("Invalid configuration: {0}")]
    Configuration(Cow<'static, str>),

    /// Algorithm error.
    #[error("Algorithm error: {0}")]
    Algorithm(Cow<'static, str>),

    /// Linear algebra error.
    #[error("Linear algebra error: {0}")]
    Linalg(#[from] LinalgError),

    /// Numerical instability.
    #[error("Numerical instability: {0}")]
    NumericalInstability(&'static str),

    /// Program execution error.
    #[error("Program execution failed: {context}")]
    ProgramExecutionError {
        /// Context for the error.
        context: &'static str,
        /// The underlying error.
        source: Box<dyn std::error::Error + Send + Sync>,
    },

    /// Thread execution error.
    #[error("Thread execution failed")]
    ThreadError,

    /// Model evaluation error.
    #[error("Model error: {0}")]
    Model(String),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_error_display() {
        // Test each error variant displays correctly
        let config_err = RAMError::Configuration("invalid step size".into());
        assert_eq!(config_err.to_string(), "Invalid configuration: invalid step size");

        let algo_err = RAMError::Algorithm("failed to converge".into());
        assert_eq!(algo_err.to_string(), "Algorithm error: failed to converge");

        let numerical_err = RAMError::NumericalInstability("overflow detected");
        assert_eq!(numerical_err.to_string(), "Numerical instability: overflow detected");

        let thread_err = RAMError::ThreadError;
        assert_eq!(thread_err.to_string(), "Thread execution failed");

        let model_err = RAMError::Model("parameter out of bounds".to_string());
        assert_eq!(model_err.to_string(), "Model error: parameter out of bounds");
    }

    #[test]
    fn test_error_from_context_error() {
        // Test automatic conversion from ContextError
        let ctx_err = ContextError::Custom("test error".to_string());
        let ram_err: RAMError = ctx_err.into();
        assert!(matches!(ram_err, RAMError::Context(_)));
    }

    #[test]
    fn test_error_from_linalg_error() {
        // Test automatic conversion from LinalgError
        let linalg_err = LinalgError::DimensionMismatch { expected: 3, actual: 2 };
        let ram_err: RAMError = linalg_err.into();
        assert!(matches!(ram_err, RAMError::Linalg(_)));
    }

    #[test]
    fn test_program_execution_error() {
        use std::io;

        let io_error = io::Error::new(io::ErrorKind::NotFound, "file not found");
        let ram_err = RAMError::ProgramExecutionError {
            context: "loading model",
            source: Box::new(io_error),
        };

        assert!(ram_err.to_string().contains("Program execution failed"));
        assert!(ram_err.to_string().contains("loading model"));
    }

    #[test]
    fn test_error_is_send_sync() {
        // Verify that RAMError implements Send and Sync for thread safety
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<RAMError>();
    }
}
