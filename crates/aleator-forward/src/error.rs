//! Error types specific to forward sampling.

use aleator_model::ContextError;
use std::fmt;
use thiserror::Error;

/// Error type for forward sampling operations.
#[derive(Debug, Error)]
pub enum ForwardError {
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

#[cfg(test)]
mod tests {
    #![allow(clippy::arithmetic_side_effects)]
    #![allow(clippy::expect_used)]
    #![allow(clippy::indexing_slicing)]
    #![allow(clippy::panic)]
    #![allow(clippy::unwrap_used)]

    use super::*;
    use std::error::Error;
    use std::io;

    #[test]
    fn test_context_error_conversion() {
        let context_err = ContextError::Custom("test error".to_string());
        let forward_err: ForwardError = context_err.into();

        match forward_err {
            ForwardError::Context(_) => {}
            _ => panic!("Expected Context variant"),
        }

        let error_string = format!("{forward_err}");
        assert!(error_string.contains("Context error"));
    }

    #[test]
    fn test_configuration_error() {
        let err = ForwardError::Configuration("Invalid sample count".to_string());

        match &err {
            ForwardError::Configuration(msg) => {
                assert_eq!(msg, "Invalid sample count");
            }
            _ => panic!("Expected Configuration variant"),
        }

        let error_string = format!("{err}");
        assert!(error_string.contains("Invalid configuration"));
        assert!(error_string.contains("Invalid sample count"));
    }

    #[test]
    fn test_program_execution_error() {
        let io_error = io::Error::new(io::ErrorKind::NotFound, "file not found");
        let exec_err = ProgramExecutionError {
            context: "during sampling",
            source: Box::new(io_error),
        };

        // Test Display implementation
        let error_string = format!("{exec_err}");
        assert!(error_string.contains("during sampling"));
        assert!(error_string.contains("file not found"));

        // Test source() method
        assert!(exec_err.source().is_some());
    }

    #[test]
    fn test_program_execution_error_conversion() {
        let io_error = io::Error::new(io::ErrorKind::PermissionDenied, "access denied");
        let exec_err = ProgramExecutionError {
            context: "initializing RNG",
            source: Box::new(io_error),
        };

        let forward_err: ForwardError = exec_err.into();

        match forward_err {
            ForwardError::ProgramExecution(err) => {
                assert_eq!(err.context, "initializing RNG");
            }
            _ => panic!("Expected ProgramExecution variant"),
        }
    }

    #[test]
    fn test_error_chain() {
        // Create a chain of errors
        let base_error = io::Error::other("base error");
        let exec_err = ProgramExecutionError {
            context: "in model",
            source: Box::new(base_error),
        };
        let forward_err = ForwardError::ProgramExecution(exec_err);

        // Verify we can traverse the error chain
        let source = forward_err.source();
        assert!(source.is_some());

        // The source chain exists and can be traversed
        // (io::Error may or may not have an inner source depending on how it was created)
        if let Some(exec_err) = source {
            // We can access the source method
            let _inner_source = exec_err.source();
            // The chain is traversable
        }
    }

    #[test]
    fn test_error_debug_trait() {
        let err = ForwardError::Configuration("test".to_string());
        let debug_str = format!("{err:?}");

        // Debug representation should contain variant name
        assert!(debug_str.contains("Configuration"));
        assert!(debug_str.contains("test"));
    }

    #[test]
    fn test_custom_context_error() {
        let context_err = ContextError::Custom("custom message".to_string());
        let forward_err = ForwardError::Context(context_err);

        let error_string = format!("{forward_err}");
        assert!(error_string.contains("Context error"));
    }

    #[test]
    fn test_duplicate_name_context_error() {
        let context_err = ContextError::DuplicateName("param".to_string());
        let forward_err = ForwardError::Context(context_err);

        match forward_err {
            ForwardError::Context(ContextError::DuplicateName(name)) => {
                assert_eq!(name, "param");
            }
            _ => panic!("Expected Context(DuplicateName) variant"),
        }
    }

    #[test]
    fn test_program_execution_error_with_custom_error() {
        #[derive(Debug)]
        struct CustomError(&'static str);

        impl fmt::Display for CustomError {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "Custom: {}", self.0)
            }
        }

        impl std::error::Error for CustomError {}

        let custom_err = CustomError("specific failure");
        let exec_err = ProgramExecutionError {
            context: "during iteration",
            source: Box::new(custom_err),
        };

        let display_str = format!("{exec_err}");
        assert!(display_str.contains("during iteration"));
        assert!(display_str.contains("Custom: specific failure"));
    }

    #[test]
    fn test_error_send_sync() {
        // Verify that errors are Send + Sync (required for thread safety)
        fn assert_send_sync<T: Send + Sync>() {}

        assert_send_sync::<ForwardError>();
        assert_send_sync::<ProgramExecutionError>();
    }
}
