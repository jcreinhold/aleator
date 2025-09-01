//! Error types for inference operations.

use aleator_math::LinalgError;
use aleator_model::ContextError;
use std::borrow::Cow;
use std::fmt;
use thiserror::Error;

/// Error type for inference operations.
#[derive(Debug, Error)]
pub enum MCMCError {
    /// Context error during program execution.
    #[error("Context error: {0}")]
    Context(#[from] ContextError),

    /// Invalid configuration.
    #[error("Invalid configuration: {0}")]
    Configuration(Cow<'static, str>),

    /// Inference algorithm error.
    #[error("Inference error: {0}")]
    Algorithm(Cow<'static, str>),

    /// Numerical instability.
    #[error("Numerical instability: {0}")]
    NumericalInstability(&'static str),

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
    Diagnostics(Cow<'static, str>),

    /// Thread execution error.
    #[error("Thread execution failed")]
    ThreadError,

    /// Invalid value error with details.
    #[error(transparent)]
    InvalidValue(#[from] InvalidValueError),

    /// Chain mismatch error.
    #[error(transparent)]
    ChainMismatch(#[from] ChainMismatchError),

    /// Parameter not found error.
    #[error(transparent)]
    ParameterNotFound(#[from] ParameterNotFoundError),

    /// Invalid chain sample error.
    #[error(transparent)]
    InvalidChainSample(#[from] InvalidChainSampleError),

    /// Program execution error.
    #[error(transparent)]
    ProgramExecution(#[from] ProgramExecutionError),

    /// Linear algebra error.
    #[error("Linear algebra error: {0}")]
    Linalg(#[from] LinalgError),
}

/// Error for invalid numeric values.
#[derive(Debug)]
pub struct InvalidValueError {
    /// The invalid value that was provided.
    pub value: f64,
    /// Description of the constraint that was violated.
    pub constraint: &'static str,
}

impl fmt::Display for InvalidValueError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Invalid value: {} ({})", self.value, self.constraint)
    }
}

impl std::error::Error for InvalidValueError {}

/// Error for chain length mismatch.
#[derive(Debug)]
pub struct ChainMismatchError {
    /// Index of the chain with mismatched length.
    pub chain_index: usize,
    /// Actual length of the chain.
    pub chain_len: usize,
    /// Expected length based on other chains.
    pub expected_len: usize,
}

impl fmt::Display for ChainMismatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Chain {} has different length: {} vs {}",
            self.chain_index, self.chain_len, self.expected_len
        )
    }
}

impl std::error::Error for ChainMismatchError {}

/// Error for parameter not found.
#[derive(Debug)]
pub struct ParameterNotFoundError {
    /// Name/address of the parameter that was not found.
    pub parameter: String,
    /// Context describing where the parameter was expected.
    pub context: &'static str,
}

impl fmt::Display for ParameterNotFoundError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Parameter {} not found {}", self.parameter, self.context)
    }
}

impl std::error::Error for ParameterNotFoundError {}

/// Error for invalid chain sample.
#[derive(Debug)]
pub struct InvalidChainSampleError {
    /// Index of the chain containing the invalid sample.
    pub chain: usize,
    /// Index of the sample within the chain.
    pub sample: usize,
    /// The invalid sample value.
    pub value: f64,
}

impl fmt::Display for InvalidChainSampleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Chain {} sample {} is not finite: {}",
            self.chain, self.sample, self.value
        )
    }
}

impl std::error::Error for InvalidChainSampleError {}

/// Error for program execution.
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

    /// Test error display formatting
    #[test]
    fn test_error_display() {
        // Test Configuration error
        let err = MCMCError::Configuration("invalid chains".into());
        assert!(err.to_string().contains("Invalid configuration"));
        assert!(err.to_string().contains("invalid chains"));

        // Test Algorithm error
        let err = MCMCError::Algorithm("convergence failed".into());
        assert!(err.to_string().contains("Inference error"));
        assert!(err.to_string().contains("convergence failed"));

        // Test NumericalInstability
        let err = MCMCError::NumericalInstability("overflow detected");
        assert!(err.to_string().contains("Numerical instability"));
        assert!(err.to_string().contains("overflow detected"));

        // Test InvalidStepSize
        let err = MCMCError::InvalidStepSize(0.0);
        assert!(err.to_string().contains("Invalid step size"));
        assert!(err.to_string().contains('0'));
        assert!(err.to_string().contains("must be positive"));

        // Test InvalidChains
        let err = MCMCError::InvalidChains(0);
        assert!(err.to_string().contains("Invalid number of chains"));
        assert!(err.to_string().contains('0'));

        // Test InvalidSampleCount
        let err = MCMCError::InvalidSampleCount;
        assert!(err.to_string().contains("Invalid sample count"));

        // Test InvalidThin
        let err = MCMCError::InvalidThin(0);
        assert!(err.to_string().contains("Invalid thin parameter"));
        assert!(err.to_string().contains('0'));

        // Test Diagnostics error
        let err = MCMCError::Diagnostics("R-hat computation failed".into());
        assert!(err.to_string().contains("Diagnostics error"));
        assert!(err.to_string().contains("R-hat"));

        // Test ThreadError
        let err = MCMCError::ThreadError;
        assert!(err.to_string().contains("Thread execution failed"));
    }

    /// Test `InvalidValueError`
    #[test]
    fn test_invalid_value_error() {
        let err = InvalidValueError {
            value: f64::NAN,
            constraint: "must be finite",
        };

        let display = err.to_string();
        assert!(display.contains("Invalid value"));
        assert!(display.contains("NaN"));
        assert!(display.contains("must be finite"));

        // Test that it implements Error trait
        let _: &dyn std::error::Error = &err;

        // Test conversion to MCMCError
        let mcmc_err = MCMCError::from(err);
        assert!(matches!(mcmc_err, MCMCError::InvalidValue(_)));
    }

    /// Test `ChainMismatchError`
    #[test]
    fn test_chain_mismatch_error() {
        let err = ChainMismatchError {
            chain_index: 2,
            chain_len: 50,
            expected_len: 100,
        };

        let display = err.to_string();
        assert!(display.contains("Chain 2"));
        assert!(display.contains("different length"));
        assert!(display.contains("50 vs 100"));

        // Test that it implements Error trait
        let _: &dyn std::error::Error = &err;

        // Test conversion to MCMCError
        let mcmc_err = MCMCError::from(err);
        assert!(matches!(mcmc_err, MCMCError::ChainMismatch(_)));
    }

    /// Test `ParameterNotFoundError`
    #[test]
    fn test_parameter_not_found_error() {
        let err = ParameterNotFoundError {
            parameter: "theta".to_string(),
            context: "in trace during proposal",
        };

        let display = err.to_string();
        assert!(display.contains("Parameter theta"));
        assert!(display.contains("not found"));
        assert!(display.contains("in trace during proposal"));

        // Test that it implements Error trait
        let _: &dyn std::error::Error = &err;

        // Test conversion to MCMCError
        let mcmc_err = MCMCError::from(err);
        assert!(matches!(mcmc_err, MCMCError::ParameterNotFound(_)));
    }

    /// Test `InvalidChainSampleError`
    #[test]
    fn test_invalid_chain_sample_error() {
        let err = InvalidChainSampleError {
            chain: 1,
            sample: 42,
            value: f64::INFINITY,
        };

        let display = err.to_string();
        assert!(display.contains("Chain 1"));
        assert!(display.contains("sample 42"));
        assert!(display.contains("not finite"));
        assert!(display.contains("inf"));

        // Test that it implements Error trait
        let _: &dyn std::error::Error = &err;

        // Test conversion to MCMCError
        let mcmc_err = MCMCError::from(err);
        assert!(matches!(mcmc_err, MCMCError::InvalidChainSample(_)));
    }

    /// Test `ProgramExecutionError`
    #[test]
    fn test_program_execution_error() {
        use std::error::Error;

        // Create a source error
        let source = ContextError::Custom("model failed".to_string());

        let err = ProgramExecutionError {
            context: "during warmup",
            source: Box::new(source),
        };

        let display = err.to_string();
        assert!(display.contains("during warmup"));
        assert!(display.contains("model failed"));

        // Test that source() method works via Error trait
        let err_ref: &dyn Error = &err;
        assert!(err_ref.source().is_some());

        // Test that it implements Error trait
        let _: &dyn std::error::Error = &err;

        // Test conversion to MCMCError
        let mcmc_err = MCMCError::from(err);
        assert!(matches!(mcmc_err, MCMCError::ProgramExecution(_)));
    }

    /// Test `ContextError` conversion
    #[test]
    fn test_context_error_conversion() {
        let ctx_err = ContextError::Custom("test error".to_string());
        let mcmc_err = MCMCError::from(ctx_err);

        assert!(matches!(mcmc_err, MCMCError::Context(_)));
        assert!(mcmc_err.to_string().contains("Context error"));
    }

    /// Test `LinalgError` conversion
    #[test]
    fn test_linalg_error_conversion() {
        let linalg_err = LinalgError::InvalidDimensions("dimension mismatch".into());
        let mcmc_err = MCMCError::from(linalg_err);

        assert!(matches!(mcmc_err, MCMCError::Linalg(_)));
        assert!(mcmc_err.to_string().contains("Linear algebra error"));
    }

    /// Test error chaining with source
    #[test]
    fn test_error_chaining() {
        let inner_err = ContextError::Custom("inner".to_string());
        let prog_err = ProgramExecutionError {
            context: "outer",
            source: Box::new(inner_err),
        };
        let mcmc_err = MCMCError::from(prog_err);

        // Check that we can access the chain
        if let MCMCError::ProgramExecution(ref e) = mcmc_err {
            assert_eq!(e.context, "outer");
            assert!(e.source.to_string().contains("inner"));
        } else {
            panic!("Expected ProgramExecution variant");
        }
    }

    /// Test Cow behavior for static vs owned strings
    #[test]
    fn test_cow_strings() {
        // Static string
        let err1 = MCMCError::Configuration("static error".into());
        if let MCMCError::Configuration(cow) = err1 {
            assert!(matches!(cow, Cow::Borrowed(_)));
        }

        // Owned string
        let owned = format!("error {}", 42);
        let err2 = MCMCError::Configuration(owned.into());
        if let MCMCError::Configuration(cow) = err2 {
            assert!(matches!(cow, Cow::Owned(_)));
        }
    }
}
