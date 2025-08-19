//! Error types for inference operations.

use aleator_core::ContextError;
use aleator_linalg::LinalgError;
use std::borrow::Cow;
use std::fmt;
use thiserror::Error;

/// Error type for inference operations.
#[derive(Debug, Error)]
pub enum InferenceError {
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
