//! Error handling for the graph-based autodiff compiler.
//!
//! This module provides comprehensive error types and handling utilities
//! for compilation, mathematical operations, and runtime errors.

#![allow(missing_docs)]

use std::fmt;

/// Comprehensive error type for the graph-based autodiff system.
#[derive(Debug, Clone)]
pub enum DirectAutodiffError {
    /// Compilation errors during Cranelift IR generation
    Compilation(CompilationError),
    /// Mathematical operation errors
    Mathematical(MathematicalError),
    /// Trace construction errors
    Trace(TraceError),
    /// Configuration errors
    Configuration(ConfigurationError),
    /// Runtime execution errors
    Runtime(RuntimeError),
}

/// Errors that occur during compilation to Cranelift IR.
#[derive(Debug, Clone)]
pub enum CompilationError {
    /// Host platform not supported
    UnsupportedPlatform(String),
    /// ISA construction failed
    IsaCreationFailed(String),
    /// Function declaration failed
    FunctionDeclarationFailed(String),
    /// Function definition failed
    FunctionDefinitionFailed(String),
    /// Module finalization failed
    ModuleFinalizationFailed(String),
    /// External function declaration failed
    ExternalFunctionFailed(String),
    /// Invalid parameter count
    InvalidParameterCount { expected: usize, actual: usize },
    /// Memory layout optimization failed
    MemoryLayoutFailed(String),
}

/// Errors in mathematical operations.
#[derive(Debug, Clone)]
pub enum MathematicalError {
    /// Domain error (e.g., log of negative number)
    DomainError { operation: String, value: f64 },
    /// Overflow or underflow
    OverflowError { operation: String, values: Vec<f64> },
    /// Division by zero
    DivisionByZero { numerator: f64 },
    /// Invalid transform application
    InvalidTransform { transform: String, value: f64 },
    /// NaN propagation detected
    NanDetected { operation: String, source: String },
    /// Infinite value detected
    InfinityDetected { operation: String, value: f64 },
}

/// Errors in trace construction and manipulation.
#[derive(Debug, Clone)]
pub enum TraceError {
    /// Invalid parameter index
    InvalidParameterIndex { index: usize, max: usize },
    /// Unsupported distribution
    UnsupportedDistribution(String),
    /// Invalid parameter count for distribution
    InvalidDistributionParameters {
        distribution: String,
        expected: usize,
        actual: usize,
    },
    /// Circular parameter dependency
    CircularDependency { indices: Vec<usize> },
    /// Invalid trace operation sequence
    InvalidOperationSequence(String),
    /// Insufficient statistics mismatch
    SufficientStatsMismatch { expected: String, actual: String },
}

/// Configuration validation errors.
#[derive(Debug, Clone)]
pub enum ConfigurationError {
    /// Inconsistent optimization and safety settings
    InconsistentSettings(String),
    /// Invalid optimization level
    InvalidOptimizationLevel(u8),
    /// Unsupported feature combination
    UnsupportedCombination(String),
}

/// Runtime execution errors.
#[derive(Debug, Clone)]
pub enum RuntimeError {
    /// Parameter array length mismatch
    ParameterLengthMismatch { expected: usize, actual: usize },
    /// Gradient computation failed
    GradientComputationFailed(String),
    /// Memory allocation failed
    MemoryAllocationFailed(String),
    /// Function execution crashed
    ExecutionCrash(String),
}

impl fmt::Display for DirectAutodiffError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Compilation(e) => write!(f, "Compilation error: {e}"),
            Self::Mathematical(e) => write!(f, "Mathematical error: {e}"),
            Self::Trace(e) => write!(f, "Trace error: {e}"),
            Self::Configuration(e) => write!(f, "Configuration error: {e}"),
            Self::Runtime(e) => write!(f, "Runtime error: {e}"),
        }
    }
}

impl fmt::Display for CompilationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedPlatform(platform) => {
                write!(f, "Host platform '{platform}' is not supported")
            }
            Self::IsaCreationFailed(msg) => {
                write!(f, "ISA creation failed: {msg}")
            }
            Self::FunctionDeclarationFailed(msg) => {
                write!(f, "Function declaration failed: {msg}")
            }
            Self::FunctionDefinitionFailed(msg) => {
                write!(f, "Function definition failed: {msg}")
            }
            Self::ModuleFinalizationFailed(msg) => {
                write!(f, "Module finalization failed: {msg}")
            }
            Self::ExternalFunctionFailed(name) => {
                write!(f, "External function '{name}' declaration failed")
            }
            Self::InvalidParameterCount { expected, actual } => {
                write!(f, "Invalid parameter count: expected {expected}, got {actual}")
            }
            Self::MemoryLayoutFailed(msg) => {
                write!(f, "Memory layout optimization failed: {msg}")
            }
        }
    }
}

impl fmt::Display for MathematicalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DomainError { operation, value } => {
                write!(f, "Domain error in {operation}: invalid value {value}")
            }
            Self::OverflowError { operation, values } => {
                write!(f, "Overflow in {operation}: values {values:?}")
            }
            Self::DivisionByZero { numerator } => {
                write!(f, "Division by zero: {numerator} / 0")
            }
            Self::InvalidTransform { transform, value } => {
                write!(f, "Invalid transform '{transform}' applied to {value}")
            }
            Self::NanDetected { operation, source } => {
                write!(f, "NaN detected in {operation} from {source}")
            }
            Self::InfinityDetected { operation, value } => {
                write!(f, "Infinity detected in {operation}: {value}")
            }
        }
    }
}

impl fmt::Display for TraceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameterIndex { index, max } => {
                write!(f, "Invalid parameter index {index}: maximum is {max}")
            }
            Self::UnsupportedDistribution(dist) => {
                write!(f, "Unsupported distribution: {dist}")
            }
            Self::InvalidDistributionParameters {
                distribution,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "Invalid parameters for {distribution}: expected {expected}, got {actual}"
                )
            }
            Self::CircularDependency { indices } => {
                write!(f, "Circular dependency detected in parameters: {indices:?}")
            }
            Self::InvalidOperationSequence(msg) => {
                write!(f, "Invalid operation sequence: {msg}")
            }
            Self::SufficientStatsMismatch { expected, actual } => {
                write!(f, "Sufficient statistics mismatch: expected {expected}, got {actual}")
            }
        }
    }
}

impl fmt::Display for ConfigurationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InconsistentSettings(msg) => {
                write!(f, "Inconsistent configuration: {msg}")
            }
            Self::InvalidOptimizationLevel(level) => {
                write!(f, "Invalid optimization level: {level} (must be 0, 1, or 2)")
            }
            Self::UnsupportedCombination(msg) => {
                write!(f, "Unsupported configuration combination: {msg}")
            }
        }
    }
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ParameterLengthMismatch { expected, actual } => {
                write!(f, "Parameter length mismatch: expected {expected}, got {actual}")
            }
            Self::GradientComputationFailed(msg) => {
                write!(f, "Gradient computation failed: {msg}")
            }
            Self::MemoryAllocationFailed(msg) => {
                write!(f, "Memory allocation failed: {msg}")
            }
            Self::ExecutionCrash(msg) => {
                write!(f, "Execution crashed: {msg}")
            }
        }
    }
}

impl std::error::Error for DirectAutodiffError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Compilation(e) => Some(e),
            Self::Mathematical(e) => Some(e),
            Self::Trace(e) => Some(e),
            Self::Configuration(e) => Some(e),
            Self::Runtime(e) => Some(e),
        }
    }
}

impl std::error::Error for CompilationError {}
impl std::error::Error for MathematicalError {}
impl std::error::Error for TraceError {}
impl std::error::Error for ConfigurationError {}
impl std::error::Error for RuntimeError {}

// Convenience conversion implementations
impl From<CompilationError> for DirectAutodiffError {
    fn from(err: CompilationError) -> Self {
        Self::Compilation(err)
    }
}

impl From<MathematicalError> for DirectAutodiffError {
    fn from(err: MathematicalError) -> Self {
        Self::Mathematical(err)
    }
}

impl From<TraceError> for DirectAutodiffError {
    fn from(err: TraceError) -> Self {
        Self::Trace(err)
    }
}

impl From<ConfigurationError> for DirectAutodiffError {
    fn from(err: ConfigurationError) -> Self {
        Self::Configuration(err)
    }
}

impl From<RuntimeError> for DirectAutodiffError {
    fn from(err: RuntimeError) -> Self {
        Self::Runtime(err)
    }
}

/// Result type for graph-based autodiff operations.
pub type DirectResult<T> = Result<T, DirectAutodiffError>;

/// Utility functions for error handling.
pub mod utils {
    use super::MathematicalError;

    /// Check if a floating-point value is valid (finite).
    ///
    /// # Errors
    /// Returns `MathematicalError` if value is NaN or infinite
    pub fn validate_finite(value: f64, operation: &str) -> Result<(), MathematicalError> {
        if value.is_nan() {
            Err(MathematicalError::NanDetected {
                operation: operation.to_string(),
                source: "input validation".to_string(),
            })
        } else if value.is_infinite() {
            Err(MathematicalError::InfinityDetected {
                operation: operation.to_string(),
                value,
            })
        } else {
            Ok(())
        }
    }

    /// Validate domain for logarithm operation.
    ///
    /// # Errors
    /// Returns `MathematicalError` if value is <= 0 or not finite
    pub fn validate_log_domain(value: f64) -> Result<(), MathematicalError> {
        if value <= 0.0 {
            Err(MathematicalError::DomainError {
                operation: "log".to_string(),
                value,
            })
        } else {
            validate_finite(value, "log")
        }
    }

    /// Validate domain for square root operation.
    ///
    /// # Errors
    /// Returns `MathematicalError` if value is < 0 or not finite
    pub fn validate_sqrt_domain(value: f64) -> Result<(), MathematicalError> {
        if value < 0.0 {
            Err(MathematicalError::DomainError {
                operation: "sqrt".to_string(),
                value,
            })
        } else {
            validate_finite(value, "sqrt")
        }
    }

    /// Validate probability value (0 <= p <= 1).
    ///
    /// # Errors
    /// Returns `MathematicalError` if value is not in [0, 1] or not finite
    pub fn validate_probability(value: f64) -> Result<(), MathematicalError> {
        validate_finite(value, "probability")?;
        if (0.0..=1.0).contains(&value) {
            Ok(())
        } else {
            Err(MathematicalError::DomainError {
                operation: "probability".to_string(),
                value,
            })
        }
    }

    /// Validate that denominator is not zero.
    ///
    /// # Errors
    /// Returns `MathematicalError` if denominator is zero or either value is not finite
    pub fn validate_division(numerator: f64, denominator: f64) -> Result<(), MathematicalError> {
        validate_finite(numerator, "division")?;
        validate_finite(denominator, "division")?;
        if denominator.abs() < f64::EPSILON {
            Err(MathematicalError::DivisionByZero { numerator })
        } else {
            Ok(())
        }
    }
}
