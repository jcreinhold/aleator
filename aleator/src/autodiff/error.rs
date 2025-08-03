//! Error types for automatic differentiation operations.

use thiserror::Error;

/// Errors that can occur during automatic differentiation
#[derive(Error, Debug, Clone, PartialEq)]
pub enum AutodiffError {
    /// Division by zero encountered during computation
    #[error("Division by zero encountered during computation")]
    DivisionByZero,

    /// Invalid logarithm input (must be positive)
    #[error("Invalid logarithm input: {0} (must be positive)")]
    InvalidLogarithm(f64),

    /// Invalid square root input (must be non-negative)
    #[error("Invalid square root input: {0} (must be non-negative)")]
    InvalidSquareRoot(f64),

    /// Invalid square root derivative (division by zero)
    #[error("Invalid square root derivative (division by zero)")]
    InvalidSquareRootDerivative,

    /// Invalid tape index
    #[error("Invalid tape index: {index} (max valid: {max_valid})")]
    InvalidIndex {
        /// The invalid index that was provided
        index: usize,
        /// The maximum valid index
        max_valid: usize,
    },

    /// Computation tape overflow (too many operations)
    #[error("Computation tape overflow (too many operations)")]
    TapeOverflow,

    /// Numerical instability detected
    #[error("Numerical instability detected: {message}")]
    NumericalInstability {
        /// Description of the numerical issue
        message: String,
    },

    /// Invalid function input
    #[error("Invalid function input: {message}")]
    InvalidInput {
        /// Description of the input issue
        message: String,
    },
}

/// Result type for autodiff operations
pub type AutodiffResult<T> = Result<T, AutodiffError>;
