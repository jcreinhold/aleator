//! Error types for automatic differentiation operations.

use thiserror::Error;

/// Errors that can occur during automatic differentiation.
#[derive(Debug, Error)]
#[allow(missing_docs)]
pub enum AutodiffError {
    /// Error during trace recording.
    #[error("Trace error: {0}")]
    Trace(String),

    /// Error during compilation.
    #[error("Compilation error: {0}")]
    Compilation(String),

    /// Error during IR optimization.
    #[error("Optimization error: {0}")]
    Optimization(String),

    /// Error during graph operations.
    #[error("Graph error: {0}")]
    Graph(String),

    /// Memory allocation error.
    #[error("Memory error: {0}")]
    Memory(String),

    /// Context error from core.
    #[error(transparent)]
    Context(#[from] aleator_core::ContextError),

    /// Model structure is too dynamic for compilation.
    #[error("Model structure is too dynamic for compilation, falling back to tape-based")]
    DynamicModel,

    /// Type mismatch in compiled code.
    #[error("Type mismatch: expected {expected}, got {actual}")]
    TypeMismatch { expected: String, actual: String },

    /// Invalid parameter count.
    #[error("Invalid parameter count: expected {expected}, got {actual}")]
    ParameterCount { expected: usize, actual: usize },

    /// Compilation not supported on this platform.
    #[error("JIT compilation not available (cranelift feature not enabled)")]
    CompilationNotAvailable,

    /// Unsupported distribution type.
    #[error("Unsupported distribution: {0}")]
    UnsupportedDistribution(String),

    /// Graph construction error.
    #[error("Graph construction error: {0}")]
    GraphConstruction(String),

    /// Runtime execution error.
    #[error("Runtime error: {0}")]
    Runtime(String),

    /// Validation error for parameters or results.
    #[error("Validation error: {0}")]
    Validation(String),

    /// Execution error during JIT function execution.
    #[error("Execution error: {0}")]
    Execution(String),

    /// Dimension mismatch in parameters.
    #[error("Dimension mismatch: expected {expected} parameters, got {actual}")]
    DimensionMismatch { expected: usize, actual: usize },

    /// Internal error that shouldn't happen.
    #[error("Internal error: {0}")]
    InternalError(String),
}

/// Specialized result type for autodiff operations.
pub type AutodiffResult<T> = Result<T, AutodiffError>;
