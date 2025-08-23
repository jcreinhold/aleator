//! Safe execution management for compiled functions.
//!
//! This module provides isolated execution contexts with owned memory,
//! ensuring memory safety during gradient computation.

pub mod context;
pub mod executor;
pub mod validator;

pub use context::{ExecutionError, IsolatedExecutionContext, MemoryGuard};
pub use executor::{ExecutionConfig, GradientExecutor};
pub use validator::{ParameterValidator, ValidationError};
