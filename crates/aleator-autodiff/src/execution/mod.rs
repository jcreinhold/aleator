//! Safe execution management for compiled functions.
//!
//! This module provides thread-local execution with isolated memory,
//! ensuring memory safety during gradient computation.

pub mod executor;
pub mod thread_local;
pub mod validator;

pub use executor::{ExecutionConfig, GradientExecutor};
pub use thread_local::{ThreadLocalStats, clear_cache, execute, get_stats};
pub use validator::{ParameterValidator, ValidationError};
