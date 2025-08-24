//! Safe execution management for compiled functions.
//!
//! This module provides thread-local execution with isolated memory,
//! ensuring memory safety during gradient computation.

pub(crate) mod executor;
pub(crate) mod thread_local;
pub(crate) mod validator;

pub(crate) use executor::{ExecutionConfig, GradientExecutor};
pub(crate) use validator::ValidationError;
