//! Safe execution management for compiled functions.
//!
//! This module provides thread-local execution with isolated memory,
//! ensuring memory safety during gradient computation.

pub mod executor;
pub mod thread_local;

