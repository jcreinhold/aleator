//! Probabilistic program representation and execution.
//!
//! This module provides the core abstractions for defining and executing
//! probabilistic programs that can sample from distributions and condition
//! on observations.

mod address;
mod execution;

pub use address::Address;
pub use execution::{Executor, ExecutorState, Program, ProgramError};
