//! Forward sampling from probabilistic models.
//!
//! This module provides a simple forward sampling implementation that
//! samples from the prior distribution without conditioning on observations.
//!
//! Forward sampling is a self-contained vertical slice with its own types.

pub mod algorithm;
pub mod config;
pub mod context;
pub mod error;
pub mod result;

// Public API exports
pub use algorithm::ForwardSampling;
pub use config::ForwardSamplingConfig;
pub use context::ForwardSamplingContext;
pub use error::{ForwardSamplingError, ProgramExecutionError};
pub use result::{ForwardSamplingDiagnostics, ForwardSamplingResult};

// Re-export core types for convenience
pub use aleator_core::{Address, Context, ContextError, IntoAddress, Program, auto};
