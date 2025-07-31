//! Forward sampling from probabilistic models.
//!
//! This module provides a simple forward sampling implementation that
//! samples from the prior distribution without conditioning on observations.

pub mod algorithm;
pub mod config;

// Public API exports
pub use algorithm::ForwardSampling;
pub use config::ForwardSamplingConfig;

// Since forward sampling is simple, it can reuse the base Context from metropolis_hastings
// or define its own minimal wrapper
pub use crate::metropolis_hastings::MCMCContext;

// Re-export core types for convenience
pub use crate::core::{Address, ContextError, IntoAddress, Program, auto};
