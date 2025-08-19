//! Metropolis-Hastings MCMC algorithm implementation.
//!
//! This module provides a complete, self-contained implementation of the
//! Metropolis-Hastings algorithm with all its supporting components.

pub mod adaptive;
pub mod algorithm;
pub mod auto_tuning;
pub mod chain;
pub mod config;
pub mod context;
pub mod error;
pub mod exact_conditional;
pub mod multivariate;
pub mod parameter;
pub mod parameter_store;
pub mod proposal;
pub mod result;
pub mod trace;
pub mod traits;
pub mod transforms;
pub mod types;

// Public API exports
pub use adaptive::{AdaptiveMode, RAMConfig};
pub use algorithm::MetropolisHastings;
pub use config::{InitMethod, MCMCConfig};
pub use context::MCMCContext;
pub use error::InferenceError;
pub use parameter_store::ParameterStore;
pub use result::{InferenceResult, MCMCResult};
pub use trace::ExecutionTrace;
pub use traits::MCMCSampler;

// Re-export core types for convenience
pub use aleator_core::{Address, ContextError, IntoAddress, Program, auto};
