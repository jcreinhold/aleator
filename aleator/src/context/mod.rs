//! Context-based execution system for probabilistic programs.
//!
//! This module implements the core execution context that handles program state,
//! trace recording, and random number generation in a thread-safe, idiomatic way.
//!
//! # Overview
//!
//! The context system provides:
//! - **Execution Context**: Manages program state and random number generation
//! - **Trace Recording**: Records all sample sites during program execution
//! - **Hierarchical Addressing**: Supports nested model components with scoped addresses
//! - **Distribution Bridge**: Connects aleator-core distributions to the context system
//!
//! # Example
//!
//! ```
//! use aleator::context::Context;
//! use aleator_core::backend::{ComputationBackend, SimpleBackend};
//! use aleator_core::distributions;
//!
//! // Create a new context
//! let mut ctx = Context::<SimpleBackend>::new();
//!
//! // Sample from distributions
//! let dist = distributions::normal(0.0, 1.0);
//! let x = ctx.sample("x", &dist).unwrap();
//!
//! // Observe data
//! ctx.observe("data", &dist, 1.5).unwrap();
//!
//! // Get the trace
//! let trace = ctx.trace().unwrap();
//! println!("Total log probability: {}", <SimpleBackend as ComputationBackend>::to_f64(&trace.total_log_prob()));
//! ```

#[allow(clippy::module_inception)]
mod context;
mod distribution;
mod error;
mod mcmc_context;
mod parameter_store;
mod trace;

// Re-export main types
pub use self::context::Context;
pub use self::distribution::{Distribution, ValueDistribution};
pub use self::error::ContextError;
pub use self::mcmc_context::MCMCContext;
pub use self::parameter_store::{ParameterStore, ValueParameterStore};
pub use self::trace::{DistributionInfo, ExecutionTrace, SampleSite, ValueExecutionTrace, ValueSampleSite};
