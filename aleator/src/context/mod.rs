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
//! use aleator_core::backend::{ComputeBackend, NativeBackend, TensorOps};
//! use aleator_core::distributions;
//!
//! // Create backend and context
//! let backend = NativeBackend::<f64>::new();
//! let mut ctx = Context::<NativeBackend<f64>>::new(backend.clone());
//!
//! // Sample from distributions
//! let dist = distributions::normal(&backend, 0.0, 1.0);
//! let x = ctx.sample("x", &dist).unwrap();
//!
//! // Observe data
//! ctx.observe("data", &dist, backend.scalar(1.5)).unwrap();
//!
//! // Get the trace
//! let trace = ctx.trace();
//! let trace_read = trace.read().unwrap();
//! println!("Total log probability: {}", trace_read.total_log_prob().as_scalar());
//! ```

#[allow(clippy::module_inception)]
mod context;
mod cow_trace;
mod error;
mod mcmc_context;
mod parameter_store;
mod trace;
mod traits;

// Re-export main types
pub use self::context::Context;
pub use self::cow_trace::CowExecutionTrace;
pub use self::error::ContextError;
pub use self::mcmc_context::MCMCContext;
pub use self::parameter_store::ParameterStore;
pub use self::trace::{ExecutionTrace, SampleSite};
pub use self::traits::ProbabilisticContext;
