//! Execution context for probabilistic programs.
//!
//! Provides thread-safe program state, trace recording, and RNG management.
//!
//! # Performance Tips
//!
//! | Method | Use Case | Speed |
//! |--------|----------|-------|
//! | `sample()` | Runtime names | Baseline |
//! | `sample_static()` | Fixed names | ~10x faster |
//! | `sample_indexed()` | Loop arrays | ~5x faster |
//!
//! ```ignore
//! // Fast: parameter name known at compile time
//! let bias = ctx.sample_static("bias", &dist)?;
//!
//! // Fast: looping over array parameters
//! for i in 0..100 {
//!     let w = ctx.sample_indexed("weights", i, &dist)?;
//! }
//!
//! // Flexible: runtime-computed names
//! let param = ctx.sample(&user_provided_name, &dist)?;
//! ```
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
