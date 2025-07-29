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
//! use aleator_core::distributions;
//!
//! // Create context
//! let mut ctx = Context::new();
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
//! println!("Total log probability: {}", trace.total_log_prob());
//! ```

#[allow(clippy::module_inception)]
mod context;
mod error;
mod mcmc_context;
mod parameter_store;
mod trace;
mod traits;
mod types;

// Re-export main types
pub use self::context::Context;
pub use self::error::ContextError;
pub use self::mcmc_context::MCMCContext;
pub use self::parameter_store::ParameterStore;
pub use self::trace::{AllocationStats, ExecutionTrace};
pub use self::traits::ProbabilisticContext;
pub use self::types::{ProposalDelta, SampleSite};
