//! Prior predictive sampling with a minimal, deep interface.
//!
//! ## Why Forward Sampling?
//!
//! Forward sampling generates samples from the prior predictive distribution
//! without conditioning on observations. This is useful for:
//! - Prior predictive checks
//! - Synthetic data generation
//! - Model validation
//!
//! ## Design Philosophy
//!
//! Following aleator-mcmc's pattern, we provide a thin interface that hides
//! complexity. A single `forward()` function is the entry point for all
//! forward sampling operations.
//!
//! ## Usage
//!
//! ```rust,ignore
//! use aleator_forward::{forward, ForwardConfig};
//!
//! // Simple usage with defaults
//! let result = forward(model, ForwardConfig::default())?;
//!
//! // Advanced usage with configuration
//! let config = ForwardConfig::new()
//!     .with_samples(10_000)
//!     .with_seed(42);
//! let result = forward(model, config)?;
//!
//! // Access results
//! println!("Mean: {:.3}", result.mean());
//! println!("Samples/sec: {:.0}", result.samples_per_sec());
//! ```

// Internal modules (not part of public API)
pub(crate) mod algorithm;
pub(crate) mod config;
pub(crate) mod context;
pub(crate) mod error;
pub(crate) mod result;

// Public API module
mod api;

// =============================================================================
// Public API - Everything flows through the api module for clarity
// =============================================================================

// Primary entry point
pub use api::forward;

// Core types (only 5, matching aleator-mcmc's pattern)
pub use api::{ForwardConfig, ForwardContext, ForwardError, ForwardResult};

/// Prelude with common imports.
///
/// ```ignore
/// use aleator_forward::prelude::*;
/// ```
pub mod prelude {
    pub use crate::{ForwardConfig, ForwardContext, ForwardError, ForwardResult, forward};
    pub use aleator_model::{Context, ContextError};
}
