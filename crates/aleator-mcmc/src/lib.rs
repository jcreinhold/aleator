//! Random Scan MCMC sampling with automatic tuning and diagnostics.
//!
//! ## Why We Built This
//!
//! We needed MCMC that scales to thousands of parameters while maintaining
//! numerical stability. Existing solutions either required tensor backends
//! (slow for scalar models) or had poor mixing for complex models.
//!
//! ## Design Choices
//!
//! We chose Random Scan Metropolis-Hastings because it:
//! - Works with any likelihood (no gradients required)
//! - Updates one parameter at a time (memory efficient, O(n))
//! - Handles discrete and continuous parameters
//! - Parallelizes naturally across chains
//! - Provides convergence diagnostics (R̂, ESS)
//!
//! For multivariate adaptive MCMC, see the `aleator-ram` crate.
//!
//! ## Usage
//!
//! ```rust,ignore
//! use aleator_mcmc::{mcmc, MCMCConfig};
//!
//! // Simple usage with defaults
//! let result = mcmc(model)?;
//!
//! // Advanced usage with configuration
//! let config = MCMCConfig::new()
//!     .with_samples(10_000)
//!     .with_chains(4);
//! let result = mcmc_with_config(model, config)?;
//!
//! // Access results by parameter position
//! let posterior_samples = result.parameter_at(0);
//! if result.converged() {
//!     println!("Chains converged! R̂ < 1.01");
//! }
//! ```

pub mod api;
mod chains;
mod distributions;
pub mod mathematical;
mod parameters;
mod sampling;

// =============================================================================
// Public API - Everything flows through the api module for clarity
// =============================================================================

// Primary entry point
pub use api::mcmc;

// Core types
pub use api::{InitMethod, MCMCConfig, MCMCContext, MCMCError, MCMCResult};

/// Prelude with common imports.
///
/// ```ignore
/// use aleator_mcmc::prelude::*;
/// ```
pub mod prelude {
    // Legacy MCMC API
    pub use crate::{MCMCConfig, MCMCContext, MCMCError, MCMCResult, mcmc};

    // Mathematical framework integration
    pub use crate::mathematical::{MCMCCapability, MathematicalMCMCContext};

    // Core mathematical framework
    pub use aleator_model::{Context, ContextError, Label, Program};
    pub use aleator_model::{intervene_bool, intervene_f64, observe_bool, observe_f64, sample_bool, sample_f64};
}
