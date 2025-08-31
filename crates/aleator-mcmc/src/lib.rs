//! MCMC sampling with automatic tuning and diagnostics.
//!
//! ## Why We Built This
//!
//! We needed MCMC that scales to thousands of parameters while maintaining
//! numerical stability. Existing solutions either required tensor backends
//! (slow for scalar models) or lacked adaptive tuning (poor mixing).
//!
//! ## Design Choices
//!
//! We chose Metropolis-Hastings with RAM adaptation because it:
//! - Works with any likelihood (no gradients required)
//! - Adapts proposal covariance during sampling
//! - Parallelizes naturally across chains
//! - Provides convergence diagnostics (R̂, ESS)
//!
//! We rejected HMC/NUTS because gradient computation adds complexity
//! that many models don't need.
//!
//! ## Usage
//!
//! ```rust,ignore
//! use aleator_mcmc::prelude::*;
//!
//! let config = MCMCConfig::new()
//!     .with_samples(10_000)
//!     .with_chains(4);
//!
//! let sampler = MetropolisHastings::new(1.0)?;
//! let result = sampler.sample(model, config)?;
//!
//! if result.has_converged() {
//!     println!("Posterior mean: {:.3}", result.samples().mean());
//! }
//! ```

mod adaptation;
pub mod api;
mod chains;
mod distributions;
mod parameters;
mod sampling;

// Public API - minimal surface area for maximum functionality
pub use api::config::InitMethod;
pub use api::{InferenceError, MCMCConfig, MCMCResult, MCMCSampler};
pub use sampling::{MCMCContext, MetropolisHastings};

// Re-export types referenced by public methods
pub use adaptation::{AdaptiveMode, RAMConfig, RAMConfigBuilder};
pub use api::result::{ParameterMetadata, ParameterSamples};

// Re-export core types for convenience
pub use aleator_address::{Address, IntoAddress, auto};
pub use aleator_model::{ContextError, Program};

/// Prelude with common imports.
///
/// ```ignore
/// use aleator_mcmc::prelude::*;
/// ```
pub mod prelude {
    pub use crate::{InferenceError, MCMCConfig, MCMCContext, MCMCResult, MetropolisHastings};
    pub use aleator_address::auto;
    pub use aleator_model::Program;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mcmc_imports() {
        // Basic smoke test to ensure all modules compile
        let _ = MCMCConfig::new();
        // Sampler is created via sample() function now
    }
}
