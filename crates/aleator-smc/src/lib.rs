//! Sequential Monte Carlo for dynamic systems.
//!
//! ## Why We Built This
//!
//! We needed SMC that handles state-space models with thousands of particles
//! while maintaining numerical stability. Existing solutions either required
//! tensor backends (slow for scalar models) or lacked proper resampling
//! strategies (particle degeneracy).
//!
//! ## Design Choices
//!
//! We chose particle filtering with multiple resampling strategies because it:
//! - Works with any state-space model (no linearity assumptions)
//! - Provides unbiased marginal likelihood estimates
//! - Handles non-Gaussian posteriors naturally
//! - Parallelizes across particles
//!
//! We rejected Kalman filters because they assume linear-Gaussian models,
//! limiting real-world applicability.
//!
//! ## Usage
//!
//! ```rust,ignore
//! use aleator_smc::prelude::*;
//!
//! // Simple usage with defaults
//! let result = smc(model, &observations, SMCConfig::default())?;
//!
//! // Advanced usage with configuration
//! let config = SMCConfig::new(1000)
//!     .resampling_threshold(0.5);
//! let result = smc(model, &observations, config)?;
//!
//! println!("Marginal likelihood: {:.3}", result.log_marginal_likelihood.exp());
//! ```

pub mod api;
pub(crate) mod particles;
pub(crate) mod resampling;
pub(crate) mod sampling;

// =============================================================================
// Public API - Everything flows through the api module for clarity
// =============================================================================

// Primary entry point functions
pub use api::{smc, smc_default};

// Core types
pub use api::{SMCConfig, SMCError, SMCResult};
pub use sampling::SMCContext;

// Re-export ResamplingMethod since it's part of SMCConfig's public interface
pub use api::config::ResamplingMethod;

// Advanced use: direct access to samplers for streaming/custom use cases
pub use sampling::{SMC, StreamingSMC};

/// Prelude with common imports.
///
/// ```ignore
/// use aleator_smc::prelude::*;
/// ```
pub mod prelude {
    pub use crate::{SMCConfig, SMCContext, SMCError, SMCResult, smc, smc_default};
    pub use aleator_model::{Context, ContextError, Program};
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_smc_imports() {
        // Basic smoke test to ensure all modules compile
        let config = SMCConfig::new(100);
        assert_eq!(config.particles, 100);
    }
}
