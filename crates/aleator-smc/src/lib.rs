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
//! let config = SMCConfig::new(1000)
//!     .with_resampling_threshold(0.5);
//!
//! let smc = SMC::new();
//! let result = smc.run(model, &observations, config)?;
//!
//! println!("Marginal likelihood: {:.3}", result.log_marginal_likelihood.exp());
//! ```

pub mod api;
pub(crate) mod models;
pub(crate) mod particles;
mod resampling;
mod sampling;

// Public API - minimal surface area for maximum functionality
pub use api::{SMCConfig, SMCError, SMCResult};
pub use sampling::{SMC, SMCContext, StreamingSMC};

// Re-export types needed by public methods
pub use api::config::ResamplingMethod;
pub use api::result::SMCStep;

// Advanced types for specialized use cases (tests, custom implementations)
pub use models::dynamic::DynamicModelAdapter;
pub use particles::storage as engine;
pub use particles::storage::{SMCTrace, TimeIndexedGenerator, TraceGenerator}; // Backward compatibility alias for tests

// Re-export core types for convenience
pub use aleator_address::auto;
pub use aleator_model::Program;

/// Prelude with common imports.
///
/// ```ignore
/// use aleator_smc::prelude::*;
/// ```
pub mod prelude {
    pub use crate::{SMC, SMCConfig, SMCContext, SMCError, SMCResult, StreamingSMC};
    pub use aleator_address::auto;
    pub use aleator_model::Program;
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
