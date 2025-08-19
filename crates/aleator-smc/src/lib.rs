//! # Aleator SMC: Sequential Monte Carlo for Dynamic Systems
//!
//! This crate provides efficient Sequential Monte Carlo (SMC) algorithms for state-space
//! models and dynamic probabilistic systems with optimized particle filtering.
//!
//! ## Why This Design?
//!
//! We chose a vertical architecture for SMC because:
//! - **Domain Expertise**: SMC has unique requirements (particle management, resampling, ESS)
//! - **Performance**: Custom particle storage and memory-efficient state transitions
//! - **Flexibility**: Supports both batch and streaming inference patterns
//! - **Isolation**: Complex resampling algorithms don't complicate other inference methods
//!
//! ## Key Features
//!
//! - **Multiple Resampling Strategies**: Systematic, stratified, residual, and multinomial
//! - **Effective Sample Size (ESS)**: Automatic resampling based on particle degeneracy
//! - **Memory Optimization**: Arena-based trace storage for efficient particle management
//! - **Streaming Support**: Process time series data incrementally
//! - **Diagnostic Tools**: Built-in particle diversity and convergence monitoring
//!
//! ## Usage
//!
//! ```rust,ignore
//! use aleator_smc::prelude::*;
//!
//! let config = SMCConfig::new(1000) // 1000 particles
//!     .with_resampling_method(ResamplingMethod::Systematic)
//!     .with_ess_threshold(0.5);
//!
//! let smc = SMC::new(config);
//! let result = smc.run(&model, &observations)?;
//! ```

pub mod algorithm;
pub mod api;
pub mod engine;
pub mod resampling;

// Core SMC types (frequently used)
pub use algorithm::{SMC, StreamingSMC};
pub use api::config::{ProgressCallback, ResamplingMethod, SMCConfig};
pub use api::error::SMCError;
pub use api::result::{SMCResult, SMCStep};
pub use engine::context::SMCContext;
pub use engine::particle::{Particle, ParticleSet};

// Resampling strategies
pub use resampling::{
    AncestorTracker, MultinomialResampling, ResamplingStrategy, ResidualResampling, StratifiedResampling,
    SystematicResampling,
};

// Utility functions
pub use engine::weights::{effective_sample_size, normalize_log_weights, should_resample};

// Less common but available at root for convenience
pub use engine::dynamic_model::DynamicModelAdapter;
pub use engine::particle::ParticleMut;
pub use engine::trace::{SMCTrace, TraceArena, TraceGenerator, initialize_trace_pool};

// Re-export core types for convenience
pub use aleator_core::{Address, Context, ContextError, IntoAddress, Program, auto};

/// Prelude module with common imports for SMC users.
///
/// Import this to get all commonly used types in scope:
/// ```ignore
/// use aleator_smc::prelude::*;
/// ```
pub mod prelude {
    // Core SMC types
    pub use crate::{ResamplingMethod, SMC, SMCConfig, SMCContext, SMCError, SMCResult, StreamingSMC};

    // Particles
    pub use crate::{Particle, ParticleSet};

    // Utilities
    pub use crate::effective_sample_size;

    // From aleator_core
    pub use aleator_core::{Context, Program, auto};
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
