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
pub mod config;
pub mod context;
pub mod dynamic_model;
pub mod error;
pub mod particle;
pub mod resampling;
pub mod result;
pub mod trace;
pub mod weights;

// Public API exports
pub use algorithm::{SMC, StreamingSMC};
pub use config::{ResamplingMethod, SMCConfig};
pub use context::SMCContext;
pub use dynamic_model::DynamicModelAdapter;
pub use error::SMCError;
pub use particle::{Particle, ParticleMut, ParticleSet};
pub use resampling::{
    AncestorTracker, MultinomialResampling, ResamplingStrategy, ResidualResampling, StratifiedResampling,
    SystematicResampling,
};
pub use result::{SMCResult, SMCStep};
pub use weights::{effective_sample_size, normalize_log_weights, should_resample};

// Re-export trace types
pub use trace::{SMCTrace, Site, TimeIndexedGenerator, TraceArena, TraceGenerator, initialize_trace_pool};

// Re-export core types for convenience
pub use aleator_core::{Address, Context, ContextError, IntoAddress, Program, auto};

/// Prelude module with common imports for SMC users.
pub mod prelude {
    pub use crate::{
        Particle, ParticleSet, ResamplingMethod, SMC, SMCConfig, SMCContext, SMCError, SMCResult, auto,
        effective_sample_size,
    };
    pub use aleator_core::{Context, Program};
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
