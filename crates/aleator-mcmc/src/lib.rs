//! # Aleator MCMC: High-Performance Metropolis-Hastings Sampling
//!
//! This crate provides optimized Metropolis-Hastings MCMC algorithms with adaptive
//! tuning, parallel chains, and comprehensive diagnostics for Bayesian inference.
//!
//! ## Why This Design?
//!
//! We chose a vertical architecture for MCMC because:
//! - **Performance**: Custom parameter storage and memory-efficient sampling loops
//! - **Adaptive Tuning**: Complex step size adaptation and proposal covariance learning
//! - **Diagnostics**: Built-in R̂ and ESS monitoring for convergence assessment
//! - **Parallelization**: Efficient multi-chain sampling with shared trace pools
//!
//! ## Key Features
//!
//! - **Adaptive MCMC**: Robust Adaptive Metropolis (RAM) with optimal acceptance rates
//! - **Parallel Chains**: Multi-core sampling with automatic convergence diagnostics
//! - **Memory Optimization**: Arena-based trace storage and parameter pooling
//! - **Transform Support**: Automatic handling of constrained parameter spaces
//! - **Comprehensive Diagnostics**: R̂, ESS, and acceptance rate monitoring
//!
//! ## Usage
//!
//! ```rust,ignore
//! use aleator_mcmc::prelude::*;
//!
//! let config = MCMCConfig::new()
//!     .with_num_samples(10_000)
//!     .with_num_chains(4)
//!     .with_adaptive_mode(AdaptiveMode::RAM(RAMConfig::default()));
//!
//! let sampler = MetropolisHastings::new(config);
//! let result = sampler.sample(&model)?;
//! ```

pub mod adaptive;
pub mod algorithm;
pub mod api;
pub mod engine;

// Public API exports - Core types users interact with frequently
pub use algorithm::core::MetropolisHastings;
pub use api::config::{InitMethod, MCMCConfig};
pub use api::error::InferenceError;
pub use api::result::{InferenceDiagnostics, InferenceResult, MCMCResult, ParameterMetadata, ParameterSamples};
pub use api::sampler::MCMCSampler;
pub use engine::context::MCMCContext;

// Adaptive MCMC types
pub use adaptive::{AdaptiveMode, RAMConfig, RAMConfigBuilder, RobustAdaptiveMetropolis};
pub use algorithm::auto_tuning::AutoTuningConfig;

// Less commonly used but available at root for convenience
pub use engine::parameter_store::ParameterStore;
pub use engine::trace::ExecutionTrace;

// Re-export core types for convenience
pub use aleator_core::{Address, ContextError, IntoAddress, Program, auto};

/// Prelude module with common imports for MCMC users.
///
/// Import this to get all commonly used types in scope:
/// ```ignore
/// use aleator_mcmc::prelude::*;
/// ```
pub mod prelude {
    // Core MCMC types
    pub use crate::{
        InferenceError, InferenceResult, InitMethod, MCMCConfig, MCMCContext, MCMCResult, MetropolisHastings,
        ParameterSamples,
    };

    // Adaptive MCMC
    pub use crate::{AdaptiveMode, RAMConfig};

    // From aleator_core
    pub use aleator_core::{Context, Program, auto};
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mcmc_imports() {
        // Basic smoke test to ensure all modules compile
        let _ = MCMCConfig::new();
        let _ = MetropolisHastings::new(0.1);
    }
}
