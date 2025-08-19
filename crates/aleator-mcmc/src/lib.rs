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
pub mod auto_tuning;
pub mod chain;
pub mod config;
pub mod context;
pub mod error;
pub mod exact;
pub mod exact_conditional;
pub mod multivariate;
pub mod parameter;
pub mod parameter_store;
pub mod proposal;
pub mod result;
pub mod trace;
pub mod traits;
pub mod transforms;
pub mod types;

// Public API exports
pub use adaptive::{AdaptiveMode, RAMConfig};
pub use algorithm::MetropolisHastings;
pub use config::{InitMethod, MCMCConfig};
pub use context::MCMCContext;
pub use error::InferenceError;
pub use parameter_store::ParameterStore;
pub use result::{InferenceResult, MCMCResult};
pub use trace::ExecutionTrace;
pub use traits::MCMCSampler;

// Re-export core types for convenience
pub use aleator_core::{Address, ContextError, IntoAddress, Program, auto};

/// Prelude module with common imports for MCMC users.
pub mod prelude {
    pub use crate::{
        AdaptiveMode, InferenceError, InferenceResult, InitMethod, MCMCConfig, MCMCContext, MetropolisHastings,
        RAMConfig, auto,
    };
    pub use aleator_core::{Context, Program};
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
