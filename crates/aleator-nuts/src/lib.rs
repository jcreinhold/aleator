//! # Aleator NUTS: No-U-Turn Sampler for Gradient-Based MCMC
//!
//! This crate provides a production-ready implementation of the No-U-Turn Sampler (NUTS)
//! algorithm with automatic differentiation integration for efficient Bayesian inference.
//!
//! ## Architecture
//!
//! The crate is organized into mathematically coherent modules:
//! - **`dynamics`**: Hamiltonian dynamics and leapfrog integration
//! - **`trajectory`**: NUTS tree building and trajectory sampling
//! - **`tuning`**: Hyperparameter adaptation during warmup
//! - **`chains`**: Multi-chain execution and monitoring
//! - **`diagnostics`**: Sampling quality analysis
//!
//! ## Key Features
//!
//! - **No-U-Turn Sampling**: Automatic trajectory length selection with tree termination
//! - **Adaptive Tuning**: Step size and mass matrix adaptation during warmup
//! - **Autodiff Ready**: Seamless integration with gradient computation system
//! - **Parallel Chains**: Multi-core sampling with convergence diagnostics
//! - **Stan Compatibility**: Algorithm implementation matches Stan's NUTS sampler
//!
//! ## Usage
//!
//! ```rust,ignore
//! use aleator_nuts::prelude::*;
//!
//! let config = NutsConfig::default()
//!     .with_target_accept_prob(0.8)
//!     .with_max_tree_depth(10);
//!
//! let mut sampler = NutsSampler::new(2, config);
//! let result = sampler.run(initial_position, 150, 200, &adapter);
//! ```

// Core modules (mathematically coherent groupings)
pub mod chains;
pub mod diagnostics;
pub mod dynamics;
pub mod integration;
pub mod trajectory;
pub mod tuning;

// Root-level files
pub mod config;
pub mod error;
pub mod numerical;
pub mod nuts;

// Re-export main types from config and error at root
pub use config::NutsConfig;
pub use error::{NutsError, NutsResult};

// Re-export the main NUTS interface
pub use nuts::Nuts;

// Re-export key types from each module
pub use chains::{
    AdaptiveTerminationCallback, ParallelNutsConfig, ParallelNutsResults, PrintProgressCallback, ProgressMonitor,
    SamplingCallback, run_parallel_nuts,
};
pub use diagnostics::{MultiChainDiagnostics, QualityWarning, SamplingMonitor};
pub use dynamics::{HamiltonianState, LeapfrogIntegrator, LogProbabilityModel, SigmoidTransform, Transform};
pub use integration::{
    ConstrainedSamplingResults, NUTSAutodiffAdapter, record_program_to_graph, record_program_to_trace,
    record_program_with_dimension,
};
pub use trajectory::{
    BaseTreeBuilder, InitializationStrategy, IterativeTreeBuilder, NutsDiagnostics, NutsSampleInfo, NutsSampler,
    NutsSamplingResults, TreeCombiner, TreeInfo, UturnDetector,
};
pub use tuning::{
    AdaptationWindow, DualAveraging, MassMatrixAdapter, NutsInitializer, WindowType, WindowedAdapter,
    find_reasonable_step_size, validate_step_size,
};

/// Prelude module with common imports for NUTS users.
pub mod prelude {
    // Core types
    pub use crate::{NutsConfig, NutsError, NutsResult, NutsSampler, NutsSamplingResults};

    // Dynamics
    pub use crate::{HamiltonianState, LeapfrogIntegrator};

    // Tuning
    pub use crate::DualAveraging;

    // Integration
    pub use crate::{ConstrainedSamplingResults, NUTSAutodiffAdapter};

    // From aleator_autodiff
    pub use aleator_autodiff::GradientContext;

    // From aleator_core
    pub use aleator_core::{Context, Program};
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nuts_imports() {
        // Basic smoke test to ensure all modules compile
        let config = NutsConfig::default();
        assert!(config.target_accept_prob > 0.0);
    }
}
