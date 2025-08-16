//! # Aleator NUTS: No-U-Turn Sampler for Gradient-Based MCMC
//!
//! This crate provides a production-ready implementation of the No-U-Turn Sampler (NUTS)
//! algorithm with automatic differentiation integration for efficient Bayesian inference.
//!
//! ## Why This Design?
//!
//! We chose a vertical architecture for NUTS because:
//! - **Autodiff Integration**: Direct integration with aleator-autodiff for efficient gradients
//! - **Complex Algorithms**: Tree building, trajectory management, and adaptive tuning
//! - **Performance**: Optimized leapfrog integration and memory-efficient tree operations
//! - **Diagnostics**: Comprehensive sampling quality monitoring and divergence detection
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
//! ```rust
//! use aleator_nuts::prelude::*;
//!
//! let config = NutsConfig::default()
//!     .with_target_accept_prob(0.8)
//!     .with_max_tree_depth(10);
//!
//! let mut sampler = NutsSampler::new(num_params, config)?;
//! let result = sampler.run(initial_position, warmup_iter, sample_iter, &adapter)?;
//! ```

// Profiling support
mod profiling;

pub mod algorithm;
pub mod diagnostics;
pub mod dual_averaging;
pub mod error;
pub mod hamiltonian;
pub mod initialization;
pub mod integration;
pub mod iterative_tree;
pub mod leapfrog;
pub mod mass_matrix;
pub mod monitor;
pub mod parallel;
pub mod robust_evaluation;
pub mod sampler;
pub mod step_size_finder;
pub mod trajectory;
pub mod transforms;
pub mod tree;

// Re-export main API for convenient use
pub use diagnostics::{MultiChainDiagnostics, QualityWarning, SamplingMonitor};
pub use dual_averaging::DualAveraging;
pub use error::{NutsError, NutsResult};
pub use hamiltonian::{HamiltonianState, LogProbabilityModel};
pub use initialization::NutsInitializer;
pub use integration::{
    NUTSAutodiffAdapter, record_program_to_graph, record_program_to_trace, record_program_with_dimension,
};
pub use iterative_tree::{BaseTreeBuilder, IterativeTreeBuilder, TreeCombiner, TreeInfo, UturnDetector};
pub use leapfrog::LeapfrogIntegrator;
pub use mass_matrix::{AdaptationWindow, MassMatrixAdapter, WindowType, WindowedAdapter};
pub use monitor::{AdaptiveTerminationCallback, PrintProgressCallback, ProgressMonitor, SamplingCallback};
pub use parallel::{ParallelNutsConfig, ParallelNutsResults, run_parallel_nuts};
pub use sampler::{
    InitializationStrategy, NutsConfig, NutsDiagnostics, NutsSampleInfo, NutsSampler, NutsSamplingResults,
};
pub use step_size_finder::{find_reasonable_step_size, validate_step_size};
pub use tree::{TreeBuilder, TreeDiagnostics, TreeResult};

// Re-export from algorithm module for consistent API
pub use algorithm::{
    Nuts, NutsConfig as NutsAlgorithmConfig, NutsError as NutsAlgorithmError, NutsResult as NutsAlgorithmResult,
};

/// Prelude module with common imports for NUTS users.
pub mod prelude {
    pub use crate::{
        DualAveraging, HamiltonianState, LeapfrogIntegrator, NUTSAutodiffAdapter, NutsConfig, NutsError, NutsSampler,
        NutsSamplingResults,
    };
    pub use aleator_autodiff::GradientContext;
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
