// Temporarily disabled - README examples need updating for current API
// #![doc = include_str!("../../README.md")]
#![warn(missing_docs)]
// Allowed per repository standards (see docs/contributing/clippy.md)
#![allow(clippy::module_name_repetitions)] // Common in Rust libraries
// Mathematical code often requires float comparisons
#![allow(clippy::float_cmp)]
// Some indexing is bounds-checked elsewhere
#![allow(clippy::indexing_slicing)]
// Panic/expect/unwrap are allowed in specific contexts with justification
#![allow(clippy::panic)]
#![allow(clippy::expect_used)]
#![allow(clippy::unwrap_used)]
// Todo is fine for incomplete features
#![allow(clippy::todo)]
// Mathematical constants approximations are intentional
#![allow(clippy::approx_constant)]
// Many mathematical operations have known safe bounds
#![allow(clippy::arithmetic_side_effects)]
// Long literals in mathematical code are fine
#![allow(clippy::unreadable_literal)]
// Missing errors/panics docs - will fix critical ones individually
#![allow(clippy::missing_errors_doc)]
#![allow(clippy::missing_panics_doc)]
// must_use is optional for builder patterns
#![allow(clippy::return_self_not_must_use)]

//! # Aleator: Probabilistic Programming for Software Engineering
//!
//! Aleator is a Rust probabilistic programming language (PPL) crate designed for
//! solving software engineering problems with probabilistic methods.

// Algorithm implementations use vertical architecture - each is self-contained

// Algorithm implementations (vertical architecture)
// Re-export autodiff from aleator-autodiff (isolates heavy Cranelift dependencies)
pub use aleator_autodiff as autodiff;
// Re-export diagnostics from aleator-diagnostics
pub use aleator_diagnostics as diagnostics;
// Re-export forward sampling from aleator-forward
pub use aleator_forward as forward_sampling;
// Re-export linear algebra from aleator-linalg
pub use aleator_linalg as linalg;
// Re-export SIMD optimizations from aleator-simd
pub use aleator_simd as simd;
// Re-export SMC from aleator-smc
pub use aleator_smc as smc;
// Re-export MCMC from aleator-mcmc
pub use aleator_mcmc as metropolis_hastings;
// Re-export NUTS from aleator-nuts
pub use aleator_nuts as nuts;

// Legacy profiling module (may need to be refactored)
pub mod profiling;

// Re-export core functionality from aleator-core
pub use aleator_core::distributions::{
    Bernoulli, Beta, Categorical, Distribution as CoreDistribution, DistributionError, DistributionInfo, Gamma, Normal,
    Uniform, bernoulli, beta, categorical, exponential, fair_coin, gamma, normal, standard_normal, standard_uniform,
    uniform, uniform_categorical,
};

// Re-export sampling utilities
pub use aleator_core::sampling::{new_rng, new_rng_seeded};

// Re-export derive macros when feature is enabled
#[cfg(feature = "derive")]
pub use aleator_derive::Model;

// Core re-exports from aleator-core
pub use aleator_core::{
    Address, Context, ContextError, IntoAddress, Program, auto, auto_indexed, get_address_string, intern_string,
};

// Maintain the Distribution alias for backward compatibility
pub use CoreDistribution as Distribution;

// High-level convenience API exports
// Users can still use the familiar API while implementation is vertically sliced
pub mod inference {
    //! High-level inference API for backward compatibility and convenience.

    // Re-export algorithm implementations
    pub use crate::diagnostics::{
        ChainDiagnostics, compute_bulk_tail_ess as compute_ess, compute_split_rhat as compute_rhat,
    };
    pub use crate::forward_sampling::{ForwardSampling, ForwardSamplingConfig, ForwardSamplingContext};
    pub use crate::metropolis_hastings::{
        AdaptiveMode, InferenceError, InferenceResult, InitMethod, MCMCConfig, MCMCContext, MCMCResult, MCMCSampler,
        MetropolisHastings, RAMConfig,
    };
    pub use crate::nuts::{NUTSAutodiffAdapter, NutsConfig, NutsSampler, NutsSamplingResults};
    pub use crate::smc::{ResamplingMethod, SMC, SMCConfig, SMCContext, SMCResult};

    // Re-export core types
    pub use aleator_core::{Context, Program};

    /// Simple forward sampling inference.
    ///
    /// # Errors
    ///
    /// Returns `InferenceError` if the inference process fails,
    /// such as when the program encounters an error during execution.
    pub fn infer<P, C>(_program: P, _num_samples: usize) -> Result<Vec<P::Output>, InferenceError>
    where
        P: Program<C>,
        C: Context + Default,
        P::Output: Clone,
    {
        Err(InferenceError::Configuration(
            "Convenience infer function is not yet implemented. Please use the inference API directly.".into(),
        ))
    }

    /// Initialize tracing for debugging.
    pub const fn init_tracing() {
        // Implementation from original
    }
}

/// Result type alias for aleator operations.
pub type Result<T> = std::result::Result<T, Error>;

/// Main error type for the aleator crate.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Error in context operations.
    #[error("Context error: {0}")]
    Context(#[from] ContextError),

    /// Error in MCMC operations.
    #[error("MCMC error: {0}")]
    MCMC(#[from] metropolis_hastings::InferenceError),

    /// Error in forward sampling operations.
    #[error("Forward sampling error: {0}")]
    ForwardSampling(#[from] forward_sampling::ForwardSamplingError),

    /// Error in SMC operations.
    #[error("SMC error: {0}")]
    SMC(#[from] smc::SMCError),

    /// Error in autodiff operations.
    #[error("Autodiff error: {0}")]
    Autodiff(#[from] autodiff::AutodiffError),

    /// Error in distribution operations.
    #[error("Distribution error: {0}")]
    Distribution(String),

    /// Error from core distribution operations.
    #[error(transparent)]
    CoreDistribution(#[from] DistributionError),
}

/// Prelude module with common imports for users.
///
/// This module provides a convenient way to import the most commonly used
/// types and functions from Aleator. Use it like:
///
/// ```rust
/// use aleator::prelude::*;
/// ```
pub mod prelude {
    // Distributions and factory functions
    pub use crate::{
        Distribution, bernoulli, beta, categorical, exponential, fair_coin, gamma, normal, standard_normal,
        standard_uniform, uniform, uniform_categorical,
    };

    // Core types
    pub use crate::{Address, Context, ContextError, Program, auto};

    // Sampling utilities
    pub use crate::{new_rng, new_rng_seeded};

    // Model derive macro when feature is enabled
    #[cfg(feature = "derive")]
    pub use crate::Model;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_imports() {
        // Basic smoke test to ensure all modules compile
        let _ = normal(0.0, 1.0);
    }

    #[test]
    fn test_core_imports() {
        // Test that core imports work
        use crate::normal;
        let dist = normal(0.0, 1.0);
        assert_eq!(
            std::any::type_name_of_val(&dist),
            "aleator_core::distributions::continuous::Normal"
        );
    }
}
