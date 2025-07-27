// Temporarily disabled - README examples need updating for current API
// #![doc = include_str!("../../README.md")]
#![warn(missing_docs)]
#![allow(clippy::module_name_repetitions)]

//! # Aleator: Probabilistic Programming for Software Engineering
//!
//! Aleator is a Rust probabilistic programming language (PPL) crate designed for
//! solving software engineering problems with probabilistic methods.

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

// Original aleator modules
pub mod address;
pub mod context;
pub mod inference;

// Re-export address types
pub use address::{Address, AddressBuilder, IntoAddress, IntoIndex};

// Maintain original exports
// Re-export the core Distribution trait
pub use CoreDistribution as Distribution;

// Context exports
pub use context::{Context, ContextError, MCMCContext};

// Inference exports
pub use inference::{
    Algorithm, ChainDiagnostics, ForwardSampling, InferenceConfig, InferenceDiagnostics, InferenceError,
    InferenceResult, InitMethod, MCMCConfig, MCMCResult, MCMCSampler, MetropolisHastings, Program, infer, init_tracing,
};

/// Result type alias for aleator operations.
pub type Result<T> = std::result::Result<T, Error>;

/// Main error type for the aleator crate.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Error in context operations.
    #[error("Context error: {0}")]
    Context(#[from] context::ContextError),

    /// Error in inference operations.
    #[error("Inference error: {0}")]
    Inference(#[from] inference::InferenceError),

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

    // Context types
    pub use crate::{Context, ContextError};

    // Address types
    pub use crate::{Address, IntoAddress};

    // Sampling utilities
    pub use crate::{new_rng, new_rng_seeded};

    // Inference types
    pub use crate::{InferenceConfig, InferenceResult, infer};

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
