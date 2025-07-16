#![doc = include_str!("../../README.md")]
#![warn(missing_docs)]
#![allow(clippy::module_name_repetitions)]

//! # Aleator: Probabilistic Programming for Software Engineering
//!
//! Aleator is a Rust probabilistic programming language (PPL) crate designed for
//! solving software engineering problems with probabilistic methods.
//!
//! ## Current Release (v0.1)
//! - Simple models with forward sampling and Metropolis-Hastings
//! - No external ML dependencies
//! - **Focus on software engineering use cases (race conditions, caching, LLM safety)**
//!
//! ## Roadmap
//! - v0.2: NUTS sampler with finite difference gradients
//! - v0.3: Burn integration for autodiff-powered HMC/NUTS
//! - v0.4: Variational inference with ADVI
//! - v0.5: Deep probabilistic models

// Re-export core functionality from aleator-core
pub use aleator_core::{
    backend::{ComputationBackend, SimpleBackend},
    distributions::{
        Bernoulli, Beta, Categorical, Distribution as CoreDistribution, Gamma, Normal, Uniform, bernoulli, beta,
        categorical, gamma, normal, uniform,
    },
    types::{PositiveReal, Probability},
};

// Re-export derive macros
pub use aleator_derive::*;

// Original aleator modules
pub mod context;
pub mod inference;
pub mod program;
pub mod scalar;
pub mod trace;

// Maintain original exports
// Re-export the core Distribution trait
pub use CoreDistribution as Distribution;

// New inference API exports
pub use context::Context;
pub use inference::{Algorithm, InferenceConfig, InferenceError, InferenceResult, infer};
pub use program::{Address, Program, ProgramError};
pub use scalar::{Scalar, SimpleScalar};
pub use trace::{SampleSite, Trace, TraceError};

/// Result type alias for aleator operations.
pub type Result<T> = std::result::Result<T, Error>;

/// Main error type for the aleator crate.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Error in program execution.
    #[error("Program error: {0}")]
    Program(#[from] ProgramError),

    /// Error in trace operations.
    #[error("Trace error: {0}")]
    Trace(#[from] TraceError),

    /// Error in distribution operations.
    #[error("Distribution error: {0}")]
    Distribution(String),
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
