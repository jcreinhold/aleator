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
        Bernoulli as CoreBernoulli, Beta, Categorical as CoreCategorical, Gamma, Normal as CoreNormal,
        Uniform as CoreUniform,
    },
    distributions::{Distribution as CoreDistribution, bernoulli, beta, categorical, gamma, normal, uniform},
    types::{PositiveReal, Probability},
};

// Re-export derive macros
pub use aleator_derive::*;

// Original aleator modules for backward compatibility
pub mod distributions;
pub mod inference;
pub mod program;
pub mod trace;

// Maintain original exports for backward compatibility
pub use distributions::{Bernoulli, Categorical, Distribution, Normal, Uniform};
pub use inference::{ForwardSampler, Inference, forward_sample};
pub use program::{Address, Program, ProgramError};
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
        let _ = Normal::new(0.0, 1.0);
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
