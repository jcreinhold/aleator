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
    backend::{ComputeBackend, NativeBackend},
    distributions::{
        Bernoulli, Beta, Categorical, Distribution as CoreDistribution, Gamma, Normal, Uniform, bernoulli, beta,
        categorical, gamma, normal, uniform,
    },
};

// Re-export derive macros
pub use aleator_derive::*;

// Original aleator modules
pub mod address;
pub mod context;
pub mod inference;

// Maintain original exports
// Re-export the core Distribution trait
pub use CoreDistribution as Distribution;

// New inference API exports
pub use context::Context;
pub use inference::{Algorithm, InferenceConfig, InferenceError, InferenceResult, Program, infer};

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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_imports() {
        // Basic smoke test to ensure all modules compile
        let backend = NativeBackend::<f64>::new();
        let _ = normal(&backend, 0.0, 1.0);
    }

    #[test]
    fn test_core_imports() {
        // Test that core imports work
        use crate::normal;
        let backend = NativeBackend::<f64>::new();
        let dist = normal(&backend, 0.0, 1.0);
        assert_eq!(
            std::any::type_name_of_val(&dist),
            "aleator_core::distributions::continuous::Normal<aleator_core::backend::native::NativeBackend>"
        );
    }
}
