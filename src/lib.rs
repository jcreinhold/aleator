#![doc = include_str!("../README.md")]
#![warn(missing_docs)]
#![allow(clippy::module_name_repetitions)]

//! Aleator: A minimal but production-quality probabilistic programming language crate.
//!
//! This crate provides a framework for defining and executing probabilistic programs
//! with support for sampling from distributions and conditioning on observations.

pub mod distributions;
pub mod inference;
pub mod program;
pub mod trace;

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
}
