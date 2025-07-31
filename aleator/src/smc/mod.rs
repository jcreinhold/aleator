//! Sequential Monte Carlo (Particle Filter) implementation.
//!
//! This module provides a complete, self-contained implementation of SMC/particle
//! filtering with all its supporting components.

pub mod algorithm;
pub mod config;
pub mod context;
pub mod particle;
pub mod resampling;
pub mod result;
pub mod weights;

// Public API exports
pub use algorithm::{SMC, StreamingSMC};
pub use config::{ResamplingMethod, SMCConfig};
pub use context::SMCContext;
pub use particle::{Particle, ParticleMut, ParticleSet};
pub use resampling::{
    AncestorTracker, MultinomialResampling, ResamplingStrategy, ResidualResampling, StratifiedResampling,
    SystematicResampling,
};
pub use result::{SMCResult, SMCStep};
pub use weights::{effective_sample_size, normalize_log_weights, should_resample};

// Re-export core types for convenience
pub use crate::core::{Address, ContextError, IntoAddress, Program, auto};
