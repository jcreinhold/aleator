//! Sequential Monte Carlo (Particle Filter) implementation.
//!
//! This module provides a complete, self-contained implementation of SMC/particle
//! filtering as a vertical slice with its own types and algorithms.

pub mod algorithm;
pub mod config;
pub mod context;
pub mod dynamic_model;
pub mod error;
pub mod particle;
pub mod resampling;
pub mod result;
pub mod trace;
pub mod weights;

// Public API exports
pub use algorithm::{SMC, StreamingSMC};
pub use config::{ResamplingMethod, SMCConfig};
pub use context::SMCContext;
pub use dynamic_model::DynamicModelAdapter;
pub use error::SMCError;
pub use particle::{Particle, ParticleMut, ParticleSet};
pub use resampling::{
    AncestorTracker, MultinomialResampling, ResamplingStrategy, ResidualResampling, StratifiedResampling,
    SystematicResampling,
};
pub use result::{SMCResult, SMCStep};
pub use weights::{effective_sample_size, normalize_log_weights, should_resample};

// Re-export trace types
pub use trace::{
    CompactSMCTrace, CompactSite, CowTrace, EmptyGenerator, TimeIndexedGenerator, TraceGenerator, TraceSite,
};

/// SMC trace type - uses compact storage for optimal memory efficiency.
///
/// This is a type alias to `CompactSMCTrace` which provides 80%+ memory
/// reduction compared to the original HashMap-based implementation.
pub type SMCTrace = CompactSMCTrace;

// Re-export core types for convenience
pub use aleator_core::{Address, Context, ContextError, IntoAddress, Program, auto};
