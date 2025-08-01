//! Sequential Monte Carlo (Particle Filter) implementation.
//!
//! This module provides a complete, self-contained implementation of SMC/particle
//! filtering as a vertical slice with its own types and algorithms.

pub mod address;
pub mod algorithm;
pub mod compact_trace;
pub mod config;
pub mod context;
pub mod dynamic_model;
pub mod error;
pub mod particle;
pub mod resampling;
pub mod result;
pub mod trace;
pub mod trace_generator;
pub mod weights;

// Public API exports
pub use algorithm::{SMC, StreamingSMC};
pub use compact_trace::{CompactSMCTrace, CompactSite};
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
pub use trace::TraceSite;

/// SMC trace type - uses compact storage for optimal memory efficiency.
///
/// This is a type alias to `CompactSMCTrace` which provides 80%+ memory
/// reduction compared to the original HashMap-based implementation.
pub type SMCTrace = CompactSMCTrace;
pub use trace_generator::{EmptyGenerator, TimeIndexedGenerator, TraceGenerator};
pub use weights::{effective_sample_size, normalize_log_weights, should_resample};

// Re-export core types for convenience
pub use aleator_core::{Address, Context, ContextError, IntoAddress, Program, auto};

// Export SMC-specific addressing utilities
pub use address::{thread_time_indexed, time_auto, time_auto_block, time_indexed};
