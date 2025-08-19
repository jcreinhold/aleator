pub mod context;
pub mod dynamic_model;
pub mod particle;
pub mod trace;
pub mod weights;

// Re-export key types for cleaner imports
pub use context::SMCContext;
pub use dynamic_model::DynamicModelAdapter;
pub use particle::{Particle, ParticleMut, ParticleSet};
pub use trace::{SMCTrace, Site, TimeIndexedGenerator, TraceArena, TraceGenerator, initialize_trace_pool};
pub use weights::{effective_sample_size, normalize_log_weights, should_resample};
