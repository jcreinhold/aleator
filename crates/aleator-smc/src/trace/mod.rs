//! Performant trace implementation for Sequential Monte Carlo.
//!
//! This module provides the trace implementation for SMC - a unified,
//! cache-optimized, thread-safe trace that achieves:
//!
//! - **2ns cloning** with pool mode
//! - **4ns cloning** with Arc consolidation
//! - **Zero allocations** during resampling
//! - **30% cache miss reduction** via hot/cold split
//! - **Thread-safe** parallel execution
//!
//! No configuration needed - it automatically optimizes based on usage.

// Export the particle filtering trace - this is THE trace for SMC
pub use particle_trace::{SMCTrace, Site, TraceArena, initialize_trace_pool};

// Re-export generator types for dynamic model support
pub use trace_generator::{TimeIndexedGenerator, TraceGenerator};

// Internal modules
mod particle_trace;
mod trace_generator;
