//! NUTS (No-U-Turn Sampler) Python bindings with unified interface.
//!
//! This module provides a clean interface to aleator's NUTS implementation
//! using the same callback pattern as MCMC/SMC for consistency.

mod config;
mod result;
mod sampler;

// New modules for unified interface
pub mod callbacks;
pub mod recording;

pub use config::PyNUTSConfig;
pub use result::PyNUTSResults;
pub use sampler::PyNUTS;
