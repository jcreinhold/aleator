//! NUTS (No-U-Turn Sampler) Python bindings.
//!
//! This module provides a clean interface to aleator's NUTS implementation
//! with autodiff support via lazy program execution.

mod config;
mod result;
mod sampler;

pub use config::PyNUTSConfig;
pub use result::PyNUTSResults;
pub use sampler::PyNUTS;
