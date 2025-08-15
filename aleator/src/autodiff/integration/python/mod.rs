//! Python integration for automatic differentiation.
//!
//! This module provides bridge code for integrating Python-based
//! probabilistic models with the automatic differentiation system.

pub mod bridge;

// Re-export main Python integration types
pub use bridge::{LazyProgramToGraph, PythonOperation};
