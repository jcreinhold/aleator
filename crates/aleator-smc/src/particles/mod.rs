//! Particle management for SMC.
//!
//! This module handles the core particle abstraction: collections of weighted
//! samples that approximate the posterior distribution.

pub mod set;
pub mod storage;
pub mod weights;

// Internal re-exports (not exposed in lib.rs)
