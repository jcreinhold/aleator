//! SMC sampling algorithms.
//!
//! This module provides the core SMC implementations: batch processing for
//! offline inference and streaming for online inference.

pub mod batch;
pub mod context;
pub mod streaming;

pub use batch::SMC;
pub use context::SMCContext;
pub use streaming::StreamingSMC;
