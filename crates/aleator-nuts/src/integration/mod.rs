//! NUTS sampler integration for automatic differentiation.
//!
//! This module provides the Rust-native NUTS adapter for `Program<GradientContext>` models.

pub mod adapter;
pub mod constrained_results;
pub mod program_recorder;

// Re-export main NUTS integration types
pub use adapter::{AutodiffStrategy, NUTSAutodiffAdapter, NUTSAutodiffAdapterBuilder};
pub use constrained_results::ConstrainedSamplingResults;
pub use program_recorder::{record_program_to_graph, record_program_to_trace, record_program_with_dimension};
