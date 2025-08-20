//! NUTS trajectory building - the key innovation
//!
//! This module implements the No-U-Turn Sampler's automatic trajectory length
//! determination through iterative tree building with U-turn detection.

pub mod builder;
pub mod sampler;
pub mod state;

// Re-export tree building components with clearer names
pub use builder::{BaseTreeBuilder, IterativeTreeBuilder, TreeCombiner, TreeInfo, UturnDetector};
pub use sampler::{InitializationStrategy, NutsDiagnostics, NutsSampleInfo, NutsSampler, NutsSamplingResults};
pub use state::Trajectory;
