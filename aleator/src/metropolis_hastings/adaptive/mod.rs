//! Adaptive MCMC algorithms and configurations.
//!
//! This module contains various adaptive Metropolis-Hastings variants that
//! automatically tune their proposal distributions during sampling.

pub mod chain;
pub mod config;
pub mod ram;
pub mod tuned;

// Re-export commonly used types
pub use chain::run_adaptive_chain;
pub use config::{AdaptiveMode, RAMConfig, RAMConfigBuilder};
pub use ram::RobustAdaptiveMetropolis;
pub use tuned::*;
