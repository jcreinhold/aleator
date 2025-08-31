//! Adaptive MCMC algorithms.
//!
//! This module contains algorithms that adapt their proposal
//! distributions during sampling for improved efficiency.

pub mod chain;
pub mod config;
pub mod ram;
mod ram_updates; // Internal module for RAM-specific matrix operations
pub mod step_size;
pub mod warmup;

// Internal exports
pub use chain::run_adaptive_chain;
pub use config::{AdaptiveMode, RAMConfig, RAMConfigBuilder};
