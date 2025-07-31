//! Random number generation and sampling utilities.
//!
//! This module provides RNG creation and management capabilities that
//! algorithms can use for sampling. It's a self-contained capability
//! with no dependencies on other aleator-core modules.

pub mod rng;

// Re-export commonly used functions
pub use rng::{beta_with_rng, gamma_with_rng, lgamma, new_rng, new_rng_seeded, ziggurat_normal};
