//! Random number generation and sampling utilities.
//!
//! This module provides fast RNG creation and management for
//! probabilistic programming contexts.

pub mod rng;
mod ziggurat;

// Re-export commonly used items
pub use rng::{beta_with_rng, gamma_with_rng, new_rng, new_rng_seeded, ziggurat_normal};
// pub use ziggurat::{ZigguratNormal, ZigguratTables}; // Not exported

use fastrand::Rng;

/// Create a new thread-local RNG with automatic seeding.
#[inline]
pub fn thread_rng() -> Rng {
    Rng::new()
}

/// Create a new RNG with a specific seed.
#[inline]
pub fn seeded_rng(seed: u64) -> Rng {
    Rng::with_seed(seed)
}

/// Fork an existing RNG to create an independent stream.
#[inline]
pub fn fork_rng(parent: &Rng) -> Rng {
    parent.clone()
}

/// Utility for efficient batch sampling operations.
pub struct BatchSampler {
    rng: Rng,
}

impl BatchSampler {
    /// Create a new batch sampler.
    pub fn new() -> Self {
        Self { rng: thread_rng() }
    }

    /// Create a batch sampler with a specific seed.
    pub fn with_seed(seed: u64) -> Self {
        Self { rng: seeded_rng(seed) }
    }

    /// Get a mutable reference to the internal RNG.
    pub fn rng(&mut self) -> &mut Rng {
        &mut self.rng
    }
}

impl Default for BatchSampler {
    fn default() -> Self {
        Self::new()
    }
}
