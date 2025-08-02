//! # Aleator Core: Foundation for Probabilistic Programming
//!
//! This crate provides the core abstractions and distributions for the Aleator
//! probabilistic programming framework, optimized for scalar operations.
//!
//! ## Current Release (v0.1)
//! - Simple models with forward sampling
//! - No external ML dependencies
//! - Direct f64 operations for maximum performance
//! - **Focus on software engineering use cases (race conditions, caching, LLM safety)**

#![cfg_attr(not(feature = "std"), no_std)]

// Capability modules - each is self-contained
pub mod address;
pub mod distributions;
pub mod math;
pub mod sampling;
pub mod types;

// Internal modules
#[doc(hidden)]
pub mod profiling;

/// Internal test utilities module
///
/// This module is intended for internal testing only and should not be used
/// by external consumers of this crate.
#[doc(hidden)]
pub mod test_utils;

// === Core Traits ===
pub use distributions::{Distribution, DistributionError};
pub use types::{Context, ContextError, Program};

// === Distribution Factory Functions ===
pub use distributions::{bernoulli, beta, categorical, gamma, normal, uniform};
pub use distributions::{exponential, fair_coin, standard_normal, standard_uniform, uniform_categorical};

// === Address System ===
pub use address::{Address, AddressId, IntoAddress, auto, auto_indexed, get_address_string, intern_string};

// === RNG Utilities ===
pub use sampling::{new_rng, new_rng_seeded};

// === Convenience Re-exports ===
/// Common imports for most Aleator users
pub mod prelude {
    pub use crate::distributions::{
        Distribution, bernoulli, beta, categorical, exponential, fair_coin, gamma, normal, standard_normal,
        standard_uniform, uniform, uniform_categorical,
    };
}
