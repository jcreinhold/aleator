//! # Aleator Core: Foundation for Probabilistic Programming
//!
//! This crate provides the core abstractions and distributions for the Aleator
//! probabilistic programming framework.
//!
//! ## Current Release (v0.1)
//! - Simple models with forward sampling
//! - No external ML dependencies
//! - **Focus on software engineering use cases (race conditions, caching, LLM safety)**
//!
//! ## Roadmap
//! - v0.2: NUTS sampler with finite difference gradients
//! - v0.3: Burn integration for autodiff-powered HMC/NUTS
//! - v0.4: Variational inference with ADVI
//! - v0.5: Deep probabilistic models

#![cfg_attr(not(feature = "std"), no_std)]

pub mod ziggurat_tables;

pub mod backend;
pub mod distributions;
pub mod sampling;
pub mod shape;

/// Internal test utilities module
///
/// This module is intended for internal testing only and should not be used
/// by external consumers of this crate.
#[doc(hidden)]
pub mod test_utils;

// === Core Traits ===
pub use backend::{ComputeBackend, TensorOps};
pub use distributions::Distribution;

// === Backend Implementations ===
pub use backend::NativeBackend;

#[cfg(feature = "burn-backend")]
pub use backend::BurnBackend;

// === Distribution Factory Functions ===
pub use distributions::{bernoulli, beta, categorical, gamma, normal, uniform};

// === Convenience Re-exports ===
/// Common imports for most Aleator users
pub mod prelude {
    pub use crate::backend::{ComputeBackend, NativeBackend, TensorOps};
    pub use crate::distributions::{Distribution, bernoulli, beta, categorical, gamma, normal, uniform};

    #[cfg(feature = "burn-backend")]
    pub use crate::backend::BurnBackend;
}
