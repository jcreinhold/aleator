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

pub mod backend;
pub mod distributions;
// Temporarily disable modules that need migration
// #[cfg(feature = "std")]
// pub mod model;
pub mod shape;
// pub mod types;
// pub mod value;

// Export new backend types
pub use backend::native::NativeBackend;
pub use backend::{ComputeBackend, TensorOps};

#[cfg(feature = "burn-backend")]
pub use backend::BurnBackend;

// Export distribution trait and factory functions
pub use distributions::{Distribution, bernoulli, beta, categorical, gamma, normal, uniform};
