//! Core Metropolis-Hastings sampling mechanics.
//!
//! This module contains the fundamental MCMC algorithm implementation,
//! proposal distributions, and acceptance logic.

pub mod acceptance;
pub mod context;
pub mod metropolis;
pub mod proposal;

// Public exports for API
pub use context::MCMCContext;
pub use metropolis::MetropolisHastings;

// Internal exports
