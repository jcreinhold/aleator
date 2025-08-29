//! Multi-chain execution and convergence diagnostics.
//!
//! This module handles running multiple MCMC chains in parallel
//! and computing convergence diagnostics like R-hat and ESS.

pub mod convergence;
pub mod parallel;
pub mod single;

// Internal exports - to be implemented as needed
