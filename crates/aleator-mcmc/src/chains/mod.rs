//! Multi-chain execution and convergence diagnostics.
//!
//! This module handles running multiple MCMC chains in parallel
//! and computing convergence diagnostics like R-hat and ESS.
//!
//! We separate parallel execution from single-chain logic to follow
//! the principle of separating concerns. The parallel module provides
//! a deep interface that hides all threading complexity.

pub mod parallel;
pub mod single;
