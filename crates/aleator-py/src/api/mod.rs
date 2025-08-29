//! Public API for aleator-py
//!
//! This module provides the minimal, deep interface for probabilistic programming.
//! Only 10 public items are exposed: 3 samplers, 6 distributions, 1 context.
//!
//! # Design Rationale
//!
//! We chose a minimal API because users need power, not complexity. By exposing
//! only essential functions, we give users everything they need while maintaining
//! freedom to evolve the implementation.

pub mod distributions;
pub mod mcmc;
pub mod nuts;
pub mod smc;
