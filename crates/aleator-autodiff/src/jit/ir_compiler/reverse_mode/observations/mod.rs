//! Gradient computation for observation operations.
//!
//! This module implements gradient functions for all observation operations
//! (formerly called log-pdf operations), computing the partial derivatives
//! needed for reverse-mode automatic differentiation when observing data.

pub mod continuous;
pub mod discrete;

pub use continuous::*;
pub use discrete::*;
