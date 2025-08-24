//! Gradient computation for sample operations.
//!
//! This module implements gradient functions for all sample operations
//! (formerly called prior operations), computing the partial derivatives
//! needed for reverse-mode automatic differentiation when sampling from distributions.

pub mod continuous;
pub mod discrete;

pub use continuous::*;
// Discrete sample gradients are all zero (non-differentiable)
// but we keep the module for completeness
