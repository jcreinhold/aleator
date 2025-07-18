//! Automatic differentiation components for Aleator.
//!
//! This module provides shared autodiff functionality that can be used by
//! multiple inference algorithms including HMC and variational inference.
//!
//! The key insight is that probabilistic programs can be made differentiable
//! by enhancing parameter injection to preserve gradient flow through
//! computational graphs.

mod gradient_computer;

pub use gradient_computer::{
    GradientComputer, GradientError, StandardBurnBackend, StandardBurnScalar, compute_gradients_with_injection,
    discover_parameters,
};
