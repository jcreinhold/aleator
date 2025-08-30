//! Automatic differentiation support for gradient-based algorithms.
//!
//! This module provides Jacobian-aware transformations that compute both
//! a function value and its gradient information in a single pass. This is
//! essential for gradient-based sampling algorithms like NUTS and for
//! variational inference.
//!
//! # Use Cases
//!
//! - **NUTS sampler**: Requires gradients of log probability
//! - **Variational inference**: Gradient-based optimization
//! - **Change of variables**: Jacobian adjustments for transformed distributions
//!
//! # Design Rationale
//!
//! Computing the function and its Jacobian together is more efficient than
//! separate passes due to shared intermediate computations. For example,
//! sigmoid and its derivative both need the sigmoid value itself.

pub mod scalar;

#[cfg(feature = "simd")]
pub mod simd;

// Re-export scalar functions at module level
pub use scalar::{
    exp_with_jacobian, exp_with_jacobian_batch, ln_with_jacobian, ln_with_jacobian_batch, sigmoid_with_jacobian,
    sigmoid_with_jacobian_batch, tanh_with_jacobian, tanh_with_jacobian_batch,
};

// Re-export batch operations from simd module when available
#[cfg(feature = "simd")]
pub use simd::{exp_batch, ln_batch, sigmoid_batch, tanh_batch};
