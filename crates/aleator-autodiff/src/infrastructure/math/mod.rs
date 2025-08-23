//! Mathematical utilities for automatic differentiation.
//!
//! This module provides core mathematical functions used throughout
//! the autodiff system, with a focus on numerical stability and performance.

pub mod transforms;

pub use transforms::{
    exp_batch_scalar, exp_with_jacobian, exp_with_jacobian_batch, sigmoid_batch_scalar, sigmoid_fast,
    sigmoid_with_jacobian, sigmoid_with_jacobian_batch,
};
