//! Burn backend implementation for Aleator
//!
//! This module provides automatic differentiation capabilities through the Burn deep learning framework.
//! It extends Aleator's `ComputationBackend` trait system to support gradient computation
//! for advanced inference algorithms like HMC and NUTS.
//!
//! ## Design Philosophy
//!
//! This implementation follows the "Simple Made Easy" principle:
//! - **Simple**: `BurnScalar` wraps Burn tensors with minimal interface
//! - **Easy**: Drop-in replacement for `SimpleBackend` in most cases
//! - **Composable**: Gradient capabilities are additive, not intrusive
//!
//! ## Usage
//!
//! ```rust,ignore
//! use aleator_core::backend::burn::{BurnBackend, BurnScalar, GradientBackend};
//! use aleator_core::backend::ComputationBackend;
//! use burn_autodiff::Autodiff;
//! use burn_ndarray::NdArray;
//!
//! // Use like SimpleBackend for basic operations
//! type Backend = BurnBackend<Autodiff<NdArray>>;
//! let a = Backend::from_f64(2.0);
//! let b = Backend::from_f64(3.0);
//! let sum = Backend::add(&a, &b);
//!
//! // Enable gradients when needed
//! let x = Backend::requires_grad(3.0);
//! let y = Backend::mul(&x, &x);
//! let grads = Backend::backward(y);
//! let grad_x = Backend::grad(&grads, &x);
//! ```

#![allow(clippy::arithmetic_side_effects)] // Tensor operations involve arithmetic
#![allow(clippy::indexing_slicing)] // Tensor indexing is bounds-checked elsewhere
#![allow(clippy::use_self)] // BurnScalar is clearer than Self in many contexts
#![allow(clippy::needless_range_loop)] // Explicit index loops are clearer for tensor ops
#![allow(clippy::missing_const_for_fn)] // Many functions cannot be const due to generics
#![allow(clippy::needless_pass_by_value)] // API consistency is more important
#![allow(clippy::cast_precision_loss)] // Precision loss is expected in numeric computations
#![allow(clippy::panic)] // Panics for unsupported operations are expected
#![allow(clippy::many_single_char_names)] // Many single-character names are used for tensor indices

mod backend_impl;
mod gradient;
mod scalar_ops;
mod tensor_ops;
mod types;

#[cfg(test)]
mod tests;

// Public exports
pub use backend_impl::BurnBackend;
pub use gradient::GradientBackend;
pub use types::{BurnBoolTensor, BurnScalar, BurnTensor};

// Re-export the Gradients type alias for convenience
pub type Gradients<B> = <B as burn::tensor::backend::AutodiffBackend>::Gradients;
