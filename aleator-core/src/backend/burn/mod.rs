//! Burn backend implementation for Aleator
//!
//! This module provides automatic differentiation capabilities through the Burn deep learning framework.
//! It extends Aleator's `ComputateBackend` trait system to support gradient computation
//! for advanced inference algorithms like HMC and NUTS.
//!
//! ## Design Philosophy
//!
//! This implementation intends to be:
//! - **Simple**: `BurnScalar` wraps Burn tensors with minimal interface
//! - **Easy**: Drop-in replacement for `NativeBackend` in most cases
//! - **Composable**: Gradient capabilities are additive, not intrusive
//!
//! ## Usage
//!
//! ```rust
//! # #[cfg(feature = "burn-backend")]
//! # {
//! use aleator_core::backend::burn::{BurnBackend, GradientBackend};
//! use aleator_core::backend::{ComputeBackend, TensorOps};
//! use burn_autodiff::Autodiff;
//! use burn_ndarray::NdArray;
//!
//! // Create backend
//! type Backend = BurnBackend<Autodiff<NdArray>>;
//! let backend = Backend::new();
//!
//! // Use tensors for everything
//! let x = backend.scalar(2.0);
//! let y = backend.scalar(3.0);
//! let sum = backend.add(&x, &y);
//! assert_eq!(sum.as_scalar(), 5.0);
//!
//! // Gradients work naturally
//! let x = backend.requires_grad(backend.scalar(3.0));
//! let y = backend.mul(&x, &x); // y = x^2
//! let grads = backend.backward(y);
//! let grad_x = backend.grad(&grads, &x).expect("gradient should exist");
//! // dy/dx = 2x = 2*3 = 6
//! assert_eq!(grad_x.as_scalar(), 6.0);
//! # }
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

// Unified architecture modules
mod compute_impl;
mod gradient;
mod tensor_wrapper;

#[cfg(test)]
mod tests;

// Public exports
pub use compute_impl::BurnBackend;
pub use gradient::GradientBackend;
pub use tensor_wrapper::BurnTensor;

// Re-export the Gradients type alias for convenience
pub type Gradients<B> = <B as burn::tensor::backend::AutodiffBackend>::Gradients;
