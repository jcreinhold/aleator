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
//! ```rust,ignore
//! use aleator_core::backend::burn::{BurnBackend, GradientBackend};
//! use aleator_core::backend::{ComputeBackend, TensorOps};
//! use burn::backend::{Autodiff, NdArray};
//!
//! // Create backend
//! type Backend = BurnBackend<Autodiff<NdArray>>;
//! let backend = Backend::new();
//!
//! // Use tensors for everything
//! let x = backend.scalar(2.0);
//! let y = backend.scalar(3.0);
//! let sum = backend.add(&x, &y);
//!
//! // Gradients work naturally
//! let x = backend.requires_grad(backend.scalar(3.0));
//! let y = backend.mul(&x, &x);
//! let grads = backend.backward(y);
//! let grad_x = backend.grad(&grads, &x);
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

// Old implementation modules (to be deprecated)
// Temporarily disabled to test new implementation
// mod backend_impl;
// mod gradient;
// mod scalar_ops;
// mod tensor_ops;
// mod types;

// New unified architecture modules
mod compute_impl;
mod gradient_unified;
mod tensor_wrapper;

// Temporarily disabled
// #[cfg(test)]
// mod tests;

// Public exports - New unified architecture
pub use compute_impl::UnifiedBurnBackend;
pub use gradient_unified::GradientBackend;
pub use tensor_wrapper::BurnTensor;

// Legacy exports (to be removed in next step)
// Temporarily disabled to test new implementation
// pub use backend_impl::BurnBackend;
// pub use types::{BurnBoolTensor, BurnScalar};
// pub use types::BurnTensor as LegacyBurnTensor;

// Temporary type aliases for compatibility
pub type BurnBackend<B> = UnifiedBurnBackend<B>;

// Re-export the Gradients type alias for convenience
pub type Gradients<B> = <B as burn::tensor::backend::AutodiffBackend>::Gradients;
