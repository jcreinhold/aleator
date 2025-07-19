//! Scalar wrapper for ergonomic APIs
//!
//! While everything is a tensor internally, we provide scalar wrappers
//! for user-friendly APIs that work with single values.

use super::{compute_backend::ComputeBackend, tensor_ops::TensorOps};
use std::fmt::{self, Debug, Display};

/// A scalar value in the backend system.
///
/// This is a thin wrapper around a 0D tensor that provides a more
/// ergonomic API for working with single values. Users can work with
/// familiar f64 values while the backend uses tensors internally.
///
/// # Examples
///
/// ```rust
/// use aleator_core::backend::{Scalar, NativeBackend};
///
/// // Create scalars
/// let mean = Scalar::<NativeBackend>::new(0.0);
/// let std = Scalar::<NativeBackend>::new(1.0);
///
/// // Use in distributions
/// let dist = Normal::new(mean, std);
/// let sample: f64 = dist.sample(&mut rng);
/// ```
#[derive(Clone)]
pub struct Scalar<B: ComputeBackend>(pub(crate) B::Tensor);

impl<B: ComputeBackend> Scalar<B> {
    /// Create a new scalar from an f64 value.
    #[inline]
    pub fn new(value: f64) -> Self {
        Self(B::Tensor::scalar(value))
    }

    /// Extract the f64 value.
    #[inline]
    pub fn value(&self) -> f64 {
        self.0.as_scalar()
    }

    /// Get a reference to the underlying tensor.
    #[inline]
    pub fn as_tensor(&self) -> &B::Tensor {
        &self.0
    }

    /// Convert to the underlying tensor.
    #[inline]
    pub fn into_tensor(self) -> B::Tensor {
        self.0
    }
}

impl<B: ComputeBackend> From<f64> for Scalar<B> {
    fn from(value: f64) -> Self {
        Self::new(value)
    }
}

// Note: Cannot implement From<Scalar<B>> for B::Tensor due to orphan rules
// Users should use scalar.into_tensor() instead

impl<B: ComputeBackend> Debug for Scalar<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Scalar({})", self.value())
    }
}

impl<B: ComputeBackend> Display for Scalar<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.value())
    }
}

// === Conversion traits for ergonomic APIs ===

/// Trait for types convertible to tensors.
///
/// This enables APIs that accept both scalars and tensors naturally.
///
/// # Examples
///
/// ```rust
/// use aleator_core::backend::{IntoTensor, TensorOps, ComputeBackend};
///
/// fn add_five<B: ComputeBackend>(
///     backend: &B,
///     x: impl IntoTensor<B>
/// ) -> B::Tensor {
///     let x_tensor = x.into_tensor();
///     let five = B::Tensor::scalar(5.0);
///     backend.add(&x_tensor, &five)
/// }
///
/// // Works with f64
/// let result1 = add_five(&backend, 3.0);
///
/// // Works with tensors
/// let tensor = backend.from_vec(vec![1.0, 2.0, 3.0]);
/// let result2 = add_five(&backend, tensor);
///
/// // Works with Scalar wrapper
/// let scalar = Scalar::new(2.0);
/// let result3 = add_five(&backend, scalar);
/// ```
pub trait IntoTensor<B: ComputeBackend> {
    fn into_tensor(self) -> B::Tensor;
}

// Primary implementations for IntoTensor
impl<B: ComputeBackend> IntoTensor<B> for f64 {
    fn into_tensor(self) -> B::Tensor {
        B::Tensor::scalar(self)
    }
}

impl<B: ComputeBackend> IntoTensor<B> for Scalar<B> {
    fn into_tensor(self) -> B::Tensor {
        self.0
    }
}

// Note: We don't implement IntoTensor for B::Tensor directly to avoid conflicts
// since B::Tensor could be f64 in some backends. Users should pass tensors directly.
