//! Scalar wrapper for ergonomic APIs
//!
//! While everything is a tensor internally, we provide scalar wrappers
//! for user-friendly APIs that work with single values.

use super::{compute::ComputeBackend, tensor_ops::TensorOps};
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
/// use aleator_core::distributions::{Normal, Distribution};
/// use aleator_core::sampling::new_rng;
///
/// // Create scalars
/// let backend = NativeBackend::<f64>::new();
/// let mean = Scalar::<NativeBackend<f64>>::new(0.0);
/// let std = Scalar::<NativeBackend<f64>>::new(1.0);
///
/// // Use in distributions (example - would need proper distribution constructor)
/// // let dist = Normal::new(backend, mean.into(), std.into());
/// // let mut rng = new_rng();
/// // let sample: f64 = dist.sample(&mut rng).as_scalar();
/// ```
#[derive(Clone)]
pub struct Scalar<B: ComputeBackend>(pub(crate) B::Tensor);

impl<B: ComputeBackend> Scalar<B> {
    /// Create a new scalar from an f64 value.
    #[inline]
    pub fn new(value: B::Scalar) -> Self {
        Self(B::Tensor::scalar(value))
    }

    /// Extract the scalar value.
    #[inline]
    pub fn value(&self) -> B::Scalar {
        self.0.as_scalar()
    }

    /// Get a reference to the underlying tensor.
    #[inline]
    pub const fn as_tensor(&self) -> &B::Tensor {
        &self.0
    }

    /// Convert to the underlying tensor.
    #[inline]
    pub fn into_tensor(self) -> B::Tensor {
        self.0
    }
}

impl<B: ComputeBackend> From<f64> for Scalar<B>
where
    B::Scalar: From<f64>,
{
    fn from(value: f64) -> Self {
        Self::new(B::Scalar::from(value))
    }
}

impl<B: ComputeBackend> From<f32> for Scalar<B>
where
    B::Scalar: From<f32>,
{
    fn from(value: f32) -> Self {
        Self::new(B::Scalar::from(value))
    }
}

// Note: Cannot implement From<Scalar<B>> for B::Tensor due to orphan rules
// Users should use scalar.into_tensor() instead

impl<B: ComputeBackend> Debug for Scalar<B>
where
    B::Scalar: Display,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Scalar({})", self.value())
    }
}

impl<B: ComputeBackend> Display for Scalar<B>
where
    B::Scalar: Display,
{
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
/// use aleator_core::backend::{IntoTensor, TensorOps, ComputeBackend, NativeBackend, Scalar};
///
/// fn add_five<B: ComputeBackend>(
///     backend: &B,
///     x: impl IntoTensor<B>
/// ) -> B::Tensor
/// where
///     B::Scalar: From<f64>,
/// {
///     let x_tensor = x.into_tensor();
///     let five = IntoTensor::<B>::into_tensor(5.0f64);
///     backend.add(&x_tensor, &five)
/// }
///
/// let backend = NativeBackend::<f64>::new();
///
/// // Works with f64
/// let result1 = add_five(&backend, 3.0f64);
/// assert_eq!(result1.as_scalar(), 8.0);
///
/// // Works with different values
/// let result2 = add_five(&backend, 2.5f64);
/// assert_eq!(result2.as_scalar(), 7.5);
///
/// // Works with Scalar wrapper
/// let scalar = Scalar::new(2.0f64);
/// let result3 = add_five(&backend, scalar);
/// assert_eq!(result3.as_scalar(), 7.0);
/// ```
pub trait IntoTensor<B: ComputeBackend> {
    fn into_tensor(self) -> B::Tensor;
}

impl<B: ComputeBackend> IntoTensor<B> for f64
where
    B::Scalar: From<Self>,
{
    fn into_tensor(self) -> B::Tensor {
        B::Tensor::scalar(B::Scalar::from(self))
    }
}

impl<B: ComputeBackend> IntoTensor<B> for f32
where
    B::Scalar: From<Self>,
{
    fn into_tensor(self) -> B::Tensor {
        B::Tensor::scalar(B::Scalar::from(self))
    }
}

impl<B: ComputeBackend> IntoTensor<B> for Scalar<B> {
    fn into_tensor(self) -> B::Tensor {
        self.0
    }
}

// Note: We don't implement IntoTensor for B::Tensor directly to avoid conflicts
// since B::Tensor could be f64 in some backends. Users should pass tensors directly.
