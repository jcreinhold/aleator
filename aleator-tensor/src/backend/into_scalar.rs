//! Trait for converting common numeric types into backend scalars.
//!
//! This module provides the `IntoScalar` trait which enables ergonomic
//! conversion from f32/f64 literals to backend-specific scalar types.

use super::ComputeBackend;

/// Trait for types that can be converted into a backend's scalar type.
///
/// This trait enables writing `normal(&backend, 0.0, 1.0)` instead of
/// `normal(&backend, B::Scalar::zero(), B::Scalar::one())`.
///
/// # Examples
///
/// ```rust
/// use crate::backend::{IntoScalar, ComputeBackend, BurnBackend};
/// use crate::distributions::{normal, Distribution};
/// use burn::backend::{Autodiff, NdArray};
///
/// fn create_standard_normal<B: ComputeBackend>(backend: &B) -> impl Distribution<B>
/// where
///     B: Clone,
///     f64: IntoScalar<B>,
/// {
///     normal(backend, 0.0, 1.0)
/// }
///
/// let backend = BurnBackend::<Autodiff<NdArray<f64>>>::new();
/// let dist = create_standard_normal(&backend);
/// ```
pub trait IntoScalar<B: ComputeBackend> {
    /// Convert self into the backend's scalar type.
    fn into_scalar(self) -> B::Scalar;
}

// Implementation for f64
impl<B: ComputeBackend> IntoScalar<B> for f64
where
    B::Scalar: From<Self>,
{
    fn into_scalar(self) -> B::Scalar {
        B::Scalar::from(self)
    }
}

// Implementation for f32
impl<B: ComputeBackend> IntoScalar<B> for f32
where
    B::Scalar: From<Self>,
{
    fn into_scalar(self) -> B::Scalar {
        B::Scalar::from(self)
    }
}

// Note: We cannot implement IntoScalar for B::Scalar generically
// because it would conflict with the f32/f64 implementations when
// B::Scalar = f32 or B::Scalar = f64. Users who have B::Scalar
// values can use them directly without conversion.
