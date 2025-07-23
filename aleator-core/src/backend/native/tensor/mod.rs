//! Simple tensor implementation for the `NativeBackend`
//!
//! This provides a basic CPU implementation of tensor operations
//! for testing and development purposes.
//!
//! # 0D Tensor (Scalar) Support
//!
//! `SimpleTensor` fully supports 0D tensors (scalars) as first-class citizens:
//!
//! - Scalars have shape `[]` (empty)
//! - All operations work uniformly on any tensor shape
//! - Broadcasting from scalars to any shape works naturally
//! - Index operations on scalars use empty index arrays `[]`
//!
//! ## Examples
//!
//! ```rust
//! use aleator_core::backend::{tensor_ops::TensorOps, native::SimpleTensor};
//!
//! // Create scalar tensors
//! let scalar1 = SimpleTensor::<f64>::scalar(5.0);
//! let scalar2 = SimpleTensor::<f64>::from_data(&[3.0], &[]);
//!
//! assert_eq!(scalar1.shape(), &[] as &[usize]);
//! assert_eq!(scalar1.numel(), 1);
//! assert!(scalar1.is_scalar());
//!
//! // Working with scalar data
//! assert_eq!(scalar1.to_vec(), vec![5.0]);
//! assert_eq!(scalar2.to_vec(), vec![3.0]);
//! ```

#![allow(clippy::arithmetic_side_effects)] // Tensor operations involve arithmetic
#![allow(clippy::indexing_slicing)] // Tensor indexing is bounds-checked elsewhere
#![allow(clippy::needless_range_loop)] // Explicit index loops are clearer for tensor operations
#![allow(clippy::panic)] // Panics for unsupported tensor operations are expected
#![allow(clippy::cast_precision_loss)] // Precision loss is expected in numeric computations
#![allow(clippy::many_single_char_names)] // Many single-character names are used for tensor indices

use crate::backend::{float_type::AleatorFloat, tensor_ops::TensorOps};
use num_traits::Float;
use std::borrow::Cow;
use std::fmt::Debug;

pub mod linalg;
mod reduce_ops;
pub mod shape_ops;

/// Helper function to convert multi-dimensional indices to flat index
pub(super) fn indices_to_flat(indices: &[usize], shape: &[usize]) -> usize {
    assert_eq!(indices.len(), shape.len());

    if shape.is_empty() {
        // 0D tensor - only valid index is []
        return 0;
    }

    let mut flat_idx = 0;
    let mut stride = 1;

    for (i, (&idx, &dim)) in indices.iter().zip(shape).rev().enumerate() {
        assert!(
            idx < dim,
            "Index {} out of bounds for dimension {} (size {})",
            idx,
            shape.len() - i - 1,
            dim
        );
        flat_idx += idx * stride;
        stride *= dim;
    }

    flat_idx
}

/// An optimized tensor representation that avoids heap allocation for scalars.
///
/// This enum provides two variants:
/// - `Scalar(F)`: Stack-allocated scalar value (0D tensor)
/// - `Tensor(BaseTensor<F>)`: Heap-allocated multi-dimensional tensor
///
/// # Performance
///
/// Scalar operations avoid all heap allocations, providing 5-10x speedup
/// for scalar-heavy workloads like MCMC sampling.
#[derive(Clone, Debug, PartialEq)]
pub enum SimpleTensor<F: AleatorFloat> {
    /// Stack-allocated scalar - zero heap allocation
    Scalar(F),
    /// Heap-allocated tensor for actual multi-dimensional data
    Tensor(BaseTensor<F>),
}

/// A simple tensor representation with shape information
#[derive(Clone, Debug, PartialEq)]
#[allow(clippy::derive_partial_eq_without_eq)] // Float types don't implement Eq
pub struct BaseTensor<F: Float = f64> {
    pub(super) data: Vec<F>,
    pub(super) shape: Vec<usize>,
}

impl<F: Float> BaseTensor<F> {
    /// Create a new tensor
    ///
    /// # Panics
    ///
    /// Panics if the length of `data` does not match the product of dimensions in `shape`.
    /// For 0D tensors (shape = []), data must have exactly 1 element.
    pub fn new(data: Vec<F>, shape: Vec<usize>) -> Self {
        let expected_len = if shape.is_empty() { 1 } else { shape.iter().product() };
        assert_eq!(
            data.len(),
            expected_len,
            "Data length {} does not match shape {:?} (expected {})",
            data.len(),
            shape,
            expected_len
        );
        Self { data, shape }
    }

    /// Get the total number of elements
    pub fn numel(&self) -> usize {
        if self.shape.is_empty() {
            1
        } else {
            self.shape.iter().product()
        }
    }

    /// Convert multi-dimensional index to flat index
    ///
    /// For 0D tensors, indices must be empty and returns 0.
    pub(super) fn index_to_flat(&self, indices: &[usize]) -> usize {
        assert_eq!(
            indices.len(),
            self.shape.len(),
            "Index dimension {} does not match tensor dimension {}",
            indices.len(),
            self.shape.len()
        );

        if self.shape.is_empty() {
            // 0D tensor - only valid index is []
            return 0;
        }

        let mut flat_idx = 0;
        let mut stride = 1;

        for (i, (&idx, &dim)) in indices.iter().zip(&self.shape).rev().enumerate() {
            assert!(
                idx < dim,
                "Index {} out of bounds for dimension {} (size {})",
                idx,
                self.shape.len() - i - 1,
                dim
            );
            flat_idx += idx * stride;
            stride *= dim;
        }

        flat_idx
    }

    /// Convert flat index to multi-dimensional index
    ///
    /// For 0D tensors, returns empty vector for index 0.
    pub(super) fn flat_to_index(&self, mut flat_idx: usize) -> Vec<usize> {
        if self.shape.is_empty() {
            assert_eq!(flat_idx, 0, "Invalid flat index {flat_idx} for 0D tensor");
            return vec![];
        }

        let mut indices = vec![0; self.shape.len()];

        for (i, &dim) in self.shape.iter().rev().enumerate() {
            indices[self.shape.len() - 1 - i] = flat_idx % dim;
            flat_idx /= dim;
        }

        indices
    }
}

// Implement TensorOps for BaseTensor

impl<F> TensorOps for BaseTensor<F>
where
    F: AleatorFloat,
{
    type Scalar = F;

    #[inline]
    fn scalar(value: Self::Scalar) -> Self {
        Self::new(vec![value], vec![])
    }

    #[inline]
    fn as_scalar(&self) -> Self::Scalar {
        assert!(
            self.shape.is_empty(),
            "as_scalar() called on non-scalar tensor with shape {:?}",
            self.shape
        );
        self.data[0]
    }

    #[inline]
    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn from_data(data: &[Self::Scalar], shape: &[usize]) -> Self {
        Self::new(data.to_vec(), shape.to_vec())
    }

    fn to_vec(&self) -> Vec<Self::Scalar> {
        self.data.clone()
    }
}

impl<F: AleatorFloat> SimpleTensor<F> {
    /// Create a scalar tensor (0D).
    #[must_use]
    pub const fn scalar(value: F) -> Self {
        Self::Scalar(value)
    }

    /// Create from f64 (for API compatibility).
    ///
    /// # Panics
    /// Panics if the f64 value cannot be converted to the target float type.
    #[must_use]
    pub fn from_f64(value: f64) -> Self {
        Self::Scalar(<F as AleatorFloat>::from_f64(value))
    }

    /// Create from slice with shape.
    #[must_use]
    pub fn from_slice(data: &[F], shape: &[usize]) -> Self {
        if shape.is_empty() && data.len() == 1 {
            Self::Scalar(data[0])
        } else {
            Self::Tensor(BaseTensor::new(data.to_vec(), shape.to_vec()))
        }
    }

    /// Try to get as scalar.
    #[must_use]
    pub fn as_scalar_option(&self) -> Option<F> {
        match self {
            Self::Scalar(v) => Some(*v),
            Self::Tensor(t) if t.is_scalar() => Some(t.data[0]),
            Self::Tensor(_) => None,
        }
    }

    /// Fast scalar check.
    #[must_use]
    pub const fn is_scalar_enum(&self) -> bool {
        matches!(self, Self::Scalar(_)) || matches!(self, Self::Tensor(t) if t.shape.is_empty())
    }

    /// Convert to f64 (for API compatibility).
    #[must_use]
    pub fn to_f64(&self) -> Option<f64> {
        self.as_scalar_option().map(|v| <F as AleatorFloat>::to_f64(v))
    }

    /// Get shape without allocation.
    #[must_use]
    pub fn shape_cow(&self) -> Cow<'_, [usize]> {
        match self {
            Self::Scalar(_) => Cow::Borrowed(&[]),
            Self::Tensor(t) => Cow::Borrowed(&t.shape),
        }
    }

    /// Get the number of dimensions.
    #[must_use]
    pub const fn ndim(&self) -> usize {
        match self {
            Self::Scalar(_) => 0,
            Self::Tensor(t) => t.shape.len(),
        }
    }

    /// Get total number of elements.
    #[must_use]
    pub const fn numel_enum(&self) -> usize {
        match self {
            Self::Scalar(_) => 1,
            Self::Tensor(t) => t.data.len(),
        }
    }

    /// Convert to regular tensor (only allocates if scalar).
    #[must_use]
    pub fn to_tensor(self) -> BaseTensor<F> {
        match self {
            Self::Scalar(v) => BaseTensor::new(vec![v], vec![]),
            Self::Tensor(t) => t,
        }
    }

    /// Get data as slice.
    #[must_use]
    pub fn as_slice(&self) -> Cow<'_, [F]> {
        match self {
            Self::Scalar(v) => Cow::Owned(vec![*v]),
            Self::Tensor(t) => Cow::Borrowed(&t.data),
        }
    }

    /// Convert to vector (for compatibility).
    #[must_use]
    pub fn to_vec_enum(&self) -> Vec<F> {
        match self {
            Self::Scalar(v) => vec![*v],
            Self::Tensor(t) => t.data.clone(),
        }
    }
}

// Implement TensorOps for SimpleTensor
impl<F: AleatorFloat> TensorOps for SimpleTensor<F> {
    type Scalar = F;

    fn scalar(value: <Self as TensorOps>::Scalar) -> Self {
        Self::Scalar(value)
    }

    fn as_scalar(&self) -> <Self as TensorOps>::Scalar {
        match self {
            Self::Scalar(v) => *v,
            Self::Tensor(t) if t.is_scalar() => t.data[0],
            Self::Tensor(_) => panic!("as_scalar called on non-scalar tensor"),
        }
    }

    fn is_scalar(&self) -> bool {
        self.is_scalar_enum()
    }

    fn shape(&self) -> &[usize] {
        match self {
            Self::Scalar(_) => &[],
            Self::Tensor(t) => &t.shape,
        }
    }

    fn numel(&self) -> usize {
        self.numel_enum()
    }

    fn from_data(data: &[<Self as TensorOps>::Scalar], shape: &[usize]) -> Self {
        Self::from_slice(data, shape)
    }

    fn to_vec(&self) -> Vec<<Self as TensorOps>::Scalar> {
        match self {
            Self::Scalar(v) => vec![*v],
            Self::Tensor(t) => t.data.clone(),
        }
    }
}
