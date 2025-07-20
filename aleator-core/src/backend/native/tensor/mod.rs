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
//! use aleator_core::backend::{tensor_ops::TensorOps, simple_tensor::SimpleTensor};
//!
//! // Create scalar tensors
//! let scalar1 = SimpleTensor::<f64>::scalar(5.0);
//! let scalar2 = SimpleTensor::<f64>::from_data(&[3.0], &[]);
//!
//! assert_eq!(scalar1.shape(), &[]);
//! assert_eq!(scalar1.numel(), 1);
//! assert!(scalar1.is_scalar());
//!
//! // Indexing scalars
//! assert_eq!(scalar1.index_to_flat(&[]), 0);
//! assert_eq!(scalar1.flat_to_index(0), vec![]);
//! ```

#![allow(clippy::arithmetic_side_effects)] // Tensor operations involve arithmetic
#![allow(clippy::indexing_slicing)] // Tensor indexing is bounds-checked elsewhere
#![allow(clippy::needless_range_loop)] // Explicit index loops are clearer for tensor operations
#![allow(clippy::panic)] // Panics for unsupported tensor operations are expected
#![allow(clippy::cast_precision_loss)] // Precision loss is expected in numeric computations
#![allow(clippy::many_single_char_names)] // Many single-character names are used for tensor indices

use num_traits::{Float, FromPrimitive, ToPrimitive};
use std::fmt::Debug;

pub mod linalg;
mod reduce_ops;
pub mod shape_ops;

#[cfg(test)]
mod tests_0d;

#[cfg(test)]
mod tests_0d_backend;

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

/// A simple tensor representation with shape information
#[derive(Clone, Debug, PartialEq)]
#[allow(clippy::derive_partial_eq_without_eq)] // Float types don't implement Eq
pub struct SimpleTensor<F: Float = f64> {
    pub(super) data: Vec<F>,
    pub(super) shape: Vec<usize>,
}

impl<F: Float> SimpleTensor<F> {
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

/// Boolean tensor for comparisons
#[derive(Clone, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub struct SimpleBoolTensor {
    pub(crate) data: Vec<bool>,
    pub(crate) shape: Vec<usize>,
}

impl SimpleBoolTensor {
    /// Create a new boolean tensor
    ///
    /// # Panics
    ///
    /// Panics if the length of `data` does not match the product of dimensions in `shape`.
    /// For 0D tensors (shape = []), data must have exactly 1 element.
    pub fn new(data: Vec<bool>, shape: Vec<usize>) -> Self {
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

    /// Create from a slice of booleans
    pub fn from_slice(data: &[bool], shape: Vec<usize>) -> Self {
        Self::new(data.to_vec(), shape)
    }
}

// Implement TensorOps for SimpleTensor
use crate::backend::tensor_ops::TensorOps;

impl<F> TensorOps for SimpleTensor<F>
where
    F: Float + FromPrimitive + ToPrimitive + Debug + Send + Sync + 'static,
{
    fn scalar(value: f64) -> Self {
        let f_value = F::from_f64(value).expect("Failed to convert f64 to F");
        Self::new(vec![f_value], vec![])
    }

    fn as_scalar(&self) -> f64 {
        assert!(
            self.shape.is_empty(),
            "as_scalar() called on non-scalar tensor with shape {:?}",
            self.shape
        );
        self.data[0].to_f64().expect("Failed to convert F to f64")
    }

    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn from_data(data: &[f64], shape: &[usize]) -> Self {
        let f_data: Vec<F> = data
            .iter()
            .map(|&x| F::from_f64(x).expect("Failed to convert f64 to F"))
            .collect();
        Self::new(f_data, shape.to_vec())
    }

    fn to_vec(&self) -> Vec<f64> {
        self.data
            .iter()
            .map(|&x| x.to_f64().expect("Failed to convert F to f64"))
            .collect()
    }
}
