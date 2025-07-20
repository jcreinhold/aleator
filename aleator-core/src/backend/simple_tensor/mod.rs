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

use super::NativeBackend;
use num_traits::{Float, FloatConst, FromPrimitive, Signed, ToPrimitive};
use std::fmt::Debug;

pub mod linalg;
mod reduce_ops;
pub mod shape_ops;

#[cfg(test)]
mod tests_0d;

#[cfg(test)]
mod tests_0d_backend;

use linalg::LinearAlgebra;
use reduce_ops::ReductionOperations;
use shape_ops::ShapeOperations;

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

// Temporarily disabled until TensorBackend trait is migrated
/*
impl<F> TensorBackend for NativeBackend<F>
where
    F: Float
        + FloatConst
        + FromPrimitive
        + ToPrimitive
        + Signed
        + Clone
        + Copy
        + PartialOrd
        + PartialEq
        + Debug
        + Send
        + Sync
        + 'static
        + Default
        + std::iter::Sum
        + std::ops::Add<Output = F>
        + std::ops::Sub<Output = F>
        + std::ops::Mul<Output = F>
        + std::ops::Div<Output = F>
        + std::ops::AddAssign
        + std::ops::SubAssign
        + std::ops::MulAssign
        + std::ops::DivAssign
        + for<'a> std::ops::Add<&'a F, Output = F>
        + for<'a> std::ops::Sub<&'a F, Output = F>
        + for<'a> std::ops::Mul<&'a F, Output = F>
        + for<'a> std::ops::Div<&'a F, Output = F>,
{
    type BoolTensor = SimpleBoolTensor;

    fn zeros(shape: &[usize]) -> Self::Tensor {
        let size = if shape.is_empty() { 1 } else { shape.iter().product() };
        SimpleTensor::new(vec![F::zero(); size], shape.to_vec())
    }

    fn ones(shape: &[usize]) -> Self::Tensor {
        let size = if shape.is_empty() { 1 } else { shape.iter().product() };
        SimpleTensor::new(vec![F::one(); size], shape.to_vec())
    }

    fn tensor_from_slice(data: &[Self::Scalar], shape: &[usize]) -> Self::Tensor {
        SimpleTensor::new(data.to_vec(), shape.to_vec())
    }

    fn tensor_shape(tensor: &Self::Tensor) -> Vec<usize> {
        tensor.shape.clone()
    }

    fn tensor_to_vec(tensor: &Self::Tensor) -> Vec<Self::Scalar> {
        tensor.data.clone()
    }

    fn tensor_reshape(tensor: &Self::Tensor, shape: &[usize]) -> Self::Tensor {
        ShapeOperations::reshape(tensor, shape)
    }

    fn tensor_broadcast(tensor: &Self::Tensor, target_shape: &[usize]) -> Self::Tensor {
        ShapeOperations::broadcast(tensor, target_shape)
    }

    fn tensor_squeeze(tensor: &Self::Tensor) -> Self::Tensor {
        ShapeOperations::squeeze(tensor)
    }

    fn tensor_unsqueeze(tensor: &Self::Tensor, axis: usize) -> Self::Tensor {
        ShapeOperations::unsqueeze(tensor, axis)
    }

    fn tensor_transpose(tensor: &Self::Tensor) -> Self::Tensor {
        ShapeOperations::transpose(tensor)
    }

    fn tensor_matmul(a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        LinearAlgebra::matmul(a, b)
    }

    fn tensor_cholesky(matrix: &Self::Tensor) -> Self::Tensor {
        LinearAlgebra::cholesky(matrix)
    }

    fn tensor_solve_triangular_lower(l: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        LinearAlgebra::solve_triangular_lower(l, b)
    }

    fn tensor_solve_triangular_upper(u: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        LinearAlgebra::solve_triangular_upper(u, b)
    }

    fn tensor_solve_cholesky(matrix: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        LinearAlgebra::solve_cholesky(matrix, b)
    }

    fn tensor_sum_axis(tensor: &Self::Tensor, axis: usize) -> Self::Tensor {
        ReductionOperations::sum_axis(tensor, axis)
    }

    fn tensor_mean_axis(tensor: &Self::Tensor, axis: usize) -> Self::Tensor {
        ReductionOperations::mean_axis(tensor, axis)
    }

    fn tensor_max_axis(tensor: &Self::Tensor, axis: usize) -> Self::Tensor {
        ReductionOperations::max_axis(tensor, axis)
    }

    fn tensor_min_axis(tensor: &Self::Tensor, axis: usize) -> Self::Tensor {
        ReductionOperations::min_axis(tensor, axis)
    }

    fn tensor_get(tensor: &Self::Tensor, indices: &[usize]) -> Self::Scalar {
        if tensor.shape.is_empty() {
            assert!(indices.is_empty(), "Cannot index 0D tensor with indices {indices:?}");
            return tensor.data[0];
        }

        let flat_idx = tensor.index_to_flat(indices);
        tensor.data[flat_idx]
    }

    fn tensor_slice(tensor: &Self::Tensor, axis: usize, index: usize) -> Self::Tensor {
        assert!(axis < tensor.shape.len());
        assert!(index < tensor.shape[axis]);

        let mut new_shape = tensor.shape.clone();
        new_shape.remove(axis);

        let new_size: usize = new_shape.iter().product();
        let mut result = vec![F::zero(); new_size];
        let mut result_idx = 0;

        for i in 0..tensor.numel() {
            let indices = tensor.flat_to_index(i);
            if indices[axis] == index {
                result[result_idx] = tensor.data[i];
                result_idx += 1;
            }
        }

        SimpleTensor::new(result, new_shape)
    }

    fn tensor_gather(tensor: &Self::Tensor, indices: &[usize], axis: usize) -> Self::Tensor {
        assert!(axis < tensor.shape.len());

        let mut new_shape = tensor.shape.clone();
        new_shape[axis] = indices.len();

        let new_size: usize = new_shape.iter().product();
        let mut result = vec![F::zero(); new_size];

        for (gather_idx, &source_idx) in indices.iter().enumerate() {
            assert!(source_idx < tensor.shape[axis]);

            for i in 0..tensor.numel() {
                let mut src_indices = tensor.flat_to_index(i);
                if src_indices[axis] == source_idx {
                    src_indices[axis] = gather_idx;
                    let dst_flat = indices_to_flat(&src_indices, &new_shape);
                    result[dst_flat] = tensor.data[i];
                }
            }
        }

        SimpleTensor::new(result, new_shape)
    }

    fn tensor_concat(tensors: &[&Self::Tensor], axis: usize) -> Self::Tensor {
        assert!(!tensors.is_empty());

        let first_shape = &tensors[0].shape;
        assert!(axis < first_shape.len());

        // Check all tensors have compatible shapes
        for tensor in tensors.iter().skip(1) {
            assert_eq!(tensor.shape.len(), first_shape.len());
            for (i, (&dim1, &dim2)) in first_shape.iter().zip(&tensor.shape).enumerate() {
                if i != axis {
                    assert_eq!(dim1, dim2);
                }
            }
        }

        // Calculate result shape
        let mut result_shape = first_shape.clone();
        result_shape[axis] = tensors.iter().map(|t| t.shape[axis]).sum();

        let result_size: usize = result_shape.iter().product();
        let mut result = vec![F::zero(); result_size];

        let mut axis_offset = 0;
        for tensor in tensors {
            for i in 0..tensor.numel() {
                let mut indices = tensor.flat_to_index(i);
                indices[axis] += axis_offset;
                // Calculate destination flat index without creating a tensor
                let dst_flat = indices_to_flat(&indices, &result_shape);
                result[dst_flat] = tensor.data[i];
            }
            axis_offset += tensor.shape[axis];
        }

        SimpleTensor::new(result, result_shape)
    }

    fn tensor_split(tensor: &Self::Tensor, parts: usize, axis: usize) -> Vec<Self::Tensor> {
        assert!(axis < tensor.shape.len());
        assert_eq!(tensor.shape[axis] % parts, 0);

        let split_size = tensor.shape[axis] / parts;
        let mut results = Vec::new();

        for part in 0..parts {
            let start_idx = part * split_size;
            let mut split_shape = tensor.shape.clone();
            split_shape[axis] = split_size;

            let split_numel: usize = split_shape.iter().product();
            let mut split_data = vec![F::zero(); split_numel];

            let mut dst_idx = 0;
            for i in 0..tensor.numel() {
                let indices = tensor.flat_to_index(i);
                if indices[axis] >= start_idx && indices[axis] < start_idx + split_size {
                    split_data[dst_idx] = tensor.data[i];
                    dst_idx += 1;
                }
            }

            results.push(SimpleTensor::new(split_data, split_shape));
        }

        results
    }

    fn tensor_where(condition: &Self::BoolTensor, true_vals: &Self::Tensor, false_vals: &Self::Tensor) -> Self::Tensor {
        assert_eq!(condition.shape, true_vals.shape);
        assert_eq!(condition.shape, false_vals.shape);

        let result_data: Vec<F> = condition
            .data
            .iter()
            .zip(&true_vals.data)
            .zip(&false_vals.data)
            .map(|((&cond, &t), &f)| if cond { t } else { f })
            .collect();

        SimpleTensor::new(result_data, condition.shape.clone())
    }

    fn tensor_eq(a: &Self::Tensor, b: &Self::Tensor) -> Self::BoolTensor {
        assert_eq!(a.shape, b.shape);

        let result_data: Vec<bool> = a.data.iter().zip(&b.data).map(|(&x, &y)| x == y).collect();

        SimpleBoolTensor::new(result_data, a.shape.clone())
    }

    fn tensor_lt(a: &Self::Tensor, b: &Self::Tensor) -> Self::BoolTensor {
        assert_eq!(a.shape, b.shape);

        let result_data: Vec<bool> = a.data.iter().zip(&b.data).map(|(&x, &y)| x < y).collect();

        SimpleBoolTensor::new(result_data, a.shape.clone())
    }

    fn tensor_gt(a: &Self::Tensor, b: &Self::Tensor) -> Self::BoolTensor {
        assert_eq!(a.shape, b.shape);

        let result_data: Vec<bool> = a.data.iter().zip(&b.data).map(|(&x, &y)| x > y).collect();

        SimpleBoolTensor::new(result_data, a.shape.clone())
    }

    fn tensor_isnan(tensor: &Self::Tensor) -> Self::BoolTensor {
        let result_data: Vec<bool> = tensor.data.iter().map(|&x| x.is_nan()).collect();

        SimpleBoolTensor::new(result_data, tensor.shape.clone())
    }

    fn tensor_isinf(tensor: &Self::Tensor) -> Self::BoolTensor {
        let result_data: Vec<bool> = tensor.data.iter().map(|&x| x.is_infinite()).collect();

        SimpleBoolTensor::new(result_data, tensor.shape.clone())
    }

    fn tensor_isfinite(tensor: &Self::Tensor) -> Self::BoolTensor {
        let result_data: Vec<bool> = tensor.data.iter().map(|&x| x.is_finite()).collect();

        SimpleBoolTensor::new(result_data, tensor.shape.clone())
    }

    fn tensor_to_bool(tensor: &Self::BoolTensor) -> Vec<bool> {
        tensor.data.clone()
    }
}
*/

// Implement TensorOps for SimpleTensor
use super::tensor_ops::TensorOps;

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
