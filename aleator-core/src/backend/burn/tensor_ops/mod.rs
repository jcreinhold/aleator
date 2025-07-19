//! Tensor operations module for Burn backend
//!
//! This module organizes tensor operations into focused submodules:
//! - `shape`: Shape manipulation (reshape, transpose, squeeze, etc.)
//! - `linalg`: Linear algebra (matmul, Cholesky, triangular solvers)
//! - `reduction`: Reduction operations (sum, mean, max, min)
//! - `indexing`: Indexing, slicing, concatenation, and splitting
//! - `comparison`: Comparison and conditional operations

mod comparison;
mod indexing;
mod linalg;
mod reduction;
mod shape;

use super::backend_impl::BurnBackend;
use super::types::{BurnBoolTensor, BurnTensor};
use crate::backend::{ComputationBackend, TensorBackend};
use burn::prelude::*;

// Main TensorBackend implementation that delegates to submodules
impl<B: Backend> TensorBackend for BurnBackend<B> {
    type BoolTensor = BurnBoolTensor<B>;

    // === Tensor Creation ===

    fn zeros(shape: &[usize]) -> Self::Tensor {
        let tensor = Tensor::<B, 1>::zeros([shape.iter().product()], &B::Device::default());
        BurnTensor::from_tensor(tensor, shape.to_vec())
    }

    fn ones(shape: &[usize]) -> Self::Tensor {
        let tensor = Tensor::<B, 1>::ones([shape.iter().product()], &B::Device::default());
        BurnTensor::from_tensor(tensor, shape.to_vec())
    }

    fn tensor_from_slice(data: &[Self::Scalar], shape: &[usize]) -> Self::Tensor {
        let values: Vec<f64> = data.iter().map(Self::to_f64).collect();
        BurnTensor::new(&values, shape.to_vec())
    }

    fn tensor_shape(tensor: &Self::Tensor) -> Vec<usize> {
        tensor.shape().to_vec()
    }

    fn tensor_to_vec(tensor: &Self::Tensor) -> Vec<Self::Scalar> {
        tensor.to_vec().into_iter().map(Self::from_f64).collect()
    }

    // === Shape Operations ===

    fn tensor_reshape(tensor: &Self::Tensor, shape: &[usize]) -> Self::Tensor {
        Self::tensor_reshape(tensor, shape)
    }

    fn tensor_broadcast(tensor: &Self::Tensor, target_shape: &[usize]) -> Self::Tensor {
        Self::tensor_broadcast(tensor, target_shape)
    }

    fn tensor_squeeze(tensor: &Self::Tensor) -> Self::Tensor {
        Self::tensor_squeeze(tensor)
    }

    fn tensor_unsqueeze(tensor: &Self::Tensor, axis: usize) -> Self::Tensor {
        Self::tensor_unsqueeze(tensor, axis)
    }

    fn tensor_transpose(tensor: &Self::Tensor) -> Self::Tensor {
        Self::tensor_transpose(tensor)
    }

    // === Linear Algebra ===

    fn tensor_matmul(a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        Self::tensor_matmul(a, b)
    }

    fn tensor_cholesky(matrix: &Self::Tensor) -> Self::Tensor {
        Self::tensor_cholesky(matrix)
    }

    fn tensor_solve_triangular_lower(l: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        Self::tensor_solve_triangular_lower(l, b)
    }

    fn tensor_solve_triangular_upper(u: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        Self::tensor_solve_triangular_upper(u, b)
    }

    fn tensor_solve_cholesky(matrix: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        Self::tensor_solve_cholesky(matrix, b)
    }

    // === Reduction Operations ===

    fn tensor_sum_axis(tensor: &Self::Tensor, axis: usize) -> Self::Tensor {
        Self::tensor_sum_axis(tensor, axis)
    }

    fn tensor_mean_axis(tensor: &Self::Tensor, axis: usize) -> Self::Tensor {
        Self::tensor_mean_axis(tensor, axis)
    }

    fn tensor_max_axis(tensor: &Self::Tensor, axis: usize) -> Self::Tensor {
        Self::tensor_max_axis(tensor, axis)
    }

    fn tensor_min_axis(tensor: &Self::Tensor, axis: usize) -> Self::Tensor {
        Self::tensor_min_axis(tensor, axis)
    }

    // === Indexing and Slicing ===

    fn tensor_get(tensor: &Self::Tensor, indices: &[usize]) -> Self::Scalar {
        Self::tensor_get(tensor, indices)
    }

    fn tensor_slice(tensor: &Self::Tensor, axis: usize, index: usize) -> Self::Tensor {
        Self::tensor_slice(tensor, axis, index)
    }

    fn tensor_gather(tensor: &Self::Tensor, indices: &[usize], axis: usize) -> Self::Tensor {
        Self::tensor_gather(tensor, indices, axis)
    }

    fn tensor_concat(tensors: &[&Self::Tensor], axis: usize) -> Self::Tensor {
        Self::tensor_concat(tensors, axis)
    }

    fn tensor_split(tensor: &Self::Tensor, parts: usize, axis: usize) -> Vec<Self::Tensor> {
        Self::tensor_split(tensor, parts, axis)
    }

    // === Conditional Operations ===

    fn tensor_where(condition: &Self::BoolTensor, true_vals: &Self::Tensor, false_vals: &Self::Tensor) -> Self::Tensor {
        Self::tensor_where(condition, true_vals, false_vals)
    }

    // === Comparison Operations ===

    fn tensor_eq(a: &Self::Tensor, b: &Self::Tensor) -> Self::BoolTensor {
        Self::tensor_eq(a, b)
    }

    fn tensor_lt(a: &Self::Tensor, b: &Self::Tensor) -> Self::BoolTensor {
        Self::tensor_lt(a, b)
    }

    fn tensor_gt(a: &Self::Tensor, b: &Self::Tensor) -> Self::BoolTensor {
        Self::tensor_gt(a, b)
    }

    // === Special Value Checks ===

    fn tensor_isnan(tensor: &Self::Tensor) -> Self::BoolTensor {
        Self::tensor_isnan(tensor)
    }

    fn tensor_isinf(tensor: &Self::Tensor) -> Self::BoolTensor {
        Self::tensor_isinf(tensor)
    }

    fn tensor_isfinite(tensor: &Self::Tensor) -> Self::BoolTensor {
        Self::tensor_isfinite(tensor)
    }

    // === Conversion ===

    fn tensor_to_bool(tensor: &Self::BoolTensor) -> Vec<bool> {
        Self::tensor_to_bool(tensor)
    }
}
