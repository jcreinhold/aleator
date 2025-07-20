//! Shape manipulation operations for `SimpleTensor`
//!
//! This module contains operations that change tensor shapes:
//! reshape, broadcast, squeeze, unsqueeze, and transpose.

#![allow(clippy::needless_range_loop)] // Explicit loops are clearer for tensor operations

use super::{SimpleTensor, indices_to_flat};
use num_traits::Float;

/// Shape manipulation operations for `SimpleTensor`
pub struct ShapeOperations;

impl ShapeOperations {
    /// Reshape tensor to new shape
    ///
    /// The total number of elements must remain the same
    ///
    /// # Panics
    ///
    /// Panics if the total number of elements in the new shape doesn't match
    /// the current tensor's element count.
    pub fn reshape<F: Float>(tensor: &SimpleTensor<F>, shape: &[usize]) -> SimpleTensor<F> {
        let expected_numel = if shape.is_empty() { 1 } else { shape.iter().product() };
        assert_eq!(
            tensor.numel(),
            expected_numel,
            "Cannot reshape tensor with {} elements to shape {:?} ({} elements)",
            tensor.numel(),
            shape,
            expected_numel
        );

        SimpleTensor::new(tensor.data.clone(), shape.to_vec())
    }

    /// Broadcast tensor to target shape
    ///
    /// Follows `NumPy` broadcasting rules
    ///
    /// # Panics
    ///
    /// Panics if the source shape is incompatible with the target shape
    /// according to broadcasting rules.
    pub fn broadcast<F: Float>(tensor: &SimpleTensor<F>, target_shape: &[usize]) -> SimpleTensor<F> {
        let src_shape = &tensor.shape;

        // Handle 0D tensor broadcasting
        if src_shape.is_empty() {
            // 0D tensor broadcasts to any shape by replicating the value
            let size = if target_shape.is_empty() {
                1
            } else {
                target_shape.iter().product()
            };
            let data = vec![tensor.data[0]; size];
            return SimpleTensor::new(data, target_shape.to_vec());
        }

        // Check if broadcast is valid
        assert!(src_shape.len() <= target_shape.len());

        for (src_dim, target_dim) in src_shape.iter().rev().zip(target_shape.iter().rev()) {
            assert!(
                *src_dim == 1 || src_dim == target_dim,
                "Cannot broadcast shape {src_shape:?} to {target_shape:?}"
            );
        }

        // Perform broadcasting
        let target_size: usize = target_shape.iter().product();
        let mut result = vec![F::zero(); target_size];

        for i in 0..target_size {
            let mut src_idx = 0;
            let mut remaining = i;
            let mut stride = 1;

            // Calculate source index considering broadcasting
            for (dim_idx, &target_dim) in target_shape.iter().enumerate().rev() {
                let coord = remaining % target_dim;
                remaining /= target_dim;

                if dim_idx >= target_shape.len() - src_shape.len() {
                    let src_dim_idx = dim_idx - (target_shape.len() - src_shape.len());
                    let src_dim = src_shape[src_dim_idx];
                    if src_dim > 1 {
                        src_idx += coord * stride;
                    }
                    stride *= src_dim;
                }
            }

            result[i] = tensor.data[src_idx];
        }

        SimpleTensor::new(result, target_shape.to_vec())
    }

    /// Remove dimensions of size 1
    pub fn squeeze<F: Float>(tensor: &SimpleTensor<F>) -> SimpleTensor<F> {
        // 0D tensors remain unchanged
        if tensor.shape.is_empty() {
            return tensor.clone();
        }

        let new_shape: Vec<usize> = tensor.shape.iter().filter(|&&dim| dim != 1).copied().collect();

        // If all dimensions were 1, result is a scalar
        let new_shape = if new_shape.is_empty() && !tensor.shape.is_empty() {
            vec![] // Convert to 0D tensor
        } else {
            new_shape
        };

        SimpleTensor::new(tensor.data.clone(), new_shape)
    }

    /// Add dimension of size 1 at specified axis
    ///
    /// # Panics
    ///
    /// Panics if the axis is out of bounds for the tensor's dimensions
    /// or if axis is not 0 for a 0D tensor.
    pub fn unsqueeze<F: Float>(tensor: &SimpleTensor<F>, axis: usize) -> SimpleTensor<F> {
        // For 0D tensor, axis must be 0
        if tensor.shape.is_empty() {
            assert_eq!(axis, 0, "Invalid axis {axis} for 0D tensor");
            return SimpleTensor::new(tensor.data.clone(), vec![1]);
        }

        assert!(
            axis <= tensor.shape.len(),
            "Invalid axis {} for tensor with {} dimensions",
            axis,
            tensor.shape.len()
        );

        let mut new_shape = tensor.shape.clone();
        new_shape.insert(axis, 1);

        SimpleTensor::new(tensor.data.clone(), new_shape)
    }

    /// Transpose last two dimensions
    ///
    /// # Panics
    ///
    /// Panics if the tensor has fewer than 2 dimensions.
    pub fn transpose<F: Float>(tensor: &SimpleTensor<F>) -> SimpleTensor<F> {
        assert!(tensor.shape.len() >= 2);

        let mut new_shape = tensor.shape.clone();
        let rank = new_shape.len();
        new_shape.swap(rank - 2, rank - 1);

        let mut result = vec![F::zero(); tensor.numel()];

        // Transpose by swapping last two dimensions
        for i in 0..tensor.numel() {
            let indices = tensor.flat_to_index(i);
            let mut transposed_indices = indices.clone();
            transposed_indices.swap(rank - 2, rank - 1);

            let src_flat = tensor.index_to_flat(&indices);
            let dst_flat = indices_to_flat(&transposed_indices, &new_shape);

            result[dst_flat] = tensor.data[src_flat];
        }

        SimpleTensor::new(result, new_shape)
    }
}
