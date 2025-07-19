//! Shape manipulation operations for Burn backend

use crate::backend::burn::{BurnBackend, BurnTensor};
use burn::prelude::*;

// Shape manipulation operations
impl<B: Backend> BurnBackend<B> {
    pub(super) fn tensor_reshape(tensor: &BurnTensor<B>, shape: &[usize]) -> BurnTensor<B> {
        let new_size: usize = shape.iter().product();
        assert_eq!(
            tensor.numel(),
            new_size,
            "Cannot reshape tensor of size {} to shape {:?}",
            tensor.numel(),
            shape
        );

        // Use Burn's native reshape
        let reshaped = tensor.data().clone().reshape([new_size]);
        BurnTensor::from_tensor(reshaped, shape.to_vec())
    }

    pub(super) fn tensor_broadcast(tensor: &BurnTensor<B>, target_shape: &[usize]) -> BurnTensor<B> {
        let src_shape = tensor.shape();

        // Check if broadcast is valid
        assert!(src_shape.len() <= target_shape.len());

        for (src_dim, target_dim) in src_shape.iter().rev().zip(target_shape.iter().rev()) {
            assert!(
                *src_dim == 1 || src_dim == target_dim,
                "Cannot broadcast shape {src_shape:?} to {target_shape:?}"
            );
        }

        // Manual broadcasting for now
        let target_size: usize = target_shape.iter().product();
        let mut result = vec![0.0; target_size];
        let src_data = tensor.to_vec();

        for i in 0..target_size {
            let mut src_idx = 0;
            let mut remaining = i;
            let mut stride = 1;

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

            result[i] = src_data[src_idx];
        }

        BurnTensor::new(&result, target_shape.to_vec())
    }

    pub(super) fn tensor_squeeze(tensor: &BurnTensor<B>) -> BurnTensor<B> {
        let new_shape: Vec<_> = tensor.shape().iter().filter(|&&dim| dim != 1).copied().collect();

        if new_shape.is_empty() {
            // If all dimensions are 1, keep at least one dimension
            BurnTensor::new(&tensor.to_vec(), vec![1])
        } else {
            let data = tensor.to_vec();
            BurnTensor::new(&data, new_shape)
        }
    }

    pub(super) fn tensor_unsqueeze(tensor: &BurnTensor<B>, axis: usize) -> BurnTensor<B> {
        assert!(axis <= tensor.shape().len());

        let mut new_shape = tensor.shape().to_vec();
        new_shape.insert(axis, 1);

        let data = tensor.to_vec();
        BurnTensor::new(&data, new_shape)
    }

    pub(super) fn tensor_transpose(tensor: &BurnTensor<B>) -> BurnTensor<B> {
        let shape = tensor.shape();
        assert!(shape.len() >= 2, "Tensor must have at least 2 dimensions for transpose");

        if shape.len() == 2 {
            // For 2D tensors, we can use a more efficient approach
            let rows = shape[0];
            let cols = shape[1];
            let data = tensor.to_vec();
            let mut transposed = vec![0.0; data.len()];

            for i in 0..rows {
                for j in 0..cols {
                    transposed[j * rows + i] = data[i * cols + j];
                }
            }

            BurnTensor::new(&transposed, vec![cols, rows])
        } else {
            // For higher dimensions, transpose last two dimensions
            let mut new_shape = shape.to_vec();
            let rank = new_shape.len();
            new_shape.swap(rank - 2, rank - 1);

            let old_data = tensor.to_vec();
            let mut new_data = vec![0.0; old_data.len()];

            // Compute strides
            let mut old_strides = vec![1; rank];
            for i in (0..rank - 1).rev() {
                old_strides[i] = old_strides[i + 1] * shape[i + 1];
            }

            let mut new_strides = vec![1; rank];
            for i in (0..rank - 1).rev() {
                new_strides[i] = new_strides[i + 1] * new_shape[i + 1];
            }

            // Transpose by computing new indices
            for i in 0..old_data.len() {
                let mut old_indices = vec![0; rank];
                let mut temp = i;
                for j in 0..rank {
                    old_indices[j] = temp / old_strides[j];
                    temp %= old_strides[j];
                }

                // Swap last two dimensions
                old_indices.swap(rank - 2, rank - 1);

                // Compute new flat index
                let mut new_idx = 0;
                for j in 0..rank {
                    new_idx += old_indices[j] * new_strides[j];
                }

                new_data[new_idx] = old_data[i];
            }

            BurnTensor::new(&new_data, new_shape)
        }
    }
}
