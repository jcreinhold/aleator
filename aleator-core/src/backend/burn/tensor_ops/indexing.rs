//! Indexing and slicing operations for Burn backend

use crate::backend::ComputationBackend;
use crate::backend::burn::{BurnBackend, BurnTensor};
use burn::prelude::*;

impl<B: Backend> BurnBackend<B> {
    pub(super) fn tensor_get(tensor: &BurnTensor<B>, indices: &[usize]) -> <Self as ComputationBackend>::Scalar {
        let shape = tensor.shape();
        assert_eq!(indices.len(), shape.len());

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

        let data = tensor.to_vec();
        Self::from_f64(data[flat_idx])
    }

    pub(super) fn tensor_slice(tensor: &BurnTensor<B>, axis: usize, index: usize) -> BurnTensor<B> {
        let shape = tensor.shape();
        assert!(axis < shape.len());
        assert!(index < shape[axis]);

        let mut new_shape = shape.to_vec();
        new_shape.remove(axis);

        let new_size: usize = new_shape.iter().product();
        let mut result = vec![0.0; new_size];
        let data = tensor.to_vec();

        let mut result_idx = 0;

        // Compute strides
        let mut strides = vec![1; shape.len()];
        for i in (0..shape.len() - 1).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }

        for i in 0..data.len() {
            let mut indices = vec![0; shape.len()];
            let mut temp = i;
            for j in 0..shape.len() {
                indices[j] = temp / strides[j];
                temp %= strides[j];
            }

            if indices[axis] == index {
                result[result_idx] = data[i];
                result_idx += 1;
            }
        }

        BurnTensor::new(&result, new_shape)
    }

    pub(super) fn tensor_gather(tensor: &BurnTensor<B>, indices: &[usize], axis: usize) -> BurnTensor<B> {
        let shape = tensor.shape();
        assert!(axis < shape.len());

        let mut new_shape = shape.to_vec();
        new_shape[axis] = indices.len();

        let new_size: usize = new_shape.iter().product();
        let mut result = vec![0.0; new_size];

        for (gather_idx, &source_idx) in indices.iter().enumerate() {
            assert!(source_idx < shape[axis]);

            let slice = Self::tensor_slice(tensor, axis, source_idx);
            let slice_data = slice.to_vec();

            let slice_size = slice_data.len();
            let start_idx = gather_idx * slice_size;

            result[start_idx..start_idx + slice_size].copy_from_slice(&slice_data);
        }

        BurnTensor::new(&result, new_shape)
    }

    pub(super) fn tensor_concat(tensors: &[&BurnTensor<B>], axis: usize) -> BurnTensor<B> {
        assert!(!tensors.is_empty());

        let first_shape = tensors[0].shape();
        assert!(axis < first_shape.len());

        // Check all tensors have compatible shapes
        for tensor in tensors.iter().skip(1) {
            assert_eq!(tensor.shape().len(), first_shape.len());
            for (i, (&dim1, &dim2)) in first_shape.iter().zip(tensor.shape()).enumerate() {
                if i != axis {
                    assert_eq!(dim1, dim2);
                }
            }
        }

        // Calculate result shape
        let mut result_shape = first_shape.to_vec();
        result_shape[axis] = tensors.iter().map(|t| t.shape()[axis]).sum();

        let result_size: usize = result_shape.iter().product();
        let mut result = vec![0.0; result_size];

        // Copy data from each tensor
        let mut axis_offset = 0;
        for tensor in tensors {
            let tensor_data = tensor.to_vec();
            let tensor_shape = tensor.shape();

            // Compute strides
            let mut strides = vec![1; tensor_shape.len()];
            for i in (0..tensor_shape.len() - 1).rev() {
                strides[i] = strides[i + 1] * tensor_shape[i + 1];
            }

            let mut result_strides = vec![1; result_shape.len()];
            for i in (0..result_shape.len() - 1).rev() {
                result_strides[i] = result_strides[i + 1] * result_shape[i + 1];
            }

            for i in 0..tensor_data.len() {
                let mut indices = vec![0; tensor_shape.len()];
                let mut temp = i;
                for j in 0..tensor_shape.len() {
                    indices[j] = temp / strides[j];
                    temp %= strides[j];
                }

                indices[axis] += axis_offset;

                let mut dst_idx = 0;
                for j in 0..result_shape.len() {
                    dst_idx += indices[j] * result_strides[j];
                }

                result[dst_idx] = tensor_data[i];
            }

            axis_offset += tensor_shape[axis];
        }

        BurnTensor::new(&result, result_shape)
    }

    pub(super) fn tensor_split(tensor: &BurnTensor<B>, parts: usize, axis: usize) -> Vec<BurnTensor<B>> {
        let shape = tensor.shape();
        assert!(axis < shape.len());
        assert_eq!(shape[axis] % parts, 0);

        let split_size = shape[axis] / parts;
        let mut results = Vec::new();

        for part in 0..parts {
            let start_idx = part * split_size;
            let indices: Vec<_> = (start_idx..start_idx + split_size).collect();
            let split = Self::tensor_gather(tensor, &indices, axis);
            results.push(split);
        }

        results
    }
}
