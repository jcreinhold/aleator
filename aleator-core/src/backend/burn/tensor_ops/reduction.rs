//! Reduction operations for Burn backend

use crate::backend::burn::{BurnBackend, BurnTensor};
use burn::prelude::*;

impl<B: Backend> BurnBackend<B> {
    pub(super) fn tensor_sum_axis(tensor: &BurnTensor<B>, axis: usize) -> BurnTensor<B> {
        let shape = tensor.shape();
        assert!(axis < shape.len());

        let mut new_shape = shape.to_vec();
        new_shape.remove(axis);

        if new_shape.is_empty() {
            // Result is a scalar
            let sum: f64 = tensor.to_vec().iter().sum();
            return BurnTensor::new(&[sum], vec![]);
        }

        let new_size: usize = new_shape.iter().product();
        let mut result = vec![0.0; new_size];
        let data = tensor.to_vec();

        // Compute strides
        let mut strides = vec![1; shape.len()];
        for i in (0..shape.len() - 1).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }

        // Sum along axis
        for i in 0..data.len() {
            let mut indices = vec![0; shape.len()];
            let mut temp = i;
            for j in 0..shape.len() {
                indices[j] = temp / strides[j];
                temp %= strides[j];
            }

            indices.remove(axis);

            let mut dst_idx = 0;
            let mut dst_stride = 1;
            for j in (0..new_shape.len()).rev() {
                dst_idx += indices[j] * dst_stride;
                dst_stride *= new_shape[j];
            }

            result[dst_idx] += data[i];
        }

        BurnTensor::new(&result, new_shape)
    }

    pub(super) fn tensor_mean_axis(tensor: &BurnTensor<B>, axis: usize) -> BurnTensor<B> {
        let sum = Self::tensor_sum_axis(tensor, axis);
        let axis_size = tensor.shape()[axis] as f64;

        let mut result_data = sum.to_vec();
        for val in &mut result_data {
            *val /= axis_size;
        }

        BurnTensor::new(&result_data, sum.shape().to_vec())
    }

    pub(super) fn tensor_max_axis(tensor: &BurnTensor<B>, axis: usize) -> BurnTensor<B> {
        let shape = tensor.shape();
        assert!(axis < shape.len());

        let mut new_shape = shape.to_vec();
        new_shape.remove(axis);

        let new_size: usize = new_shape.iter().product();
        let mut result = vec![f64::NEG_INFINITY; new_size];
        let data = tensor.to_vec();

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

            indices.remove(axis);

            let mut dst_idx = 0;
            let mut dst_stride = 1;
            for j in (0..new_shape.len()).rev() {
                dst_idx += indices[j] * dst_stride;
                dst_stride *= new_shape[j];
            }

            result[dst_idx] = result[dst_idx].max(data[i]);
        }

        BurnTensor::new(&result, new_shape)
    }

    pub(super) fn tensor_min_axis(tensor: &BurnTensor<B>, axis: usize) -> BurnTensor<B> {
        let shape = tensor.shape();
        assert!(axis < shape.len());

        let mut new_shape = shape.to_vec();
        new_shape.remove(axis);

        let new_size: usize = new_shape.iter().product();
        let mut result = vec![f64::INFINITY; new_size];
        let data = tensor.to_vec();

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

            indices.remove(axis);

            let mut dst_idx = 0;
            let mut dst_stride = 1;
            for j in (0..new_shape.len()).rev() {
                dst_idx += indices[j] * dst_stride;
                dst_stride *= new_shape[j];
            }

            result[dst_idx] = result[dst_idx].min(data[i]);
        }

        BurnTensor::new(&result, new_shape)
    }
}
