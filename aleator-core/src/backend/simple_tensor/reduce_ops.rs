//! Reduction operations for `SimpleTensor`
//!
//! This module contains operations that reduce tensor dimensions:
//! sum, mean, max, and min along specified axes.

use super::{SimpleTensor, indices_to_flat};

/// Reduction operations for `SimpleTensor`
pub(super) struct ReductionOperations;

impl ReductionOperations {
    /// Sum along specified axis
    pub fn sum_axis(tensor: &SimpleTensor, axis: usize) -> SimpleTensor {
        assert!(axis < tensor.shape.len());

        let mut new_shape = tensor.shape.clone();
        new_shape.remove(axis);

        if new_shape.is_empty() {
            // Result is a scalar
            let sum: f64 = tensor.data.iter().sum();
            return SimpleTensor::new(vec![sum], vec![]);
        }

        let new_size: usize = new_shape.iter().product();
        let mut result = vec![0.0; new_size];

        for i in 0..tensor.numel() {
            let indices = tensor.flat_to_index(i);
            let mut reduced_indices = indices.clone();
            reduced_indices.remove(axis);

            let dst_flat = if reduced_indices.is_empty() {
                0
            } else {
                indices_to_flat(&reduced_indices, &new_shape)
            };

            result[dst_flat] += tensor.data[i];
        }

        SimpleTensor::new(result, new_shape)
    }

    /// Mean along specified axis
    pub fn mean_axis(tensor: &SimpleTensor, axis: usize) -> SimpleTensor {
        let sum = Self::sum_axis(tensor, axis);
        let axis_size = tensor.shape[axis] as f64;

        let result_data: Vec<f64> = sum.data.iter().map(|&x| x / axis_size).collect();
        SimpleTensor::new(result_data, sum.shape)
    }

    /// Maximum along specified axis
    pub fn max_axis(tensor: &SimpleTensor, axis: usize) -> SimpleTensor {
        assert!(axis < tensor.shape.len());

        let mut new_shape = tensor.shape.clone();
        new_shape.remove(axis);

        let new_size: usize = new_shape.iter().product();
        let mut result = vec![f64::NEG_INFINITY; new_size];

        for i in 0..tensor.numel() {
            let indices = tensor.flat_to_index(i);
            let mut reduced_indices = indices.clone();
            reduced_indices.remove(axis);

            let dst_flat = if reduced_indices.is_empty() {
                0
            } else {
                indices_to_flat(&reduced_indices, &new_shape)
            };

            result[dst_flat] = result[dst_flat].max(tensor.data[i]);
        }

        SimpleTensor::new(result, new_shape)
    }

    /// Minimum along specified axis
    pub fn min_axis(tensor: &SimpleTensor, axis: usize) -> SimpleTensor {
        assert!(axis < tensor.shape.len());

        let mut new_shape = tensor.shape.clone();
        new_shape.remove(axis);

        let new_size: usize = new_shape.iter().product();
        let mut result = vec![f64::INFINITY; new_size];

        for i in 0..tensor.numel() {
            let indices = tensor.flat_to_index(i);
            let mut reduced_indices = indices.clone();
            reduced_indices.remove(axis);

            let dst_flat = if reduced_indices.is_empty() {
                0
            } else {
                indices_to_flat(&reduced_indices, &new_shape)
            };

            result[dst_flat] = result[dst_flat].min(tensor.data[i]);
        }

        SimpleTensor::new(result, new_shape)
    }
}
