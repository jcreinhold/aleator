//! Reduction operations for `BaseTensor`
//!
//! This module contains operations that reduce tensor dimensions:
//! sum, mean, max, and min along specified axes.

use super::{BaseTensor, indices_to_flat};
use num_traits::{Float, FromPrimitive};

/// Reduction operations for `BaseTensor`
#[allow(dead_code)]
pub(super) struct ReductionOperations;

#[allow(dead_code)]
impl ReductionOperations {
    /// Sum along specified axis
    pub fn sum_axis<F: Float + std::iter::Sum + std::ops::AddAssign>(
        tensor: &BaseTensor<F>,
        axis: usize,
    ) -> BaseTensor<F> {
        assert!(axis < tensor.shape.len());

        let mut new_shape = tensor.shape.clone();
        new_shape.remove(axis);

        if new_shape.is_empty() {
            // Result is a scalar
            let sum: F = tensor.data.iter().copied().sum();
            return BaseTensor::new(vec![sum], vec![]);
        }

        let new_size: usize = new_shape.iter().product();
        let mut result = vec![F::zero(); new_size];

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

        BaseTensor::new(result, new_shape)
    }

    /// Mean along specified axis
    pub fn mean_axis<F: Float + std::iter::Sum + FromPrimitive + std::ops::AddAssign>(
        tensor: &BaseTensor<F>,
        axis: usize,
    ) -> BaseTensor<F> {
        let sum = Self::sum_axis(tensor, axis);
        let axis_size = F::from(tensor.shape[axis]).unwrap();

        let result_data: Vec<F> = sum.data.iter().map(|&x| x / axis_size).collect();
        BaseTensor::new(result_data, sum.shape)
    }

    /// Maximum along specified axis
    pub fn max_axis<F: Float>(tensor: &BaseTensor<F>, axis: usize) -> BaseTensor<F> {
        assert!(axis < tensor.shape.len());

        let mut new_shape = tensor.shape.clone();
        new_shape.remove(axis);

        let new_size: usize = new_shape.iter().product();
        let mut result = vec![F::neg_infinity(); new_size];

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

        BaseTensor::new(result, new_shape)
    }

    /// Minimum along specified axis
    pub fn min_axis<F: Float>(tensor: &BaseTensor<F>, axis: usize) -> BaseTensor<F> {
        assert!(axis < tensor.shape.len());

        let mut new_shape = tensor.shape.clone();
        new_shape.remove(axis);

        let new_size: usize = new_shape.iter().product();
        let mut result = vec![F::infinity(); new_size];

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

        BaseTensor::new(result, new_shape)
    }
}
