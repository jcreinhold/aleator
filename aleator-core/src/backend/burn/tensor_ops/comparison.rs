//! Comparison and conditional operations for Burn backend

use crate::backend::burn::{BurnBackend, BurnBoolTensor, BurnTensor};
use burn::prelude::*;

impl<B: Backend> BurnBackend<B> {
    pub(super) fn tensor_where(
        condition: &BurnBoolTensor<B>,
        true_vals: &BurnTensor<B>,
        false_vals: &BurnTensor<B>,
    ) -> BurnTensor<B> {
        assert_eq!(condition.shape, true_vals.shape());
        assert_eq!(condition.shape, false_vals.shape());

        let cond_data = condition.to_vec();
        let true_data = true_vals.to_vec();
        let false_data = false_vals.to_vec();

        let result_data: Vec<f64> = cond_data
            .iter()
            .zip(true_data.iter())
            .zip(false_data.iter())
            .map(|((&cond, &t), &f)| if cond { t } else { f })
            .collect();

        BurnTensor::new(&result_data, condition.shape.clone())
    }

    pub(super) fn tensor_eq(a: &BurnTensor<B>, b: &BurnTensor<B>) -> BurnBoolTensor<B> {
        assert_eq!(a.shape(), b.shape());

        let a_data = a.to_vec();
        let b_data = b.to_vec();

        let result_data: Vec<bool> = a_data.iter().zip(b_data.iter()).map(|(&x, &y)| x == y).collect();

        BurnBoolTensor::new(result_data, a.shape().to_vec())
    }

    pub(super) fn tensor_lt(a: &BurnTensor<B>, b: &BurnTensor<B>) -> BurnBoolTensor<B> {
        assert_eq!(a.shape(), b.shape());

        let a_data = a.to_vec();
        let b_data = b.to_vec();

        let result_data: Vec<bool> = a_data.iter().zip(b_data.iter()).map(|(&x, &y)| x < y).collect();

        BurnBoolTensor::new(result_data, a.shape().to_vec())
    }

    pub(super) fn tensor_gt(a: &BurnTensor<B>, b: &BurnTensor<B>) -> BurnBoolTensor<B> {
        assert_eq!(a.shape(), b.shape());

        let a_data = a.to_vec();
        let b_data = b.to_vec();

        let result_data: Vec<bool> = a_data.iter().zip(b_data.iter()).map(|(&x, &y)| x > y).collect();

        BurnBoolTensor::new(result_data, a.shape().to_vec())
    }

    pub(super) fn tensor_isnan(tensor: &BurnTensor<B>) -> BurnBoolTensor<B> {
        let data = tensor.to_vec();
        let result_data: Vec<bool> = data.iter().map(|&x| x.is_nan()).collect();
        BurnBoolTensor::new(result_data, tensor.shape().to_vec())
    }

    pub(super) fn tensor_isinf(tensor: &BurnTensor<B>) -> BurnBoolTensor<B> {
        let data = tensor.to_vec();
        let result_data: Vec<bool> = data.iter().map(|&x| x.is_infinite()).collect();
        BurnBoolTensor::new(result_data, tensor.shape().to_vec())
    }

    pub(super) fn tensor_isfinite(tensor: &BurnTensor<B>) -> BurnBoolTensor<B> {
        let data = tensor.to_vec();
        let result_data: Vec<bool> = data.iter().map(|&x| x.is_finite()).collect();
        BurnBoolTensor::new(result_data, tensor.shape().to_vec())
    }

    pub(super) fn tensor_to_bool(tensor: &BurnBoolTensor<B>) -> Vec<bool> {
        tensor.to_vec()
    }
}
