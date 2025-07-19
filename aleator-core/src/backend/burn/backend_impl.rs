//! Core `ComputationBackend` implementation for Burn
//!
//! This module provides the main `BurnBackend` struct and its implementation
//! of the `ComputationBackend` trait, enabling Aleator to use Burn's tensor
//! operations and automatic differentiation capabilities.

use super::types::{BurnScalar, BurnTensor};
use crate::backend::ComputationBackend;
use burn::prelude::*;
use std::fmt::Debug;

/// Burn backend implementation for Aleator
///
/// This backend implements `ComputationBackend` using Burn's tensor operations,
/// enabling automatic differentiation for gradient-based inference algorithms.
///
/// # Type Parameters
///
/// * `B` - The underlying Burn backend (e.g., `Autodiff<NdArray>`)
///
/// # Performance Notes
///
/// - All operations are inlined for zero-cost abstraction
/// - Tensor operations are optimized by Burn's JIT compiler
/// - Memory management is handled by Burn's memory pool
#[derive(Debug, Clone, Default)]
pub struct BurnBackend<B: Backend> {
    _phantom: std::marker::PhantomData<B>,
}

#[allow(clippy::arithmetic_side_effects)]
impl<B: Backend> ComputationBackend for BurnBackend<B> {
    type Scalar = BurnScalar<B>;
    type Tensor = BurnTensor<B>;

    #[inline]
    fn from_f64(x: f64) -> Self::Scalar {
        BurnScalar::new(Tensor::from_floats([x], &B::Device::default()))
    }

    #[inline]
    fn to_f64(x: &Self::Scalar) -> f64 {
        x.tensor.clone().into_scalar().elem::<f64>()
    }

    #[inline]
    fn add(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar {
        BurnScalar::new(a.tensor.clone() + b.tensor.clone())
    }

    #[inline]
    fn sub(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar {
        BurnScalar::new(a.tensor.clone() - b.tensor.clone())
    }

    #[inline]
    fn mul(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar {
        BurnScalar::new(a.tensor.clone() * b.tensor.clone())
    }

    #[inline]
    fn div(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar {
        BurnScalar::new(a.tensor.clone() / b.tensor.clone())
    }

    #[inline]
    fn neg(a: &Self::Scalar) -> Self::Scalar {
        BurnScalar::new(-a.tensor.clone())
    }

    #[inline]
    fn abs(a: &Self::Scalar) -> Self::Scalar {
        BurnScalar::new(a.tensor.clone().abs())
    }

    #[inline]
    fn exp(a: &Self::Scalar) -> Self::Scalar {
        BurnScalar::new(a.tensor.clone().exp())
    }

    #[inline]
    fn log(a: &Self::Scalar) -> Self::Scalar {
        BurnScalar::new(a.tensor.clone().log())
    }

    #[inline]
    fn sqrt(a: &Self::Scalar) -> Self::Scalar {
        BurnScalar::new(a.tensor.clone().sqrt())
    }

    #[inline]
    fn pow(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar {
        BurnScalar::new(a.tensor.clone().powf(b.tensor.clone()))
    }

    #[inline]
    fn sin(a: &Self::Scalar) -> Self::Scalar {
        BurnScalar::new(a.tensor.clone().sin())
    }

    #[inline]
    fn cos(a: &Self::Scalar) -> Self::Scalar {
        BurnScalar::new(a.tensor.clone().cos())
    }

    #[inline]
    fn is_finite(a: &Self::Scalar) -> bool {
        a.tensor.clone().into_scalar().elem::<f64>().is_finite()
    }

    #[inline]
    fn is_nan(a: &Self::Scalar) -> bool {
        a.tensor.clone().into_scalar().elem::<f64>().is_nan()
    }

    #[inline]
    fn max(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar {
        let a_val = a.tensor.clone().into_scalar().elem::<f64>();
        let b_val = b.tensor.clone().into_scalar().elem::<f64>();

        if a_val.is_nan() || b_val.is_nan() {
            Self::from_f64(f64::NAN)
        } else if a_val >= b_val {
            a.clone()
        } else {
            b.clone()
        }
    }

    #[inline]
    fn min(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar {
        let a_val = a.tensor.clone().into_scalar().elem::<f64>();
        let b_val = b.tensor.clone().into_scalar().elem::<f64>();

        if a_val.is_nan() || b_val.is_nan() {
            Self::from_f64(f64::NAN)
        } else if a_val <= b_val {
            a.clone()
        } else {
            b.clone()
        }
    }

    #[inline]
    fn fma(a: &Self::Scalar, b: &Self::Scalar, c: &Self::Scalar) -> Self::Scalar {
        BurnScalar::new((a.tensor.clone() * b.tensor.clone()) + c.tensor.clone())
    }

    #[inline]
    fn log1p(a: &Self::Scalar) -> Self::Scalar {
        BurnScalar::new((Self::from_f64(1.0).tensor + a.tensor.clone()).log())
    }

    #[inline]
    fn expm1(a: &Self::Scalar) -> Self::Scalar {
        BurnScalar::new(a.tensor.clone().exp() - Self::from_f64(1.0).tensor)
    }

    // === Tensor Operations ===

    #[inline]
    fn scalars_to_tensor(scalars: &[Self::Scalar]) -> Self::Tensor {
        let values: Vec<f64> = scalars.iter().map(Self::to_f64).collect();
        BurnTensor::new(&values, vec![scalars.len()])
    }

    #[inline]
    fn tensor_to_scalars(tensor: &Self::Tensor) -> Vec<Self::Scalar> {
        let values = tensor.to_vec();
        values.into_iter().map(Self::from_f64).collect()
    }

    #[inline]
    fn broadcast_scalar(scalar: &Self::Scalar, count: usize) -> Self::Tensor {
        let value = Self::to_f64(scalar);
        let values = vec![value; count];
        BurnTensor::new(&values, vec![count])
    }

    #[inline]
    fn tensor_len(tensor: &Self::Tensor) -> usize {
        tensor.numel()
    }

    #[inline]
    fn tensor_add(a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        assert_eq!(a.shape(), b.shape(), "Tensor shapes must match for addition");
        let result = a.data().clone() + b.data().clone();
        BurnTensor::from_tensor(result, a.shape.clone())
    }

    #[inline]
    fn tensor_mul(a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        assert_eq!(a.shape(), b.shape(), "Tensor shapes must match for multiplication");
        let result = a.data().clone() * b.data().clone();
        BurnTensor::from_tensor(result, a.shape.clone())
    }

    #[inline]
    fn tensor_mul_scalar(tensor: &Self::Tensor, scalar: &Self::Scalar) -> Self::Tensor {
        let result = tensor.data().clone() * scalar.tensor.clone();
        BurnTensor::from_tensor(result, tensor.shape.clone())
    }

    #[inline]
    fn tensor_add_scalar(tensor: &Self::Tensor, scalar: &Self::Scalar) -> Self::Tensor {
        let result = tensor.data().clone() + scalar.tensor.clone();
        BurnTensor::from_tensor(result, tensor.shape.clone())
    }

    #[inline]
    fn tensor_sum(tensor: &Self::Tensor) -> Self::Scalar {
        BurnScalar::new(tensor.data().clone().sum())
    }

    #[inline]
    fn tensor_exp(tensor: &Self::Tensor) -> Self::Tensor {
        let result = tensor.data().clone().exp();
        BurnTensor::from_tensor(result, tensor.shape.clone())
    }

    #[inline]
    fn tensor_log(tensor: &Self::Tensor) -> Self::Tensor {
        let result = tensor.data().clone().log();
        BurnTensor::from_tensor(result, tensor.shape.clone())
    }
}
