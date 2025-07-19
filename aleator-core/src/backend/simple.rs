//! Simple f64-based backend implementation
//!
//! This module provides a zero-overhead backend using standard f64 arithmetic,
//! serving as the default backend for Aleator.

use crate::backend::simple_tensor::SimpleTensor;
use crate::backend::traits::ComputationBackend;

/// Simple backend using f64 for all computations.
///
/// This is the default backend, providing zero-overhead abstractions
/// for standard floating-point arithmetic.
///
/// # Example
///
/// ```
/// use aleator_core::backend::{ComputationBackend, SimpleBackend};
///
/// let x = SimpleBackend::from_f64(2.0);
/// let y = SimpleBackend::from_f64(3.0);
/// let z = SimpleBackend::mul(&x, &y);
/// assert_eq!(SimpleBackend::to_f64(&z), 6.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SimpleBackend;

impl ComputationBackend for SimpleBackend {
    type Scalar = f64;
    type Tensor = SimpleTensor;

    #[inline]
    fn from_f64(x: f64) -> Self::Scalar {
        x
    }

    #[inline]
    fn to_f64(x: &Self::Scalar) -> f64 {
        *x
    }

    #[inline]
    fn add(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar {
        *a + *b
    }

    #[inline]
    fn sub(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar {
        *a - *b
    }

    #[inline]
    fn mul(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar {
        *a * *b
    }

    #[inline]
    fn div(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar {
        *a / *b
    }

    #[inline]
    fn neg(x: &Self::Scalar) -> Self::Scalar {
        -*x
    }

    #[inline]
    fn exp(x: &Self::Scalar) -> Self::Scalar {
        x.exp()
    }

    #[inline]
    fn log(x: &Self::Scalar) -> Self::Scalar {
        x.ln()
    }

    #[inline]
    fn sqrt(x: &Self::Scalar) -> Self::Scalar {
        x.sqrt()
    }

    #[inline]
    fn pow(x: &Self::Scalar, y: &Self::Scalar) -> Self::Scalar {
        x.powf(*y)
    }

    #[inline]
    fn abs(x: &Self::Scalar) -> Self::Scalar {
        x.abs()
    }

    #[inline]
    fn sin(x: &Self::Scalar) -> Self::Scalar {
        x.sin()
    }

    #[inline]
    fn cos(x: &Self::Scalar) -> Self::Scalar {
        x.cos()
    }

    #[inline]
    fn is_finite(x: &Self::Scalar) -> bool {
        x.is_finite()
    }

    #[inline]
    fn is_nan(x: &Self::Scalar) -> bool {
        x.is_nan()
    }

    #[inline]
    fn max(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar {
        if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(*b) }
    }

    #[inline]
    fn min(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar {
        if a.is_nan() || b.is_nan() { f64::NAN } else { a.min(*b) }
    }

    #[inline]
    fn fma(a: &Self::Scalar, b: &Self::Scalar, c: &Self::Scalar) -> Self::Scalar {
        a.mul_add(*b, *c)
    }

    #[inline]
    fn log1p(x: &Self::Scalar) -> Self::Scalar {
        x.ln_1p()
    }

    #[inline]
    fn expm1(x: &Self::Scalar) -> Self::Scalar {
        x.exp_m1()
    }

    // === Tensor Operations ===

    #[inline]
    fn scalars_to_tensor(scalars: &[Self::Scalar]) -> Self::Tensor {
        SimpleTensor::new(scalars.to_vec(), vec![scalars.len()])
    }

    #[inline]
    fn tensor_to_scalars(tensor: &Self::Tensor) -> Vec<Self::Scalar> {
        tensor.data.clone()
    }

    #[inline]
    fn broadcast_scalar(scalar: &Self::Scalar, count: usize) -> Self::Tensor {
        SimpleTensor::new(vec![*scalar; count], vec![count])
    }

    #[inline]
    fn tensor_len(tensor: &Self::Tensor) -> usize {
        tensor.numel()
    }

    #[inline]
    fn tensor_add(a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        assert_eq!(a.shape, b.shape, "Tensor shapes must match for addition");
        let result_data: Vec<f64> = a.data.iter().zip(&b.data).map(|(x, y)| x + y).collect();
        SimpleTensor::new(result_data, a.shape.clone())
    }

    #[inline]
    fn tensor_mul(a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        assert_eq!(a.shape, b.shape, "Tensor shapes must match for multiplication");
        let result_data: Vec<f64> = a.data.iter().zip(&b.data).map(|(x, y)| x * y).collect();
        SimpleTensor::new(result_data, a.shape.clone())
    }

    #[inline]
    fn tensor_mul_scalar(tensor: &Self::Tensor, scalar: &Self::Scalar) -> Self::Tensor {
        let result_data: Vec<f64> = tensor.data.iter().map(|x| x * scalar).collect();
        SimpleTensor::new(result_data, tensor.shape.clone())
    }

    #[inline]
    fn tensor_add_scalar(tensor: &Self::Tensor, scalar: &Self::Scalar) -> Self::Tensor {
        let result_data: Vec<f64> = tensor.data.iter().map(|x| x + scalar).collect();
        SimpleTensor::new(result_data, tensor.shape.clone())
    }

    #[inline]
    fn tensor_sum(tensor: &Self::Tensor) -> Self::Scalar {
        tensor.data.iter().sum()
    }

    #[inline]
    fn tensor_exp(tensor: &Self::Tensor) -> Self::Tensor {
        let result_data: Vec<f64> = tensor.data.iter().map(|x| x.exp()).collect();
        SimpleTensor::new(result_data, tensor.shape.clone())
    }

    #[inline]
    fn tensor_log(tensor: &Self::Tensor) -> Self::Tensor {
        let result_data: Vec<f64> = tensor.data.iter().map(|x| x.ln()).collect();
        SimpleTensor::new(result_data, tensor.shape.clone())
    }
}
