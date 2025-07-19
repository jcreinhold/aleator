//! Simple computation backend generic over float types
//!
//! This module provides a zero-overhead backend using standard floating-point
//! arithmetic, supporting both f32 and f64 precision.

use crate::backend::simple_tensor::SimpleTensor;
use crate::backend::traits::ComputationBackend;
use num_traits::{Float, FloatConst, FromPrimitive, Signed, ToPrimitive};
use std::fmt::Debug;

/// Simple computation backend generic over float types
///
/// This backend provides basic floating-point arithmetic with support
/// for f32, f64, and any type implementing the Float trait.
///
/// # Example
///
/// ```
/// use aleator_core::backend::{ComputationBackend, SimpleBackend};
///
/// let x = SimpleBackend::<f64>::from_f64(2.0);
/// let y = SimpleBackend::<f64>::from_f64(3.0);
/// let z = SimpleBackend::<f64>::mul(&x, &y);
/// assert_eq!(SimpleBackend::<f64>::to_f64(&z), 6.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SimpleBackend<F = f64>
where
    F: Float + FloatConst + FromPrimitive + Send + Sync + Debug + 'static,
{
    _phantom: std::marker::PhantomData<F>,
}

impl<F> Default for SimpleBackend<F>
where
    F: Float + FloatConst + FromPrimitive + Send + Sync + Debug + 'static,
{
    fn default() -> Self {
        Self {
            _phantom: std::marker::PhantomData,
        }
    }
}

impl<F> SimpleBackend<F>
where
    F: Float + FloatConst + FromPrimitive + Send + Sync + Debug + 'static,
{
    /// Create a new SimpleBackend instance
    pub const fn new() -> Self {
        Self {
            _phantom: std::marker::PhantomData,
        }
    }
}

impl<F> ComputationBackend for SimpleBackend<F>
where
    F: Float
        + FloatConst
        + FromPrimitive
        + ToPrimitive
        + Signed
        + Clone
        + Copy
        + PartialOrd
        + PartialEq
        + Debug
        + Send
        + Sync
        + 'static
        + Default
        + std::iter::Sum
        + std::ops::Add<Output = F>
        + std::ops::Sub<Output = F>
        + std::ops::Mul<Output = F>
        + std::ops::Div<Output = F>
        + std::ops::AddAssign
        + std::ops::SubAssign
        + std::ops::MulAssign
        + std::ops::DivAssign
        + for<'a> std::ops::Add<&'a F, Output = F>
        + for<'a> std::ops::Sub<&'a F, Output = F>
        + for<'a> std::ops::Mul<&'a F, Output = F>
        + for<'a> std::ops::Div<&'a F, Output = F>,
{
    type Scalar = F;
    type Tensor = SimpleTensor<F>;

    #[inline]
    fn from_f64(x: f64) -> Self::Scalar {
        F::from(x).unwrap_or_else(|| F::nan())
    }

    #[inline]
    fn to_f64(x: &Self::Scalar) -> f64 {
        x.to_f64().unwrap_or(f64::NAN)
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
        if a.is_nan() || b.is_nan() { F::nan() } else { a.max(*b) }
    }

    #[inline]
    fn min(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar {
        if a.is_nan() || b.is_nan() { F::nan() } else { a.min(*b) }
    }

    #[inline]
    fn fma(a: &Self::Scalar, b: &Self::Scalar, c: &Self::Scalar) -> Self::Scalar {
        // Use mul_add if available through Float trait extension
        (*a * *b) + *c // Fallback for types without fused multiply-add
    }

    #[inline]
    fn log1p(x: &Self::Scalar) -> Self::Scalar {
        (*x + F::one()).ln()
    }

    #[inline]
    fn expm1(x: &Self::Scalar) -> Self::Scalar {
        x.exp() - F::one()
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
        let result_data: Vec<F> = a.data.iter().zip(&b.data).map(|(x, y)| *x + *y).collect();
        SimpleTensor::new(result_data, a.shape.clone())
    }

    #[inline]
    fn tensor_mul(a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        assert_eq!(a.shape, b.shape, "Tensor shapes must match for multiplication");
        let result_data: Vec<F> = a.data.iter().zip(&b.data).map(|(x, y)| *x * *y).collect();
        SimpleTensor::new(result_data, a.shape.clone())
    }

    #[inline]
    fn tensor_mul_scalar(tensor: &Self::Tensor, scalar: &Self::Scalar) -> Self::Tensor {
        let result_data: Vec<F> = tensor.data.iter().map(|x| *x * *scalar).collect();
        SimpleTensor::new(result_data, tensor.shape.clone())
    }

    #[inline]
    fn tensor_add_scalar(tensor: &Self::Tensor, scalar: &Self::Scalar) -> Self::Tensor {
        let result_data: Vec<F> = tensor.data.iter().map(|x| *x + *scalar).collect();
        SimpleTensor::new(result_data, tensor.shape.clone())
    }

    #[inline]
    fn tensor_sum(tensor: &Self::Tensor) -> Self::Scalar {
        tensor.data.iter().copied().sum()
    }

    #[inline]
    fn tensor_exp(tensor: &Self::Tensor) -> Self::Tensor {
        let result_data: Vec<F> = tensor.data.iter().map(|x| x.exp()).collect();
        SimpleTensor::new(result_data, tensor.shape.clone())
    }

    #[inline]
    fn tensor_log(tensor: &Self::Tensor) -> Self::Tensor {
        let result_data: Vec<F> = tensor.data.iter().map(|x| x.ln()).collect();
        SimpleTensor::new(result_data, tensor.shape.clone())
    }
}
