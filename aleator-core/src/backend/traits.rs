//! Core traits for computation backends
//!
//! This module defines the fundamental trait abstractions that enable
//! different numerical computation backends in Aleator.

use core::fmt::Debug;
use num_traits::{Float, FloatConst, FromPrimitive, Signed};

/// Trait for computation backends supporting probabilistic operations.
///
/// This trait abstracts over numerical computation to enable different
/// backends while maintaining a consistent API. Now generic over float types.
///
/// # Type Safety
///
/// All operations are designed to be numerically stable and handle
/// edge cases appropriately. Implementations should document their
/// behavior for special values (NaN, infinity, etc.).
pub trait ComputationBackend: Send + Sync + Debug + 'static {
    /// The scalar type used for computations.
    ///
    /// Must implement Float trait and support basic arithmetic operations.
    type Scalar: Float
        + FloatConst
        + FromPrimitive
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
        + std::ops::Add<Output = Self::Scalar>
        + std::ops::Sub<Output = Self::Scalar>
        + std::ops::Mul<Output = Self::Scalar>
        + std::ops::Div<Output = Self::Scalar>
        + std::ops::AddAssign
        + std::ops::SubAssign
        + std::ops::MulAssign
        + std::ops::DivAssign
        + for<'a> std::ops::Add<&'a Self::Scalar, Output = Self::Scalar>
        + for<'a> std::ops::Sub<&'a Self::Scalar, Output = Self::Scalar>
        + for<'a> std::ops::Mul<&'a Self::Scalar, Output = Self::Scalar>
        + for<'a> std::ops::Div<&'a Self::Scalar, Output = Self::Scalar>;

    /// Tensor type for batch operations.
    ///
    /// Used for operations on multiple values simultaneously.
    type Tensor: Clone + Debug + Send + Sync;

    /// Convert from f64 to the backend's scalar type.
    ///
    /// This method remains for API compatibility, but backends should
    /// minimize internal use of f64 conversions.
    ///
    /// # Panics
    ///
    /// May panic if the value cannot be represented in the target type.
    fn from_f64(x: f64) -> Self::Scalar;

    /// Convert from the backend's scalar type to f64.
    ///
    /// This method remains for API compatibility, but backends should
    /// minimize internal use of f64 conversions.
    fn to_f64(x: &Self::Scalar) -> f64;

    /// Addition: a + b
    fn add(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar;

    /// Subtraction: a - b
    fn sub(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar;

    /// Multiplication: a * b
    fn mul(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar;

    /// Division: a / b
    ///
    /// # Numerical Stability
    ///
    /// Implementations should handle division by zero appropriately,
    /// typically returning infinity with the appropriate sign.
    fn div(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar;

    /// Negation: -x
    fn neg(x: &Self::Scalar) -> Self::Scalar;

    /// Exponential: e^x
    ///
    /// # Numerical Stability
    ///
    /// Should handle large positive values (returning infinity)
    /// and large negative values (returning 0) gracefully.
    fn exp(x: &Self::Scalar) -> Self::Scalar;

    /// Natural logarithm: ln(x)
    ///
    /// # Numerical Stability
    ///
    /// - Returns NaN for negative inputs
    /// - Returns -infinity for zero
    /// - Handles subnormal numbers appropriately
    fn log(x: &Self::Scalar) -> Self::Scalar;

    /// Square root: √x
    ///
    /// # Numerical Stability
    ///
    /// Returns NaN for negative inputs.
    fn sqrt(x: &Self::Scalar) -> Self::Scalar;

    /// Power: x^y
    ///
    /// # Numerical Stability
    ///
    /// Handles special cases according to IEEE 754:
    /// - 0^0 = 1
    /// - x^0 = 1 for any x
    /// - 0^y = 0 for positive y
    /// - etc.
    fn pow(x: &Self::Scalar, y: &Self::Scalar) -> Self::Scalar;

    /// Absolute value: |x|
    fn abs(x: &Self::Scalar) -> Self::Scalar;

    /// Sine: sin(x)
    fn sin(x: &Self::Scalar) -> Self::Scalar;

    /// Cosine: cos(x)
    fn cos(x: &Self::Scalar) -> Self::Scalar;

    /// Check if value is finite (not NaN or infinity).
    fn is_finite(x: &Self::Scalar) -> bool;

    /// Check if value is NaN.
    fn is_nan(x: &Self::Scalar) -> bool;

    /// Maximum of two values.
    ///
    /// Returns NaN if either input is NaN.
    fn max(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar;

    /// Minimum of two values.
    ///
    /// Returns NaN if either input is NaN.
    fn min(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar;

    /// Fused multiply-add: (a * b) + c
    ///
    /// More accurate than separate operations for floating-point.
    fn fma(a: &Self::Scalar, b: &Self::Scalar, c: &Self::Scalar) -> Self::Scalar {
        Self::add(&Self::mul(a, b), c)
    }

    /// Natural logarithm of 1 + x: ln(1 + x)
    ///
    /// More accurate than `log(1 + x)` for small x.
    fn log1p(x: &Self::Scalar) -> Self::Scalar {
        Self::log(&Self::add(&Self::from_f64(1.0), x))
    }

    /// e^x - 1
    ///
    /// More accurate than `exp(x) - 1` for small x.
    fn expm1(x: &Self::Scalar) -> Self::Scalar {
        Self::sub(&Self::exp(x), &Self::from_f64(1.0))
    }

    // === Tensor Operations ===

    /// Convert a slice of scalars to a tensor.
    ///
    /// Used for batch operations and multi-parameter models.
    fn scalars_to_tensor(scalars: &[Self::Scalar]) -> Self::Tensor;

    /// Convert a tensor to a slice of scalars.
    ///
    /// Used for extracting individual components from batch operations.
    fn tensor_to_scalars(tensor: &Self::Tensor) -> Vec<Self::Scalar>;

    /// Broadcast a scalar to a tensor with specified shape.
    ///
    /// Creates a tensor where all elements have the same scalar value.
    fn broadcast_scalar(scalar: &Self::Scalar, count: usize) -> Self::Tensor;

    /// Get the number of elements in a tensor.
    fn tensor_len(tensor: &Self::Tensor) -> usize;

    /// Element-wise addition of two tensors.
    fn tensor_add(a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor;

    /// Element-wise multiplication of two tensors.
    fn tensor_mul(a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor;

    /// Multiply tensor by a scalar.
    fn tensor_mul_scalar(tensor: &Self::Tensor, scalar: &Self::Scalar) -> Self::Tensor;

    /// Add scalar to all elements of a tensor.
    fn tensor_add_scalar(tensor: &Self::Tensor, scalar: &Self::Scalar) -> Self::Tensor;

    /// Sum all elements of a tensor to a scalar.
    fn tensor_sum(tensor: &Self::Tensor) -> Self::Scalar;

    /// Compute element-wise exponential of a tensor.
    fn tensor_exp(tensor: &Self::Tensor) -> Self::Tensor;

    /// Compute element-wise logarithm of a tensor.
    fn tensor_log(tensor: &Self::Tensor) -> Self::Tensor;
}
