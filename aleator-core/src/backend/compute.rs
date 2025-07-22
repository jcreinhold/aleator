//! Computation backend trait using only tensors
//!
//! This module provides the simplified backend architecture where
//! everything is a tensor, eliminating the scalar/tensor distinction.

use super::{float_type::AleatorFloat, tensor_ops::TensorOps};
use std::fmt::Debug;

/// Computation backend supporting probabilistic operations.
///
/// This trait provides a clean abstraction for numerical computation
/// by using only tensors internally. Scalars are represented as 0D tensors.
///
/// # Design Benefits
///
/// 1. **Single type** - No more Scalar AND Tensor types
/// 2. **Natural broadcasting** - Scalar + Vector just works
/// 3. **Simpler trait bounds** - No Copy/Float requirements
/// 4. **Gradient preservation** - Tensors naturally maintain computation graphs
///
/// # Examples
///
/// ```rust
/// use aleator_core::backend::{ComputeBackend, TensorOps, IntoScalar};
///
/// fn compute<B: ComputeBackend>(backend: &B, x: f64, y: f64) -> B::Scalar
/// where
///     f64: IntoScalar<B>,
/// {
///     let a = backend.scalar(x.into_scalar());
///     let b = backend.scalar(y.into_scalar());
///     let result = backend.add(&a, &b);
///     result.as_scalar()
/// }
/// ```
pub trait ComputeBackend: Send + Sync + Debug + 'static {
    /// The tensor type - our only associated type!
    type Tensor: TensorOps<Scalar = Self::Scalar>;

    /// The scalar type used by this backend's tensors
    type Scalar: AleatorFloat;

    // === Arithmetic Operations ===

    /// Element-wise addition with broadcasting.
    ///
    /// Follows `NumPy` broadcasting rules:
    /// - scalar + scalar -> scalar
    /// - scalar + vector -> vector (scalar broadcasts)
    /// - vector + vector -> vector (must have same shape)
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use aleator_core::backend::{ComputeBackend, TensorOps, NativeBackend};
    /// let backend = NativeBackend::<f64>::new();
    /// let a = backend.scalar(2.0);
    /// let b = backend.scalar(3.0);
    /// let result = backend.add(&a, &b);
    /// assert_eq!(result.as_scalar(), 5.0);
    /// ```
    fn add(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor;

    /// Element-wise subtraction with broadcasting.
    fn sub(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor;

    /// Element-wise multiplication with broadcasting.
    fn mul(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor;

    /// Element-wise division with broadcasting.
    fn div(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor;

    /// Element-wise negation.
    fn neg(&self, x: &Self::Tensor) -> Self::Tensor;

    // === Mathematical Functions ===

    /// Element-wise exponential: e^x
    fn exp(&self, x: &Self::Tensor) -> Self::Tensor;

    /// Element-wise natural logarithm: ln(x)
    fn log(&self, x: &Self::Tensor) -> Self::Tensor;

    /// Element-wise square root: √x
    fn sqrt(&self, x: &Self::Tensor) -> Self::Tensor;

    /// Element-wise power: base^exp
    fn pow(&self, base: &Self::Tensor, exp: &Self::Tensor) -> Self::Tensor;

    /// Element-wise absolute value: |x|
    fn abs(&self, x: &Self::Tensor) -> Self::Tensor;

    /// Element-wise sine: sin(x)
    fn sin(&self, x: &Self::Tensor) -> Self::Tensor;

    /// Element-wise cosine: cos(x)
    fn cos(&self, x: &Self::Tensor) -> Self::Tensor;

    // === Comparison Operations ===

    /// Element-wise greater than comparison.
    ///
    /// Returns a tensor of the same shape with 1.0 for true, 0.0 for false.
    fn gt(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor;

    /// Element-wise less than comparison.
    fn lt(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor;

    /// Element-wise equality comparison.
    fn eq(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor;

    // === Reduction Operations ===

    /// Sum elements along an axis.
    ///
    /// - `axis = None`: Sum all elements to a scalar
    /// - `axis = Some(0)`: Sum along first dimension
    fn sum(&self, x: &Self::Tensor, axis: Option<usize>) -> Self::Tensor;

    /// Mean of elements along an axis.
    fn mean(&self, x: &Self::Tensor, axis: Option<usize>) -> Self::Tensor;

    /// Maximum element along an axis.
    fn max(&self, x: &Self::Tensor, axis: Option<usize>) -> Self::Tensor;

    /// Minimum element along an axis.
    fn min(&self, x: &Self::Tensor, axis: Option<usize>) -> Self::Tensor;

    // === Shape Operations ===

    /// Reshape tensor to new shape.
    ///
    /// Total number of elements must remain the same.
    fn reshape(&self, x: &Self::Tensor, shape: &[usize]) -> Self::Tensor;

    /// Broadcast tensor to new shape.
    ///
    /// Follows `NumPy` broadcasting rules.
    fn broadcast(&self, x: &Self::Tensor, shape: &[usize]) -> Self::Tensor;

    /// Remove axes of length 1.
    ///
    /// - `axis = None`: Remove all axes of length 1
    /// - `axis = Some(i)`: Remove axis i if it has length 1
    fn squeeze(&self, x: &Self::Tensor, axis: Option<usize>) -> Self::Tensor;

    /// Insert axis of length 1 at position.
    fn unsqueeze(&self, x: &Self::Tensor, axis: usize) -> Self::Tensor;

    // === Linear Algebra ===

    /// Matrix multiplication.
    ///
    /// For 2D tensors, this is standard matrix multiplication.
    /// For higher dimensions, follows `NumPy` matmul semantics.
    fn matmul(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor;

    /// Transpose last two dimensions.
    fn transpose(&self, x: &Self::Tensor) -> Self::Tensor;

    /// Cholesky decomposition of positive-definite matrix.
    fn cholesky(&self, x: &Self::Tensor) -> Self::Tensor;

    // === Utility Functions ===

    /// Check if all elements are finite (not NaN or infinity).
    fn is_finite(&self, x: &Self::Tensor) -> bool;

    /// Check if any element is NaN.
    fn has_nan(&self, x: &Self::Tensor) -> bool;

    // === Convenience methods with default implementations ===

    /// Create a scalar tensor from the backend's scalar type.
    #[inline]
    fn scalar(&self, value: Self::Scalar) -> Self::Tensor {
        Self::Tensor::scalar(value)
    }

    /// Create tensor from slice.
    #[inline]
    fn create_from_slice(&self, data: &[Self::Scalar], shape: &[usize]) -> Self::Tensor {
        Self::Tensor::from_data(data, shape)
    }

    /// Fused multiply-add: (a * b) + c
    #[inline]
    fn fma(&self, a: &Self::Tensor, b: &Self::Tensor, c: &Self::Tensor) -> Self::Tensor {
        self.add(&self.mul(a, b), c)
    }

    /// Natural logarithm of 1 + x: ln(1 + x)
    #[inline]
    fn log1p(&self, x: &Self::Tensor) -> Self::Tensor {
        let one = Self::Tensor::scalar(Self::Scalar::one());
        self.log(&self.add(&one, x))
    }

    /// e^x - 1
    #[inline]
    fn expm1(&self, x: &Self::Tensor) -> Self::Tensor {
        let one = Self::Tensor::scalar(Self::Scalar::one());
        self.sub(&self.exp(x), &one)
    }
}
