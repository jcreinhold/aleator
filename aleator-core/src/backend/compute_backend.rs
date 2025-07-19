//! Computation backend trait using only tensors
//!
//! This module provides the simplified backend architecture where
//! everything is a tensor, eliminating the scalar/tensor distinction.

use super::tensor_ops::TensorOps;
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
/// use aleator_core::backend::{ComputeBackend, TensorOps};
///
/// fn compute<B: ComputeBackend>(backend: &B, x: f64, y: f64) -> f64 {
///     let a = B::Tensor::scalar(x);
///     let b = B::Tensor::scalar(y);
///     let result = backend.add(&a, &b);
///     result.as_scalar()
/// }
/// ```
pub trait ComputeBackend: Send + Sync + Debug + 'static {
    /// The tensor type - our only associated type!
    type Tensor: TensorOps;

    // === Arithmetic Operations ===

    /// Element-wise addition with broadcasting.
    ///
    /// Follows NumPy broadcasting rules:
    /// - scalar + scalar -> scalar
    /// - scalar + vector -> vector (scalar broadcasts)
    /// - vector + vector -> vector (must have same shape)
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

    /// Element-wise exponential.
    fn exp(&self, x: &Self::Tensor) -> Self::Tensor;

    /// Element-wise natural logarithm.
    fn log(&self, x: &Self::Tensor) -> Self::Tensor;

    /// Element-wise square root.
    fn sqrt(&self, x: &Self::Tensor) -> Self::Tensor;

    /// Element-wise power.
    fn pow(&self, base: &Self::Tensor, exp: &Self::Tensor) -> Self::Tensor;

    /// Element-wise absolute value.
    fn abs(&self, x: &Self::Tensor) -> Self::Tensor;

    /// Element-wise sine.
    fn sin(&self, x: &Self::Tensor) -> Self::Tensor;

    /// Element-wise cosine.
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
    /// Follows NumPy broadcasting rules.
    fn broadcast(&self, x: &Self::Tensor, shape: &[usize]) -> Self::Tensor;

    /// Remove axes of length 1.
    fn squeeze(&self, x: &Self::Tensor, axis: Option<usize>) -> Self::Tensor;

    /// Insert axis of length 1.
    fn unsqueeze(&self, x: &Self::Tensor, axis: usize) -> Self::Tensor;

    // === Linear Algebra ===

    /// Matrix multiplication.
    ///
    /// For 2D tensors, this is standard matrix multiplication.
    /// For higher dimensions, follows NumPy matmul semantics.
    fn matmul(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor;

    /// Transpose last two dimensions.
    fn transpose(&self, x: &Self::Tensor) -> Self::Tensor;

    // === Utility Functions ===

    /// Check if all elements are finite (not NaN or infinity).
    fn is_finite(&self, x: &Self::Tensor) -> bool;

    /// Check if any element is NaN.
    fn has_nan(&self, x: &Self::Tensor) -> bool;
}
