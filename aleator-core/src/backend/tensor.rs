//! Extended tensor operations for computation backends
//!
//! This module provides the `TensorBackend` trait which extends `ComputationBackend`
//! with advanced tensor operations needed for the unified value system.

use super::ComputationBackend;

/// Extended tensor operations beyond basic element-wise operations
pub trait TensorBackend: ComputationBackend {
    /// Boolean tensor type for comparisons and masks
    type BoolTensor: Clone + Send + Sync;

    // === Tensor Creation ===

    /// Create a tensor of zeros with given shape
    fn zeros(shape: &[usize]) -> Self::Tensor;

    /// Create a tensor of ones with given shape  
    fn ones(shape: &[usize]) -> Self::Tensor;

    /// Create a tensor from slice with given shape
    fn tensor_from_slice(data: &[Self::Scalar], shape: &[usize]) -> Self::Tensor;

    /// Get the shape of a tensor
    fn tensor_shape(tensor: &Self::Tensor) -> Vec<usize>;

    /// Convert tensor to vector (for extracting data)
    fn tensor_to_vec(tensor: &Self::Tensor) -> Vec<Self::Scalar>;

    // === Shape Operations ===

    /// Reshape tensor to new shape (must have same number of elements)
    ///
    /// # Panics
    ///
    /// Panics if the new shape has a different number of elements
    fn tensor_reshape(tensor: &Self::Tensor, shape: &[usize]) -> Self::Tensor;

    /// Broadcast tensor to new shape following `NumPy` rules
    fn tensor_broadcast(tensor: &Self::Tensor, shape: &[usize]) -> Self::Tensor;

    /// Remove dimensions of size 1
    fn tensor_squeeze(tensor: &Self::Tensor) -> Self::Tensor;

    /// Add a dimension of size 1 at the specified axis
    fn tensor_unsqueeze(tensor: &Self::Tensor, axis: usize) -> Self::Tensor;

    /// Transpose (swap last two dimensions)
    fn tensor_transpose(tensor: &Self::Tensor) -> Self::Tensor;

    // === Linear Algebra ===

    /// Matrix multiplication
    ///
    /// Supports:
    /// - Matrix × Matrix: `[m, k] × [k, n] → [m, n]`
    /// - Vector × Matrix: `[k] × [k, n] → [n]`
    /// - Matrix × Vector: `[m, k] × [k] → [m]`
    fn tensor_matmul(a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor;

    /// Cholesky decomposition of a positive definite matrix
    ///
    /// Computes the lower triangular matrix L such that A = L * L^T
    /// where A is a symmetric positive definite matrix [n, n].
    ///
    /// Returns the lower triangular Cholesky factor L [n, n].
    ///
    /// # Panics
    ///
    /// Panics if the matrix is not positive definite or not square.
    fn tensor_cholesky(matrix: &Self::Tensor) -> Self::Tensor;

    /// Solve triangular linear system using forward substitution
    ///
    /// Solves L * x = b where L is lower triangular [n, n] and b is [n] or [n, k].
    /// Returns x with the same shape as b.
    fn tensor_solve_triangular_lower(l: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor;

    /// Solve triangular linear system using backward substitution
    ///
    /// Solves U * x = b where U is upper triangular [n, n] and b is [n] or [n, k].
    /// Returns x with the same shape as b.
    fn tensor_solve_triangular_upper(u: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor;

    /// Solve linear system using Cholesky decomposition
    ///
    /// Solves A * x = b where A is symmetric positive definite [n, n] and b is [n] or [n, k].
    /// More efficient than general matrix solve for positive definite matrices.
    /// Returns x with the same shape as b.
    fn tensor_solve_cholesky(matrix: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor;

    // === Reduction Operations ===

    /// Sum elements along an axis
    fn tensor_sum_axis(tensor: &Self::Tensor, axis: usize) -> Self::Tensor;

    /// Mean along an axis
    fn tensor_mean_axis(tensor: &Self::Tensor, axis: usize) -> Self::Tensor;

    /// Maximum along an axis
    fn tensor_max_axis(tensor: &Self::Tensor, axis: usize) -> Self::Tensor;

    /// Minimum along an axis  
    fn tensor_min_axis(tensor: &Self::Tensor, axis: usize) -> Self::Tensor;

    // === Indexing and Slicing ===

    /// Get a single element from tensor
    fn tensor_get(tensor: &Self::Tensor, indices: &[usize]) -> Self::Scalar;

    /// Get a slice along an axis
    fn tensor_slice(tensor: &Self::Tensor, axis: usize, index: usize) -> Self::Tensor;

    /// Gather elements along an axis using indices
    fn tensor_gather(tensor: &Self::Tensor, indices: &[usize], axis: usize) -> Self::Tensor;

    // === Concatenation and Splitting ===

    /// Concatenate tensors along an axis
    fn tensor_concat(tensors: &[&Self::Tensor], axis: usize) -> Self::Tensor;

    /// Split tensor into equal parts along an axis
    fn tensor_split(tensor: &Self::Tensor, parts: usize, axis: usize) -> Vec<Self::Tensor>;

    // === Conditional Operations ===

    /// Element-wise conditional selection (like numpy.where)
    fn tensor_where(condition: &Self::BoolTensor, true_vals: &Self::Tensor, false_vals: &Self::Tensor) -> Self::Tensor;

    // === Comparison Operations ===

    /// Element-wise equality
    fn tensor_eq(a: &Self::Tensor, b: &Self::Tensor) -> Self::BoolTensor;

    /// Element-wise less than
    fn tensor_lt(a: &Self::Tensor, b: &Self::Tensor) -> Self::BoolTensor;

    /// Element-wise greater than
    fn tensor_gt(a: &Self::Tensor, b: &Self::Tensor) -> Self::BoolTensor;

    // === Special Value Checks ===

    /// Check for NaN values
    fn tensor_isnan(tensor: &Self::Tensor) -> Self::BoolTensor;

    /// Check for infinite values
    fn tensor_isinf(tensor: &Self::Tensor) -> Self::BoolTensor;

    /// Check for finite values
    fn tensor_isfinite(tensor: &Self::Tensor) -> Self::BoolTensor;

    // === Conversion ===

    /// Convert boolean tensor to `Vec<bool>`
    fn tensor_to_bool(tensor: &Self::BoolTensor) -> Vec<bool>;
}
