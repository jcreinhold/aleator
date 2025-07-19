//! Simple tensor implementation for the `SimpleBackend`
//!
//! This provides a basic CPU implementation of tensor operations
//! for testing and development purposes.

#![allow(clippy::arithmetic_side_effects)] // Tensor operations involve arithmetic
#![allow(clippy::indexing_slicing)] // Tensor indexing is bounds-checked elsewhere
#![allow(clippy::needless_range_loop)] // Explicit index loops are clearer for tensor operations
#![allow(clippy::panic)] // Panics for unsupported tensor operations are expected
#![allow(clippy::cast_precision_loss)] // Precision loss is expected in numeric computations
#![allow(clippy::many_single_char_names)] // Many single-character names are used for tensor indices

use super::{SimpleBackend, TensorBackend};

/// Helper function to convert multi-dimensional indices to flat index
fn indices_to_flat(indices: &[usize], shape: &[usize]) -> usize {
    let mut flat_idx = 0;
    let mut stride = 1;

    for (i, (&idx, &dim)) in indices.iter().zip(shape).rev().enumerate() {
        assert!(
            idx < dim,
            "Index {} out of bounds for dimension {} (size {})",
            idx,
            shape.len() - i - 1,
            dim
        );
        flat_idx += idx * stride;
        stride *= dim;
    }

    flat_idx
}

/// A simple tensor representation with shape information
#[derive(Clone, Debug, PartialEq)]
#[allow(clippy::derive_partial_eq_without_eq)] // f64 doesn't implement Eq
pub struct SimpleTensor {
    pub(super) data: Vec<f64>,
    pub(super) shape: Vec<usize>,
}

impl SimpleTensor {
    /// Create a new tensor
    ///
    /// # Panics
    ///
    /// Panics if the length of `data` does not match the product of dimensions in `shape`.
    pub fn new(data: Vec<f64>, shape: Vec<usize>) -> Self {
        let expected_len: usize = shape.iter().product();
        assert_eq!(
            data.len(),
            expected_len,
            "Data length {} does not match shape {:?} (expected {})",
            data.len(),
            shape,
            expected_len
        );
        Self { data, shape }
    }

    /// Get the total number of elements
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// Convert multi-dimensional index to flat index
    fn index_to_flat(&self, indices: &[usize]) -> usize {
        assert_eq!(indices.len(), self.shape.len());
        let mut flat_idx = 0;
        let mut stride = 1;

        for (i, (&idx, &dim)) in indices.iter().zip(&self.shape).rev().enumerate() {
            assert!(
                idx < dim,
                "Index {} out of bounds for dimension {} (size {})",
                idx,
                self.shape.len() - i - 1,
                dim
            );
            flat_idx += idx * stride;
            stride *= dim;
        }

        flat_idx
    }

    /// Convert flat index to multi-dimensional index
    fn flat_to_index(&self, mut flat_idx: usize) -> Vec<usize> {
        let mut indices = vec![0; self.shape.len()];

        for (i, &dim) in self.shape.iter().rev().enumerate() {
            indices[self.shape.len() - 1 - i] = flat_idx % dim;
            flat_idx /= dim;
        }

        indices
    }
}

/// Boolean tensor for comparisons
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SimpleBoolTensor {
    pub(crate) data: Vec<bool>,
    pub(crate) shape: Vec<usize>,
}

impl SimpleBoolTensor {
    /// Create a new boolean tensor
    ///
    /// # Panics
    ///
    /// Panics if the length of `data` does not match the product of dimensions in `shape`.
    pub fn new(data: Vec<bool>, shape: Vec<usize>) -> Self {
        let expected_len: usize = shape.iter().product();
        assert_eq!(data.len(), expected_len);
        Self { data, shape }
    }

    /// Create from a slice of booleans
    pub fn from_slice(data: &[bool], shape: Vec<usize>) -> Self {
        Self::new(data.to_vec(), shape)
    }
}

impl TensorBackend for SimpleBackend {
    type BoolTensor = SimpleBoolTensor;

    fn zeros(shape: &[usize]) -> Self::Tensor {
        let size = shape.iter().product();
        SimpleTensor::new(vec![0.0; size], shape.to_vec())
    }

    fn ones(shape: &[usize]) -> Self::Tensor {
        let size = shape.iter().product();
        SimpleTensor::new(vec![1.0; size], shape.to_vec())
    }

    fn tensor_from_slice(data: &[Self::Scalar], shape: &[usize]) -> Self::Tensor {
        SimpleTensor::new(data.to_vec(), shape.to_vec())
    }

    fn tensor_shape(tensor: &Self::Tensor) -> Vec<usize> {
        tensor.shape.clone()
    }

    fn tensor_to_vec(tensor: &Self::Tensor) -> Vec<Self::Scalar> {
        tensor.data.clone()
    }

    fn tensor_reshape(tensor: &Self::Tensor, shape: &[usize]) -> Self::Tensor {
        let new_size: usize = shape.iter().product();
        assert_eq!(
            tensor.numel(),
            new_size,
            "Cannot reshape tensor of size {} to shape {:?} (size {})",
            tensor.numel(),
            shape,
            new_size
        );
        SimpleTensor::new(tensor.data.clone(), shape.to_vec())
    }

    fn tensor_broadcast(tensor: &Self::Tensor, target_shape: &[usize]) -> Self::Tensor {
        let src_shape = &tensor.shape;

        // Check if broadcast is valid
        assert!(src_shape.len() <= target_shape.len());

        for (src_dim, target_dim) in src_shape.iter().rev().zip(target_shape.iter().rev()) {
            assert!(
                *src_dim == 1 || src_dim == target_dim,
                "Cannot broadcast shape {src_shape:?} to {target_shape:?}"
            );
        }

        // Perform broadcasting
        let target_size: usize = target_shape.iter().product();
        let mut result = vec![0.0; target_size];

        for i in 0..target_size {
            let mut src_idx = 0;
            let mut remaining = i;
            let mut stride = 1;

            // Calculate source index considering broadcasting
            for (dim_idx, &target_dim) in target_shape.iter().enumerate().rev() {
                let coord = remaining % target_dim;
                remaining /= target_dim;

                if dim_idx >= target_shape.len() - src_shape.len() {
                    let src_dim_idx = dim_idx - (target_shape.len() - src_shape.len());
                    let src_dim = src_shape[src_dim_idx];
                    if src_dim > 1 {
                        src_idx += coord * stride;
                    }
                    stride *= src_dim;
                }
            }

            result[i] = tensor.data[src_idx];
        }

        SimpleTensor::new(result, target_shape.to_vec())
    }

    fn tensor_squeeze(tensor: &Self::Tensor) -> Self::Tensor {
        let new_shape: Vec<_> = tensor.shape.iter().filter(|&&dim| dim != 1).copied().collect();

        if new_shape.is_empty() {
            // Scalar case
            SimpleTensor::new(tensor.data.clone(), vec![])
        } else {
            SimpleTensor::new(tensor.data.clone(), new_shape)
        }
    }

    fn tensor_unsqueeze(tensor: &Self::Tensor, axis: usize) -> Self::Tensor {
        assert!(axis <= tensor.shape.len());

        let mut new_shape = tensor.shape.clone();
        new_shape.insert(axis, 1);

        SimpleTensor::new(tensor.data.clone(), new_shape)
    }

    fn tensor_transpose(tensor: &Self::Tensor) -> Self::Tensor {
        assert!(tensor.shape.len() >= 2);

        let mut new_shape = tensor.shape.clone();
        let rank = new_shape.len();
        new_shape.swap(rank - 2, rank - 1);

        let mut result = vec![0.0; tensor.numel()];

        // Transpose by swapping last two dimensions
        for i in 0..tensor.numel() {
            let indices = tensor.flat_to_index(i);
            let mut transposed_indices = indices.clone();
            transposed_indices.swap(rank - 2, rank - 1);

            let src_flat = tensor.index_to_flat(&indices);
            let dst_flat = indices_to_flat(&transposed_indices, &new_shape);

            result[dst_flat] = tensor.data[src_flat];
        }

        SimpleTensor::new(result, new_shape)
    }

    fn tensor_matmul(a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        let a_shape = &a.shape;
        let b_shape = &b.shape;

        match (a_shape.len(), b_shape.len()) {
            (2, 2) => {
                // Matrix × Matrix
                assert_eq!(a_shape[1], b_shape[0]);
                let rows = a_shape[0];
                let inner = a_shape[1];
                let cols = b_shape[1];

                let mut result = vec![0.0; rows * cols];

                for i in 0..rows {
                    for j in 0..cols {
                        let mut sum = 0.0;
                        for k in 0..inner {
                            sum += a.data[i * inner + k] * b.data[k * cols + j];
                        }
                        result[i * cols + j] = sum;
                    }
                }

                SimpleTensor::new(result, vec![rows, cols])
            }
            (1, 2) => {
                // Vector × Matrix
                assert_eq!(a_shape[0], b_shape[0]);
                let vec_len = a_shape[0];
                let cols = b_shape[1];

                let mut result = vec![0.0; cols];

                for j in 0..cols {
                    let mut sum = 0.0;
                    for i in 0..vec_len {
                        sum += a.data[i] * b.data[i * cols + j];
                    }
                    result[j] = sum;
                }

                SimpleTensor::new(result, vec![cols])
            }
            (2, 1) => {
                // Matrix × Vector
                assert_eq!(a_shape[1], b_shape[0]);
                let rows = a_shape[0];
                let inner = a_shape[1];

                let mut result = vec![0.0; rows];

                for i in 0..rows {
                    let mut sum = 0.0;
                    for j in 0..inner {
                        sum += a.data[i * inner + j] * b.data[j];
                    }
                    result[i] = sum;
                }

                SimpleTensor::new(result, vec![rows])
            }
            _ => panic!("Unsupported shapes for matmul: {a_shape:?} × {b_shape:?}"),
        }
    }

    fn tensor_cholesky(matrix: &Self::Tensor) -> Self::Tensor {
        assert_eq!(matrix.shape.len(), 2, "Matrix must be 2D for Cholesky decomposition");
        assert_eq!(
            matrix.shape[0], matrix.shape[1],
            "Matrix must be square for Cholesky decomposition"
        );

        let n = matrix.shape[0];
        let mut l = vec![0.0; n * n];

        // Compute Cholesky decomposition L where A = LL^T
        for i in 0..n {
            for j in 0..=i {
                let idx = |row: usize, col: usize| row * n + col;

                let mut sum = 0.0;
                if i == j {
                    // Diagonal element: L[i,i] = sqrt(A[i,i] - sum(L[i,k]^2 for k < i))
                    for k in 0..j {
                        let l_ik = l[idx(i, k)];
                        sum += l_ik * l_ik;
                    }
                    let val = matrix.data[idx(i, i)] - sum;
                    assert!(val > 0.0, "Matrix is not positive definite");
                    l[idx(i, i)] = val.sqrt();
                } else {
                    // Off-diagonal element: L[i,j] = (A[i,j] - sum(L[i,k]*L[j,k] for k < j)) / L[j,j]
                    for k in 0..j {
                        sum += l[idx(i, k)] * l[idx(j, k)];
                    }
                    let l_jj = l[idx(j, j)];
                    assert!(l_jj.abs() >= 1e-15, "Matrix is singular");
                    l[idx(i, j)] = (matrix.data[idx(i, j)] - sum) / l_jj;
                }
            }
        }

        SimpleTensor::new(l, vec![n, n])
    }

    fn tensor_solve_triangular_lower(l: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        assert_eq!(l.shape.len(), 2, "L must be 2D matrix");
        assert_eq!(l.shape[0], l.shape[1], "L must be square");

        let n = l.shape[0];

        match b.shape.len() {
            1 => {
                // Solve L * x = b where b is a vector
                assert_eq!(b.shape[0], n, "Vector dimension must match matrix size");
                let mut x = vec![0.0; n];

                // Forward substitution
                for i in 0..n {
                    let mut sum = 0.0;
                    for j in 0..i {
                        sum += l.data[i * n + j] * x[j];
                    }
                    x[i] = (b.data[i] - sum) / l.data[i * n + i];
                }

                SimpleTensor::new(x, vec![n])
            }
            2 => {
                // Solve L * X = B where B is a matrix
                assert_eq!(b.shape[0], n, "Matrix dimension must match");
                let k = b.shape[1];
                let mut x = vec![0.0; n * k];

                // Forward substitution for each column
                for col in 0..k {
                    for i in 0..n {
                        let mut sum = 0.0;
                        for j in 0..i {
                            sum += l.data[i * n + j] * x[j * k + col];
                        }
                        x[i * k + col] = (b.data[i * k + col] - sum) / l.data[i * n + i];
                    }
                }

                SimpleTensor::new(x, vec![n, k])
            }
            _ => panic!("Unsupported tensor shape for solve: {:?}", b.shape),
        }
    }

    fn tensor_solve_triangular_upper(u: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        assert_eq!(u.shape.len(), 2, "U must be 2D matrix");
        assert_eq!(u.shape[0], u.shape[1], "U must be square");

        let n = u.shape[0];

        match b.shape.len() {
            1 => {
                // Solve U * x = b where b is a vector
                assert_eq!(b.shape[0], n, "Vector dimension must match matrix size");
                let mut x = vec![0.0; n];

                // Backward substitution
                for i in (0..n).rev() {
                    let mut sum = 0.0;
                    for j in (i + 1)..n {
                        sum += u.data[i * n + j] * x[j];
                    }
                    x[i] = (b.data[i] - sum) / u.data[i * n + i];
                }

                SimpleTensor::new(x, vec![n])
            }
            2 => {
                // Solve U * X = B where B is a matrix
                assert_eq!(b.shape[0], n, "Matrix dimension must match");
                let k = b.shape[1];
                let mut x = vec![0.0; n * k];

                // Backward substitution for each column
                for col in 0..k {
                    for i in (0..n).rev() {
                        let mut sum = 0.0;
                        for j in (i + 1)..n {
                            sum += u.data[i * n + j] * x[j * k + col];
                        }
                        x[i * k + col] = (b.data[i * k + col] - sum) / u.data[i * n + i];
                    }
                }

                SimpleTensor::new(x, vec![n, k])
            }
            _ => panic!("Unsupported tensor shape for solve: {:?}", b.shape),
        }
    }

    fn tensor_solve_cholesky(matrix: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        // Solve A * x = b where A = L * L^T using Cholesky decomposition
        // Step 1: Compute L = cholesky(A)
        let l = Self::tensor_cholesky(matrix);

        // Step 2: Solve L * y = b
        let y = Self::tensor_solve_triangular_lower(&l, b);

        // Step 3: Solve L^T * x = y
        let l_t = Self::tensor_transpose(&l);
        Self::tensor_solve_triangular_upper(&l_t, &y)
    }

    fn tensor_sum_axis(tensor: &Self::Tensor, axis: usize) -> Self::Tensor {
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

    fn tensor_mean_axis(tensor: &Self::Tensor, axis: usize) -> Self::Tensor {
        let sum = Self::tensor_sum_axis(tensor, axis);
        let axis_size = tensor.shape[axis] as f64;

        let result_data: Vec<f64> = sum.data.iter().map(|&x| x / axis_size).collect();
        SimpleTensor::new(result_data, sum.shape)
    }

    fn tensor_max_axis(tensor: &Self::Tensor, axis: usize) -> Self::Tensor {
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

    fn tensor_min_axis(tensor: &Self::Tensor, axis: usize) -> Self::Tensor {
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

    fn tensor_get(tensor: &Self::Tensor, indices: &[usize]) -> Self::Scalar {
        let flat_idx = tensor.index_to_flat(indices);
        tensor.data[flat_idx]
    }

    fn tensor_slice(tensor: &Self::Tensor, axis: usize, index: usize) -> Self::Tensor {
        assert!(axis < tensor.shape.len());
        assert!(index < tensor.shape[axis]);

        let mut new_shape = tensor.shape.clone();
        new_shape.remove(axis);

        let new_size: usize = new_shape.iter().product();
        let mut result = vec![0.0; new_size];
        let mut result_idx = 0;

        for i in 0..tensor.numel() {
            let indices = tensor.flat_to_index(i);
            if indices[axis] == index {
                result[result_idx] = tensor.data[i];
                result_idx += 1;
            }
        }

        SimpleTensor::new(result, new_shape)
    }

    fn tensor_gather(tensor: &Self::Tensor, indices: &[usize], axis: usize) -> Self::Tensor {
        assert!(axis < tensor.shape.len());

        let mut new_shape = tensor.shape.clone();
        new_shape[axis] = indices.len();

        let new_size: usize = new_shape.iter().product();
        let mut result = vec![0.0; new_size];

        for (gather_idx, &source_idx) in indices.iter().enumerate() {
            assert!(source_idx < tensor.shape[axis]);

            for i in 0..tensor.numel() {
                let mut src_indices = tensor.flat_to_index(i);
                if src_indices[axis] == source_idx {
                    src_indices[axis] = gather_idx;
                    let dst_flat = indices_to_flat(&src_indices, &new_shape);
                    result[dst_flat] = tensor.data[i];
                }
            }
        }

        SimpleTensor::new(result, new_shape)
    }

    fn tensor_concat(tensors: &[&Self::Tensor], axis: usize) -> Self::Tensor {
        assert!(!tensors.is_empty());

        let first_shape = &tensors[0].shape;
        assert!(axis < first_shape.len());

        // Check all tensors have compatible shapes
        for tensor in tensors.iter().skip(1) {
            assert_eq!(tensor.shape.len(), first_shape.len());
            for (i, (&dim1, &dim2)) in first_shape.iter().zip(&tensor.shape).enumerate() {
                if i != axis {
                    assert_eq!(dim1, dim2);
                }
            }
        }

        // Calculate result shape
        let mut result_shape = first_shape.clone();
        result_shape[axis] = tensors.iter().map(|t| t.shape[axis]).sum();

        let result_size: usize = result_shape.iter().product();
        let mut result = vec![0.0; result_size];

        let mut axis_offset = 0;
        for tensor in tensors {
            for i in 0..tensor.numel() {
                let mut indices = tensor.flat_to_index(i);
                indices[axis] += axis_offset;
                // Calculate destination flat index without creating a tensor
                let dst_flat = indices_to_flat(&indices, &result_shape);
                result[dst_flat] = tensor.data[i];
            }
            axis_offset += tensor.shape[axis];
        }

        SimpleTensor::new(result, result_shape)
    }

    fn tensor_split(tensor: &Self::Tensor, parts: usize, axis: usize) -> Vec<Self::Tensor> {
        assert!(axis < tensor.shape.len());
        assert_eq!(tensor.shape[axis] % parts, 0);

        let split_size = tensor.shape[axis] / parts;
        let mut results = Vec::new();

        for part in 0..parts {
            let start_idx = part * split_size;
            let mut split_shape = tensor.shape.clone();
            split_shape[axis] = split_size;

            let split_numel: usize = split_shape.iter().product();
            let mut split_data = vec![0.0; split_numel];

            let mut dst_idx = 0;
            for i in 0..tensor.numel() {
                let indices = tensor.flat_to_index(i);
                if indices[axis] >= start_idx && indices[axis] < start_idx + split_size {
                    split_data[dst_idx] = tensor.data[i];
                    dst_idx += 1;
                }
            }

            results.push(SimpleTensor::new(split_data, split_shape));
        }

        results
    }

    fn tensor_where(condition: &Self::BoolTensor, true_vals: &Self::Tensor, false_vals: &Self::Tensor) -> Self::Tensor {
        assert_eq!(condition.shape, true_vals.shape);
        assert_eq!(condition.shape, false_vals.shape);

        let result_data: Vec<f64> = condition
            .data
            .iter()
            .zip(&true_vals.data)
            .zip(&false_vals.data)
            .map(|((&cond, &t), &f)| if cond { t } else { f })
            .collect();

        SimpleTensor::new(result_data, condition.shape.clone())
    }

    fn tensor_eq(a: &Self::Tensor, b: &Self::Tensor) -> Self::BoolTensor {
        assert_eq!(a.shape, b.shape);

        let result_data: Vec<bool> = a.data.iter().zip(&b.data).map(|(&x, &y)| x == y).collect();

        SimpleBoolTensor::new(result_data, a.shape.clone())
    }

    fn tensor_lt(a: &Self::Tensor, b: &Self::Tensor) -> Self::BoolTensor {
        assert_eq!(a.shape, b.shape);

        let result_data: Vec<bool> = a.data.iter().zip(&b.data).map(|(&x, &y)| x < y).collect();

        SimpleBoolTensor::new(result_data, a.shape.clone())
    }

    fn tensor_gt(a: &Self::Tensor, b: &Self::Tensor) -> Self::BoolTensor {
        assert_eq!(a.shape, b.shape);

        let result_data: Vec<bool> = a.data.iter().zip(&b.data).map(|(&x, &y)| x > y).collect();

        SimpleBoolTensor::new(result_data, a.shape.clone())
    }

    fn tensor_isnan(tensor: &Self::Tensor) -> Self::BoolTensor {
        let result_data: Vec<bool> = tensor.data.iter().map(|&x| x.is_nan()).collect();

        SimpleBoolTensor::new(result_data, tensor.shape.clone())
    }

    fn tensor_isinf(tensor: &Self::Tensor) -> Self::BoolTensor {
        let result_data: Vec<bool> = tensor.data.iter().map(|&x| x.is_infinite()).collect();

        SimpleBoolTensor::new(result_data, tensor.shape.clone())
    }

    fn tensor_isfinite(tensor: &Self::Tensor) -> Self::BoolTensor {
        let result_data: Vec<bool> = tensor.data.iter().map(|&x| x.is_finite()).collect();

        SimpleBoolTensor::new(result_data, tensor.shape.clone())
    }

    fn tensor_to_bool(tensor: &Self::BoolTensor) -> Vec<bool> {
        tensor.data.clone()
    }
}
