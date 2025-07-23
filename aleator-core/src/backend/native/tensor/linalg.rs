//! Linear algebra operations for `BaseTensor`
//!
//! This module contains matrix multiplication, Cholesky decomposition,
//! and triangular system solving operations.

#![allow(clippy::many_single_char_names)] // Linear algebra conventionally uses single letters
#![allow(clippy::panic)] // Panics for unsupported tensor operations are expected
#![allow(clippy::needless_range_loop)] // Explicit loops are clearer for matrix operations

use super::{BaseTensor, SimpleTensor};
use crate::backend::float_type::AleatorFloat;
use num_traits::Float;

/// Linear algebra operations for `BaseTensor`
pub struct LinearAlgebra;

impl LinearAlgebra {
    /// Matrix multiplication (`BaseTensor` version)
    ///
    /// Supports:
    /// - Matrix × Matrix -> Matrix
    /// - Vector × Matrix -> Vector  
    /// - Matrix × Vector -> Vector
    ///
    /// # Panics
    ///
    /// Panics if the tensor dimensions are incompatible for matrix multiplication
    /// or if unsupported tensor shapes are provided.
    pub fn matmul_base<F: Float + std::ops::AddAssign>(a: &BaseTensor<F>, b: &BaseTensor<F>) -> BaseTensor<F> {
        let a_shape = &a.shape;
        let b_shape = &b.shape;

        match (a_shape.len(), b_shape.len()) {
            (2, 2) => {
                // Matrix × Matrix
                assert_eq!(a_shape[1], b_shape[0]);
                let rows = a_shape[0];
                let inner = a_shape[1];
                let cols = b_shape[1];

                let mut result = vec![F::zero(); rows * cols];

                for i in 0..rows {
                    for j in 0..cols {
                        let mut sum = F::zero();
                        for k in 0..inner {
                            sum += a.data[i * inner + k] * b.data[k * cols + j];
                        }
                        result[i * cols + j] = sum;
                    }
                }

                BaseTensor::new(result, vec![rows, cols])
            }
            (1, 2) => {
                // Vector × Matrix
                assert_eq!(a_shape[0], b_shape[0]);
                let vec_len = a_shape[0];
                let cols = b_shape[1];

                let mut result = vec![F::zero(); cols];

                for j in 0..cols {
                    let mut sum = F::zero();
                    for i in 0..vec_len {
                        sum += a.data[i] * b.data[i * cols + j];
                    }
                    result[j] = sum;
                }

                BaseTensor::new(result, vec![cols])
            }
            (2, 1) => {
                // Matrix × Vector
                assert_eq!(a_shape[1], b_shape[0]);
                let rows = a_shape[0];
                let inner = a_shape[1];

                let mut result = vec![F::zero(); rows];

                for i in 0..rows {
                    let mut sum = F::zero();
                    for j in 0..inner {
                        sum += a.data[i * inner + j] * b.data[j];
                    }
                    result[i] = sum;
                }

                BaseTensor::new(result, vec![rows])
            }
            _ => panic!("Unsupported shapes for matmul: {a_shape:?} × {b_shape:?}"),
        }
    }

    /// Cholesky decomposition
    ///
    /// Computes L such that A = L * L^T for positive definite matrix A
    ///
    /// # Panics
    ///
    /// Panics if the matrix is not 2D, not square, not positive definite,
    /// or if the decomposition encounters a singular matrix.
    pub fn cholesky_base<F: Float + std::ops::AddAssign>(matrix: &BaseTensor<F>) -> BaseTensor<F> {
        assert_eq!(matrix.shape.len(), 2, "Matrix must be 2D for Cholesky decomposition");
        assert_eq!(
            matrix.shape[0], matrix.shape[1],
            "Matrix must be square for Cholesky decomposition"
        );

        let n = matrix.shape[0];
        let mut l = vec![F::zero(); n * n];

        // Compute Cholesky decomposition L where A = LL^T
        for i in 0..n {
            for j in 0..=i {
                let idx = |row: usize, col: usize| row * n + col;

                let mut sum = F::zero();
                if i == j {
                    // Diagonal element: L[i,i] = sqrt(A[i,i] - sum(L[i,k]^2 for k < i))
                    for k in 0..j {
                        let l_ik = l[idx(i, k)];
                        sum += l_ik * l_ik;
                    }
                    let val = matrix.data[idx(i, i)] - sum;
                    assert!(val > F::zero(), "Matrix is not positive definite");
                    l[idx(i, i)] = val.sqrt();
                } else {
                    // Off-diagonal element: L[i,j] = (A[i,j] - sum(L[i,k]*L[j,k] for k < j)) / L[j,j]
                    for k in 0..j {
                        sum += l[idx(i, k)] * l[idx(j, k)];
                    }
                    let l_jj = l[idx(j, j)];
                    assert!(l_jj.abs() >= F::epsilon(), "Matrix is singular");
                    l[idx(i, j)] = (matrix.data[idx(i, j)] - sum) / l_jj;
                }
            }
        }

        BaseTensor::new(l, vec![n, n])
    }

    /// Solve lower triangular system L * x = b
    ///
    /// Uses forward substitution
    ///
    /// # Panics
    ///
    /// Panics if L is not a 2D square matrix, if dimension mismatch occurs,
    /// or if unsupported tensor shapes are provided.
    #[allow(dead_code)]
    pub fn solve_triangular_lower<F: Float + std::ops::AddAssign>(
        l: &BaseTensor<F>,
        b: &BaseTensor<F>,
    ) -> BaseTensor<F> {
        assert_eq!(l.shape.len(), 2, "L must be 2D matrix");
        assert_eq!(l.shape[0], l.shape[1], "L must be square");

        let n = l.shape[0];

        match b.shape.len() {
            1 => {
                // Solve L * x = b where b is a vector
                assert_eq!(b.shape[0], n, "Vector dimension must match matrix size");
                let mut x = vec![F::zero(); n];

                // Forward substitution
                for i in 0..n {
                    let mut sum = F::zero();
                    for j in 0..i {
                        sum += l.data[i * n + j] * x[j];
                    }
                    x[i] = (b.data[i] - sum) / l.data[i * n + i];
                }

                BaseTensor::new(x, vec![n])
            }
            2 => {
                // Solve L * X = B where B is a matrix
                assert_eq!(b.shape[0], n, "Matrix dimension must match");
                let k = b.shape[1];
                let mut x = vec![F::zero(); n * k];

                // Forward substitution for each column
                for col in 0..k {
                    for i in 0..n {
                        let mut sum = F::zero();
                        for j in 0..i {
                            sum += l.data[i * n + j] * x[j * k + col];
                        }
                        x[i * k + col] = (b.data[i * k + col] - sum) / l.data[i * n + i];
                    }
                }

                BaseTensor::new(x, vec![n, k])
            }
            _ => panic!("Unsupported tensor shape for solve: {:?}", b.shape),
        }
    }

    /// Solve upper triangular system U * x = b
    ///
    /// Uses backward substitution
    ///
    /// # Panics
    ///
    /// Panics if U is not a 2D square matrix, if dimension mismatch occurs,
    /// or if unsupported tensor shapes are provided.
    #[allow(dead_code)]
    pub fn solve_triangular_upper<F: Float + std::ops::AddAssign>(
        u: &BaseTensor<F>,
        b: &BaseTensor<F>,
    ) -> BaseTensor<F> {
        assert_eq!(u.shape.len(), 2, "U must be 2D matrix");
        assert_eq!(u.shape[0], u.shape[1], "U must be square");

        let n = u.shape[0];

        match b.shape.len() {
            1 => {
                // Solve U * x = b where b is a vector
                assert_eq!(b.shape[0], n, "Vector dimension must match matrix size");
                let mut x = vec![F::zero(); n];

                // Backward substitution
                for i in (0..n).rev() {
                    let mut sum = F::zero();
                    for j in (i + 1)..n {
                        sum += u.data[i * n + j] * x[j];
                    }
                    x[i] = (b.data[i] - sum) / u.data[i * n + i];
                }

                BaseTensor::new(x, vec![n])
            }
            2 => {
                // Solve U * X = B where B is a matrix
                assert_eq!(b.shape[0], n, "Matrix dimension must match");
                let k = b.shape[1];
                let mut x = vec![F::zero(); n * k];

                // Backward substitution for each column
                for col in 0..k {
                    for i in (0..n).rev() {
                        let mut sum = F::zero();
                        for j in (i + 1)..n {
                            sum += u.data[i * n + j] * x[j * k + col];
                        }
                        x[i * k + col] = (b.data[i * k + col] - sum) / u.data[i * n + i];
                    }
                }

                BaseTensor::new(x, vec![n, k])
            }
            _ => panic!("Unsupported tensor shape for solve: {:?}", b.shape),
        }
    }

    /// Solve A * x = b using Cholesky decomposition
    ///
    /// Where A = L * L^T
    #[allow(dead_code)]
    pub fn solve_cholesky<F: Float + std::ops::AddAssign>(matrix: &BaseTensor<F>, b: &BaseTensor<F>) -> BaseTensor<F> {
        // Step 1: Compute L = cholesky(A)
        let l = Self::cholesky_base(matrix);

        // Step 2: Solve L * y = b
        let y = Self::solve_triangular_lower(&l, b);

        // Step 3: Solve L^T * x = y
        // Need to transpose L first
        let n = l.shape[0];
        let mut l_t_data = vec![F::zero(); n * n];
        for i in 0..n {
            for j in 0..n {
                l_t_data[j * n + i] = l.data[i * n + j];
            }
        }
        let l_t = BaseTensor::new(l_t_data, vec![n, n]);

        Self::solve_triangular_upper(&l_t, &y)
    }
}

// Extension methods for SimpleTensor enum
impl LinearAlgebra {
    /// Matrix multiplication for `SimpleTensor`
    ///
    /// # Panics
    ///
    /// Panics if either input is a scalar tensor.
    pub fn matmul<F: AleatorFloat + std::ops::AddAssign>(a: &SimpleTensor<F>, b: &SimpleTensor<F>) -> SimpleTensor<F> {
        match (a, b) {
            (SimpleTensor::Scalar(_), _) | (_, SimpleTensor::Scalar(_)) => {
                panic!("Cannot perform matrix multiplication with scalar tensors")
            }
            (SimpleTensor::Tensor(a_t), SimpleTensor::Tensor(b_t)) => SimpleTensor::Tensor(Self::matmul_base(a_t, b_t)),
        }
    }

    /// Cholesky decomposition for `SimpleTensor`
    ///
    /// # Panics
    ///
    /// Panics if the input is a scalar tensor.
    pub fn cholesky<F: AleatorFloat + std::ops::AddAssign>(x: &SimpleTensor<F>) -> SimpleTensor<F> {
        match x {
            SimpleTensor::Scalar(_) => panic!("Cannot compute Cholesky decomposition of scalar"),
            SimpleTensor::Tensor(t) => SimpleTensor::Tensor(Self::cholesky_base(t)),
        }
    }
}
