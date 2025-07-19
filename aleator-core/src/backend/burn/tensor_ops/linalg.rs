//! Linear algebra operations for Burn backend

use crate::backend::burn::{BurnBackend, BurnTensor};
use burn::prelude::*;

impl<B: Backend> BurnBackend<B> {
    pub(super) fn tensor_matmul(a: &BurnTensor<B>, b: &BurnTensor<B>) -> BurnTensor<B> {
        let a_shape = a.shape();
        let b_shape = b.shape();

        match (a_shape.len(), b_shape.len()) {
            (2, 2) => {
                // Matrix × Matrix
                assert_eq!(a_shape[1], b_shape[0], "Inner dimensions must match for matmul");
                let rows = a_shape[0];
                let inner = a_shape[1];
                let cols = b_shape[1];

                let a_data = a.to_vec();
                let b_data = b.to_vec();
                let mut result = vec![0.0; rows * cols];

                for i in 0..rows {
                    for j in 0..cols {
                        let mut sum = 0.0;
                        for k in 0..inner {
                            sum += a_data[i * inner + k] * b_data[k * cols + j];
                        }
                        result[i * cols + j] = sum;
                    }
                }

                BurnTensor::new(&result, vec![rows, cols])
            }
            (1, 2) => {
                // Vector × Matrix
                assert_eq!(a_shape[0], b_shape[0]);
                let vec_len = a_shape[0];
                let cols = b_shape[1];

                let a_data = a.to_vec();
                let b_data = b.to_vec();
                let mut result = vec![0.0; cols];

                for j in 0..cols {
                    let mut sum = 0.0;
                    for i in 0..vec_len {
                        sum += a_data[i] * b_data[i * cols + j];
                    }
                    result[j] = sum;
                }

                BurnTensor::new(&result, vec![cols])
            }
            (2, 1) => {
                // Matrix × Vector
                assert_eq!(a_shape[1], b_shape[0]);
                let rows = a_shape[0];
                let inner = a_shape[1];

                let a_data = a.to_vec();
                let b_data = b.to_vec();
                let mut result = vec![0.0; rows];

                for i in 0..rows {
                    let mut sum = 0.0;
                    for j in 0..inner {
                        sum += a_data[i * inner + j] * b_data[j];
                    }
                    result[i] = sum;
                }

                BurnTensor::new(&result, vec![rows])
            }
            _ => panic!("Unsupported shapes for matmul: {a_shape:?} × {b_shape:?}"),
        }
    }

    pub(super) fn tensor_cholesky(matrix: &BurnTensor<B>) -> BurnTensor<B> {
        let shape = matrix.shape();
        assert_eq!(shape.len(), 2, "Matrix must be 2D for Cholesky decomposition");
        assert_eq!(shape[0], shape[1], "Matrix must be square for Cholesky decomposition");

        let n = shape[0];
        let data = matrix.to_vec();
        let mut l = vec![0.0; n * n];

        // Compute Cholesky decomposition L where A = LL^T
        for i in 0..n {
            for j in 0..=i {
                let idx = |row: usize, col: usize| row * n + col;

                let mut sum = 0.0;
                if i == j {
                    // Diagonal element
                    for k in 0..j {
                        let l_ik = l[idx(i, k)];
                        sum += l_ik * l_ik;
                    }
                    let val = data[idx(i, i)] - sum;
                    assert!(val > 0.0, "Matrix is not positive definite");
                    l[idx(i, i)] = val.sqrt();
                } else {
                    // Off-diagonal element
                    for k in 0..j {
                        sum += l[idx(i, k)] * l[idx(j, k)];
                    }
                    let l_jj = l[idx(j, j)];
                    assert!(l_jj.abs() >= 1e-15, "Matrix is singular");
                    l[idx(i, j)] = (data[idx(i, j)] - sum) / l_jj;
                }
            }
        }

        BurnTensor::new(&l, vec![n, n])
    }

    pub(super) fn tensor_solve_triangular_lower(l: &BurnTensor<B>, b: &BurnTensor<B>) -> BurnTensor<B> {
        let l_shape = l.shape();
        let b_shape = b.shape();

        assert_eq!(l_shape.len(), 2, "L must be 2D matrix");
        assert_eq!(l_shape[0], l_shape[1], "L must be square");

        let n = l_shape[0];
        let l_data = l.to_vec();

        match b_shape.len() {
            1 => {
                // Solve L * x = b where b is a vector
                assert_eq!(b_shape[0], n, "Vector dimension must match matrix size");
                let b_data = b.to_vec();
                let mut x = vec![0.0; n];

                // Forward substitution
                for i in 0..n {
                    let mut sum = 0.0;
                    for j in 0..i {
                        sum += l_data[i * n + j] * x[j];
                    }
                    x[i] = (b_data[i] - sum) / l_data[i * n + i];
                }

                BurnTensor::new(&x, vec![n])
            }
            2 => {
                // Solve L * X = B where B is a matrix
                assert_eq!(b_shape[0], n, "Matrix dimension must match");
                let k = b_shape[1];
                let b_data = b.to_vec();
                let mut x = vec![0.0; n * k];

                // Forward substitution for each column
                for col in 0..k {
                    for i in 0..n {
                        let mut sum = 0.0;
                        for j in 0..i {
                            sum += l_data[i * n + j] * x[j * k + col];
                        }
                        x[i * k + col] = (b_data[i * k + col] - sum) / l_data[i * n + i];
                    }
                }

                BurnTensor::new(&x, vec![n, k])
            }
            _ => panic!("Unsupported tensor shape for solve: {:?}", b.shape()),
        }
    }

    pub(super) fn tensor_solve_triangular_upper(u: &BurnTensor<B>, b: &BurnTensor<B>) -> BurnTensor<B> {
        let u_shape = u.shape();
        let b_shape = b.shape();

        assert_eq!(u_shape.len(), 2, "U must be 2D matrix");
        assert_eq!(u_shape[0], u_shape[1], "U must be square");

        let n = u_shape[0];
        let u_data = u.to_vec();

        match b_shape.len() {
            1 => {
                // Solve U * x = b where b is a vector
                assert_eq!(b_shape[0], n, "Vector dimension must match matrix size");
                let b_data = b.to_vec();
                let mut x = vec![0.0; n];

                // Backward substitution
                for i in (0..n).rev() {
                    let mut sum = 0.0;
                    for j in (i + 1)..n {
                        sum += u_data[i * n + j] * x[j];
                    }
                    x[i] = (b_data[i] - sum) / u_data[i * n + i];
                }

                BurnTensor::new(&x, vec![n])
            }
            2 => {
                // Solve U * X = B where B is a matrix
                assert_eq!(b_shape[0], n, "Matrix dimension must match");
                let k = b_shape[1];
                let b_data = b.to_vec();
                let mut x = vec![0.0; n * k];

                // Backward substitution for each column
                for col in 0..k {
                    for i in (0..n).rev() {
                        let mut sum = 0.0;
                        for j in (i + 1)..n {
                            sum += u_data[i * n + j] * x[j * k + col];
                        }
                        x[i * k + col] = (b_data[i * k + col] - sum) / u_data[i * n + i];
                    }
                }

                BurnTensor::new(&x, vec![n, k])
            }
            _ => panic!("Unsupported tensor shape for solve: {:?}", b.shape()),
        }
    }

    pub(super) fn tensor_solve_cholesky(matrix: &BurnTensor<B>, b: &BurnTensor<B>) -> BurnTensor<B> {
        // Solve A * x = b where A = L * L^T using Cholesky decomposition
        let l = Self::tensor_cholesky(matrix);
        let y = Self::tensor_solve_triangular_lower(&l, b);
        // Manual transpose for lower triangular matrix
        let n = l.shape()[0];
        let l_data = l.to_vec();
        let mut l_t_data = vec![0.0; n * n];

        for i in 0..n {
            for j in 0..n {
                l_t_data[j * n + i] = l_data[i * n + j];
            }
        }

        let l_t = BurnTensor::new(&l_t_data, vec![n, n]);
        Self::tensor_solve_triangular_upper(&l_t, &y)
    }
}
