//! Blocked Cholesky decomposition for improved cache performance.
//!
//! Uses blocking/tiling to improve cache locality and enable SIMD operations.
//! Significantly faster than naive algorithm for large matrices.

use tracing::{instrument, trace};

/// Block size for cache optimization.
/// 64 f64 values = 512 bytes = 8 cache lines.
/// Fits comfortably in L1 cache while maximizing reuse.
const BLOCK_SIZE: usize = 64;

/// Blocked Cholesky decomposition with cache optimization.
///
/// Decomposes matrix into blocks and processes them to maximize cache reuse.
/// Falls back to standard algorithm for small matrices.
///
/// # Algorithm
///
/// Partition matrix into blocks:
/// ```text
/// A = [ A11 A12 ]
///     [ A21 A22 ]
/// ```
///
/// Cholesky decomposition:
/// ```text
/// L11 = cholesky(A11)
/// L21 = A21 * L11^(-T)
/// L22 = cholesky(A22 - L21 * L21^T)
/// ```
#[instrument(level = "trace", skip(matrix), fields(dim = n))]
pub fn cholesky_decompose_blocked(matrix: &mut [f64], n: usize) -> bool {
    debug_assert_eq!(matrix.len(), n.saturating_mul(n), "Matrix size mismatch");

    // Use standard algorithm for small matrices
    if n <= BLOCK_SIZE {
        return cholesky_decompose_standard(matrix, n);
    }

    trace!("Starting blocked Cholesky decomposition");

    // Process matrix in blocks
    for k in (0..n).step_by(BLOCK_SIZE) {
        let block_size = BLOCK_SIZE.min(n - k);

        // Decompose diagonal block A[k:k+bs, k:k+bs]
        if !cholesky_decompose_block(matrix, n, k, block_size) {
            return false;
        }

        // Update trailing submatrix
        if k + block_size < n {
            update_trailing_matrix(matrix, n, k, block_size);
        }
    }

    trace!("Blocked Cholesky decomposition successful");
    true
}

/// Decompose a diagonal block.
#[inline]
fn cholesky_decompose_block(matrix: &mut [f64], n: usize, k: usize, block_size: usize) -> bool {
    // Standard Cholesky on the diagonal block
    for j in 0..block_size {
        let col = k + j;
        let diag_idx = col * n + col;

        // Compute L[col,col]
        let mut sum = matrix[diag_idx];
        for p in k..col {
            let idx = col * n + p;
            sum -= matrix[idx] * matrix[idx];
        }

        if sum <= 0.0 {
            return false;
        }

        let diag = sum.sqrt();
        matrix[diag_idx] = diag;
        let inv_diag = 1.0 / diag;

        // Compute L[i,col] for i > col in this block
        for i in (col + 1)..n.min(k + block_size) {
            let idx = i * n + col;
            let mut sum = matrix[idx];

            for p in k..col {
                let idx_i = i * n + p;
                let idx_j = col * n + p;
                sum -= matrix[idx_i] * matrix[idx_j];
            }

            matrix[idx] = sum * inv_diag;
        }

        // Compute L[i,col] for i > col outside this block
        for i in (k + block_size)..n {
            let idx = i * n + col;
            let mut sum = matrix[idx];

            for p in k..col {
                let idx_i = i * n + p;
                let idx_j = col * n + p;
                sum -= matrix[idx_i] * matrix[idx_j];
            }

            matrix[idx] = sum * inv_diag;
        }

        // Zero upper triangle
        for i in 0..col {
            matrix[i * n + col] = 0.0;
        }
    }

    true
}

/// Update trailing submatrix after diagonal block decomposition.
///
/// Performs rank-k update: A22 = A22 - L21 * L21^T
#[inline]
fn update_trailing_matrix(matrix: &mut [f64], n: usize, k: usize, block_size: usize) {
    // Use BLAS-3 style blocked update for better cache performance
    let kb = k + block_size;

    // Process the update in blocks for cache efficiency
    for j in kb..n {
        for i in j..n {
            // Compute dot product L[i,k:kb] * L[j,k:kb]
            // This is the critical inner loop - optimize with SIMD if available
            let sum = {
                #[cfg(feature = "simd")]
                {
                    use aleator_simd::linalg::dot_product_simd;
                    let row_i = &matrix[i * n + k..i * n + kb];
                    let row_j = &matrix[j * n + k..j * n + kb];
                    dot_product_simd(row_i, row_j)
                }

                #[cfg(not(feature = "simd"))]
                {
                    let mut sum = 0.0;
                    for p in k..kb {
                        sum += matrix[i * n + p] * matrix[j * n + p];
                    }
                    sum
                }
            };

            matrix[i * n + j] -= sum;
        }
    }
}

/// Standard Cholesky decomposition (for small matrices or blocks).
#[inline]
fn cholesky_decompose_standard(matrix: &mut [f64], n: usize) -> bool {
    for j in 0..n {
        let diag_idx = j * n + j;

        // Compute L[j,j]
        let mut sum = matrix[diag_idx];
        for k in 0..j {
            let idx = j * n + k;
            sum -= matrix[idx] * matrix[idx];
        }

        if sum <= 0.0 {
            return false;
        }

        let ljj = sum.sqrt();
        matrix[diag_idx] = ljj;
        let inv_ljj = 1.0 / ljj;

        // Compute L[i,j] for i > j
        for i in (j + 1)..n {
            let idx = i * n + j;
            let mut sum = matrix[idx];

            for k in 0..j {
                let idx_i = i * n + k;
                let idx_j = j * n + k;
                sum -= matrix[idx_i] * matrix[idx_j];
            }

            matrix[idx] = sum * inv_ljj;
        }

        // Zero upper triangle
        for i in 0..j {
            matrix[i * n + j] = 0.0;
        }
    }

    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(clippy::suspicious_operation_groupings)] // Formula is (i+k)*(j+k)/(n*n), not typo
    fn create_positive_definite_matrix(n: usize) -> Vec<f64> {
        let mut matrix = vec![0.0; n * n];

        // Create symmetric positive definite matrix
        // A = B * B^T + I
        for i in 0..n {
            for j in 0..=i {
                let mut sum = if i == j { 1.0 } else { 0.0 };
                for k in 0..n {
                    sum += (i as f64 + k as f64) * (j as f64 + k as f64) / (n as f64 * n as f64);
                }
                matrix[i * n + j] = sum;
                if i != j {
                    matrix[j * n + i] = sum;
                }
            }
        }

        matrix
    }

    #[test]
    #[allow(clippy::float_cmp)] // Testing exact zero values set by algorithm
    fn test_blocked_cholesky_small() {
        let n = 4;
        let mut matrix = create_positive_definite_matrix(n);

        assert!(cholesky_decompose_blocked(&mut matrix, n));

        // Verify it's lower triangular
        for i in 0..n {
            for j in (i + 1)..n {
                assert_eq!(matrix[i * n + j], 0.0);
            }
        }
    }

    #[test]
    fn test_blocked_cholesky_large() {
        let n = 128;
        let mut matrix = create_positive_definite_matrix(n);

        assert!(cholesky_decompose_blocked(&mut matrix, n));

        // Verify it's lower triangular
        for i in 0..n {
            for j in (i + 1)..n {
                assert!((matrix[i * n + j]).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_blocked_vs_standard() {
        let n = 32;
        let original = create_positive_definite_matrix(n);

        let mut matrix1 = original.clone();
        let mut matrix2 = original;

        assert!(cholesky_decompose_blocked(&mut matrix1, n));
        assert!(cholesky_decompose_standard(&mut matrix2, n));

        // Results should be nearly identical
        for i in 0..n * n {
            assert!((matrix1[i] - matrix2[i]).abs() < 1e-10);
        }
    }
}
