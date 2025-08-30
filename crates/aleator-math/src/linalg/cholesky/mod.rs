//! Cholesky decomposition for positive definite matrices.
//!
//! Provides in-place Cholesky decomposition optimized for covariance matrices.
//! The algorithm computes L such that A = L * L' where L is lower triangular.
//!
//! ## Why Cholesky?
//!
//! For multivariate normal proposals, we need to compute C^(1/2) * z where C is
//! the covariance matrix. Cholesky decomposition provides this efficiently:
//! - O(n³/3) computation (half the cost of general decomposition)
//! - Numerically stable for positive definite matrices
//! - Lower triangular structure enables efficient forward substitution
//!
//! ## Why In-Place?
//!
//! Covariance matrices are updated frequently in statistical algorithms. In-place
//! decomposition reuses memory, avoiding allocation in the hot path.

pub mod blocked;
pub mod updates;

use tracing::{instrument, trace, warn};

/// Get packed index for lower triangular storage.
///
/// For element (i,j) with i >= j, computes index i*(i+1)/2 + j safely.
#[inline]
fn packed_index(i: usize, j: usize) -> usize {
    debug_assert!(i >= j, "Invalid packed index: i={i}, j={j}");
    // Safe: i*(i+1)/2 + j where i >= j >= 0
    // Using bitshift for division by 2 (more efficient, no panic)
    (i.saturating_mul(i.saturating_add(1)) >> 1).saturating_add(j)
}

/// In-place Cholesky decomposition of a positive definite matrix.
///
/// Given symmetric positive definite matrix A, computes lower triangular L
/// such that A = L * L'. The input matrix is overwritten with L.
///
/// # Arguments
///
/// * `matrix` - Symmetric positive definite matrix in row-major order (modified in-place)
/// * `n` - Matrix dimension
///
/// # Returns
///
/// `true` if decomposition succeeded, `false` if matrix is not positive definite.
///
/// # Algorithm
///
/// Uses the standard Cholesky-Banachiewicz algorithm:
/// ```text
/// L[j,j] = sqrt(A[j,j] - sum_{k=0}^{j-1} L[j,k]²)
/// L[i,j] = (A[i,j] - sum_{k=0}^{j-1} L[i,k] * L[j,k]) / L[j,j]  for i > j
/// ```
///
/// Why this algorithm? Simple, cache-friendly, numerically stable.
#[instrument(level = "trace", skip(matrix), fields(dim = n))]
pub fn cholesky_decompose_inplace(matrix: &mut [f64], n: usize) -> bool {
    debug_assert_eq!(matrix.len(), n.saturating_mul(n), "Matrix size mismatch");

    trace!("Starting Cholesky decomposition");

    // Process column by column
    for j in 0..n {
        // Compute L[j,j] (diagonal element)
        let diag_idx = j.saturating_mul(n).saturating_add(j);

        let Some(&diag) = matrix.get(diag_idx) else {
            return false;
        };
        let mut sum = diag;

        // Subtract contributions from previous columns
        for k in 0..j {
            let idx = j.saturating_mul(n).saturating_add(k);
            if let Some(&ljk) = matrix.get(idx) {
                sum -= ljk * ljk;
            }
        }

        // Check positive definiteness
        if sum <= 0.0 {
            warn!(
                column = j,
                diagonal_value = sum,
                "Matrix not positive definite at column {}",
                j
            );
            return false;
        }

        let ljj = sum.sqrt();
        if let Some(elem) = matrix.get_mut(diag_idx) {
            *elem = ljj;
        }
        let inv_ljj = 1.0 / ljj;

        // Compute L[i,j] for i > j (column below diagonal)
        for i in j.saturating_add(1)..n {
            let idx = i.saturating_mul(n).saturating_add(j);

            let Some(&val) = matrix.get(idx) else {
                continue;
            };
            let mut sum = val;

            // Subtract contributions from previous columns
            for k in 0..j {
                let idx_i = i.saturating_mul(n).saturating_add(k);
                let idx_j = j.saturating_mul(n).saturating_add(k);

                if let (Some(&val_i), Some(&val_j)) = (matrix.get(idx_i), matrix.get(idx_j)) {
                    sum -= val_i * val_j;
                }
            }

            if let Some(elem) = matrix.get_mut(idx) {
                *elem = sum * inv_ljj;
            }
        }

        // Zero out upper triangle (not strictly necessary but cleaner)
        for i in 0..j {
            let idx = i.saturating_mul(n).saturating_add(j);
            if let Some(elem) = matrix.get_mut(idx) {
                *elem = 0.0;
            }
        }
    }

    trace!("Cholesky decomposition successful");
    true
}

/// Cholesky decomposition with regularization.
///
/// If the initial decomposition fails, adds small values to the diagonal
/// and retries. This handles near-singular matrices which are common in numerical computations.
///
/// # Arguments
///
/// * `matrix` - Input matrix (preserved)
/// * `output` - Output matrix for L (modified)
/// * `n` - Matrix dimension
/// * `epsilon` - Initial regularization value
///
/// # Returns
///
/// `Some(regularization_used)` if successful, `None` if failed even with regularization.
///
/// Why regularization? During adaptation, covariance estimates can become
/// near-singular. Small diagonal additions restore positive definiteness.
#[instrument(level = "debug", skip(matrix, output), fields(dim = n))]
pub fn cholesky_decompose_regularized(matrix: &[f64], output: &mut [f64], n: usize, epsilon: f64) -> Option<f64> {
    debug_assert_eq!(matrix.len(), n.saturating_mul(n), "Input matrix size mismatch");
    debug_assert_eq!(output.len(), n.saturating_mul(n), "Output matrix size mismatch");

    // Try without regularization first
    output.copy_from_slice(matrix);
    if cholesky_decompose_inplace(output, n) {
        trace!("Decomposition succeeded without regularization");
        return Some(0.0);
    }

    // Add increasing regularization until successful
    let mut reg = epsilon;
    for attempt in 1..=5 {
        trace!(attempt, regularization = reg, "Trying with regularization");

        // Copy matrix and add regularization to diagonal
        output.copy_from_slice(matrix);
        for i in 0..n {
            let idx = i.saturating_mul(n).saturating_add(i);
            if let Some(elem) = output.get_mut(idx) {
                *elem += reg;
            }
        }

        if cholesky_decompose_inplace(output, n) {
            trace!(regularization = reg, "Decomposition succeeded with regularization");
            return Some(reg);
        }

        // Increase regularization for next attempt
        reg *= 10.0;
    }

    warn!("Cholesky decomposition failed even with regularization");
    None
}

/// Apply lower triangular matrix: y = L * x.
///
/// Uses the structure of L (lower triangular) for efficiency.
///
/// Why separate from general matrix multiply? Skips upper triangle,
/// better cache usage, clearer intent.
#[inline]
pub fn apply_lower_triangular(
    l: &[f64],     // Lower triangular matrix (row-major)
    x: &[f64],     // Input vector
    y: &mut [f64], // Output vector
    n: usize,
) {
    debug_assert_eq!(l.len(), n.saturating_mul(n), "Matrix size mismatch");
    debug_assert_eq!(x.len(), n, "Input vector size mismatch");
    debug_assert_eq!(y.len(), n, "Output vector size mismatch");

    for i in 0..n {
        let mut sum = 0.0;
        let row_start = i.saturating_mul(n);

        // Only process lower triangle (j <= i)
        for j in 0..=i {
            let l_idx = row_start.saturating_add(j);
            if let (Some(&l_val), Some(&x_val)) = (l.get(l_idx), x.get(j)) {
                sum = l_val.mul_add(x_val, sum);
            }
        }

        if let Some(elem) = y.get_mut(i) {
            *elem = sum;
        }
    }
}

/// Solve lower triangular system: L * x = b for x.
///
/// Uses forward substitution. Used in some advanced statistical algorithms.
///
/// Why include? Might be needed for more sophisticated proposals.
#[inline]
pub fn solve_lower_triangular(
    l: &[f64],     // Lower triangular matrix (row-major)
    b: &[f64],     // Right-hand side
    x: &mut [f64], // Solution vector
    n: usize,
) -> bool {
    debug_assert_eq!(l.len(), n.saturating_mul(n), "Matrix size mismatch");
    debug_assert_eq!(b.len(), n, "RHS vector size mismatch");
    debug_assert_eq!(x.len(), n, "Solution vector size mismatch");

    // Forward substitution: x[i] = (b[i] - sum_{j<i} L[i,j] * x[j]) / L[i,i]
    for i in 0..n {
        let Some(&bi) = b.get(i) else {
            return false;
        };
        let mut sum = bi;

        let row_start = i.saturating_mul(n);

        // Subtract known components
        for j in 0..i {
            let l_idx = row_start.saturating_add(j);
            if let (Some(&l_val), Some(&x_val)) = (l.get(l_idx), x.get(j)) {
                sum -= l_val * x_val;
            }
        }

        // Check for zero diagonal (singular matrix)
        let diag_idx = row_start.saturating_add(i);
        let Some(&lii) = l.get(diag_idx) else {
            return false;
        };

        if lii.abs() < 1e-14 {
            warn!(row = i, diagonal = lii, "Near-zero diagonal in forward substitution");
            return false;
        }

        if let Some(elem) = x.get_mut(i) {
            *elem = sum / lii;
        }
    }

    true
}

/// Cholesky decomposition for packed lower triangular storage.
///
/// For a symmetric matrix stored in packed format (lower triangle only),
/// computes the Cholesky decomposition in-place.
///
/// # Packed Storage Format
///
/// For a symmetric matrix, we only store the lower triangle:
/// - Element (i,j) with i >= j is at index i*(i+1)/2 + j
/// - This reduces storage from n² to n*(n+1)/2 elements
///
/// # Returns
///
/// `true` if decomposition succeeded, `false` if matrix is not positive definite.
#[instrument(level = "trace", skip(packed), fields(dim = n))]
pub fn cholesky_decompose_packed(packed: &mut [f64], n: usize) -> bool {
    debug_assert_eq!(
        packed.len(),
        n.saturating_mul(n.saturating_add(1)) >> 1,
        "Packed array size mismatch"
    );

    trace!("Starting packed Cholesky decomposition");

    // Use helper function for safe packed indexing

    for j in 0..n {
        // Compute L[j,j] (diagonal element)
        let diag_idx = packed_index(j, j);
        let Some(&val) = packed.get(diag_idx) else {
            return false;
        };
        let mut sum = val;

        // Subtract contributions from previous columns
        for k in 0..j {
            let idx = packed_index(j, k);
            if let Some(&ljk) = packed.get(idx) {
                sum -= ljk * ljk;
            }
        }

        // Check positive definiteness
        if sum <= 0.0 {
            warn!(
                column = j,
                diagonal_value = sum,
                "Matrix not positive definite at column {}",
                j
            );
            return false;
        }

        let ljj = sum.sqrt();
        if let Some(elem) = packed.get_mut(diag_idx) {
            *elem = ljj;
        }
        let inv_ljj = 1.0 / ljj;

        // Compute L[i,j] for i > j (column below diagonal)
        for i in j.saturating_add(1)..n {
            let idx = packed_index(i, j);
            let Some(&val) = packed.get(idx) else {
                continue;
            };
            let mut sum = val;

            // Subtract contributions from previous columns
            for k in 0..j {
                let idx_i = packed_index(i, k);
                let idx_j = packed_index(j, k);

                if let (Some(&val_i), Some(&val_j)) = (packed.get(idx_i), packed.get(idx_j)) {
                    sum -= val_i * val_j;
                }
            }

            if let Some(elem) = packed.get_mut(idx) {
                *elem = sum * inv_ljj;
            }
        }
    }

    trace!("Packed Cholesky decomposition successful");
    true
}

/// Apply lower triangular matrix from packed storage: y = L * x.
///
/// Uses packed storage format for the lower triangular matrix.
#[inline]
pub fn apply_lower_triangular_packed(
    l_packed: &[f64], // Lower triangular matrix in packed format
    x: &[f64],        // Input vector
    y: &mut [f64],    // Output vector
    n: usize,
) {
    debug_assert_eq!(
        l_packed.len(),
        n.saturating_mul(n.saturating_add(1)) >> 1,
        "Packed matrix size mismatch"
    );
    debug_assert_eq!(x.len(), n, "Input vector size mismatch");
    debug_assert_eq!(y.len(), n, "Output vector size mismatch");

    for i in 0..n {
        let mut sum = 0.0;

        // Only process lower triangle (j <= i)
        for j in 0..=i {
            let idx = packed_index(i, j);
            if let (Some(&l_val), Some(&x_val)) = (l_packed.get(idx), x.get(j)) {
                sum = l_val.mul_add(x_val, sum);
            }
        }

        if let Some(elem) = y.get_mut(i) {
            *elem = sum;
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::indexing_slicing, clippy::unwrap_used)]
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_cholesky_simple() {
        // Simple 2x2 positive definite matrix
        // A = [[4, 2], [2, 3]]
        let mut matrix = vec![4.0, 2.0, 2.0, 3.0];

        assert!(cholesky_decompose_inplace(&mut matrix, 2));

        // Expected L = [[2, 0], [1, sqrt(2)]]
        assert_relative_eq!(matrix[0], 2.0); // L[0,0]
        assert_relative_eq!(matrix[1], 0.0); // L[0,1] (upper triangle zeroed)
        assert_relative_eq!(matrix[2], 1.0); // L[1,0]
        assert_relative_eq!(matrix[3], 2.0_f64.sqrt()); // L[1,1]
    }

    #[test]
    fn test_cholesky_not_positive_definite() {
        // Not positive definite (negative eigenvalue)
        let mut matrix = vec![1.0, 2.0, 2.0, 1.0];

        assert!(!cholesky_decompose_inplace(&mut matrix, 2));
    }

    #[test]
    fn test_cholesky_with_regularization() {
        // Near-singular matrix - eigenvalues are ~1.99999 and ~0.00001
        // This matrix is technically positive definite but numerically challenging
        let matrix = vec![1.0, 0.99999, 0.99999, 1.0];
        let mut output = vec![0.0; 4];

        let reg = cholesky_decompose_regularized(&matrix, &mut output, 2, 1e-6);
        assert!(reg.is_some());
        // May or may not need regularization depending on numerical precision
        // Just check that it succeeded
        assert!(reg.unwrap() >= 0.0);
    }

    #[test]
    fn test_apply_lower_triangular() {
        // L = [[2, 0], [1, 3]]
        let l = vec![2.0, 0.0, 1.0, 3.0];
        let x = vec![1.0, 2.0];
        let mut y = vec![0.0; 2];

        apply_lower_triangular(&l, &x, &mut y, 2);

        // y = L * x = [[2, 0], [1, 3]] * [1, 2] = [2, 7]
        assert_relative_eq!(y[0], 2.0);
        assert_relative_eq!(y[1], 7.0);
    }

    #[test]
    fn test_cholesky_packed() {
        // Simple 2x2 positive definite matrix
        // A = [[4, 2], [2, 3]]
        // Packed format stores: [4, 2, 3]
        let mut packed = vec![4.0, 2.0, 3.0];

        assert!(cholesky_decompose_packed(&mut packed, 2));

        // Expected L = [[2, 0], [1, sqrt(2)]]
        // Packed format: [2, 1, sqrt(2)]
        assert_relative_eq!(packed[0], 2.0); // L[0,0]
        assert_relative_eq!(packed[1], 1.0); // L[1,0]
        assert_relative_eq!(packed[2], 2.0_f64.sqrt()); // L[1,1]
    }

    #[test]
    fn test_apply_packed() {
        // L = [[2, 0], [1, 3]] in packed format
        let l_packed = vec![2.0, 1.0, 3.0];
        let x = vec![1.0, 2.0];
        let mut y = vec![0.0; 2];

        apply_lower_triangular_packed(&l_packed, &x, &mut y, 2);

        // y = L * x = [[2, 0], [1, 3]] * [1, 2] = [2, 7]
        assert_relative_eq!(y[0], 2.0);
        assert_relative_eq!(y[1], 7.0);
    }

    #[test]
    fn test_solve_lower_triangular() {
        // L = [[2, 0], [1, 3]]
        let l = vec![2.0, 0.0, 1.0, 3.0];
        let b = vec![2.0, 7.0];
        let mut x = vec![0.0; 2];

        assert!(solve_lower_triangular(&l, &b, &mut x, 2));

        // Should recover x = [1, 2]
        assert_relative_eq!(x[0], 1.0, epsilon = 1e-10);
        assert_relative_eq!(x[1], 2.0, epsilon = 1e-10);
    }
}
