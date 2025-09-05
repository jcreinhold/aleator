//! Rank-1 updates for Cholesky factorization.
//!
//! Provides efficient O(n²) algorithms for updating Cholesky factors when the
//! underlying matrix undergoes rank-1 modifications (A' = A ± xx^T).

// Mathematical code uses standard notation: L for matrices, x/s for vectors, n for dimensions
#![allow(clippy::many_single_char_names)]
// Matrix operations require explicit indices for packed/strided access patterns
#![allow(clippy::needless_range_loop)]

use crate::linalg::error::LinalgError;

/// Perform rank-1 update on Cholesky factor: L' where L'^T L' = L^T L + α x x^T.
///
/// Given the Cholesky factor L of matrix A, computes the Cholesky factor L' of
/// A + α x x^T in O(n²) time instead of O(n³) for full recomputation.
///
/// # Algorithm
///
/// Uses the standard Cholesky rank-1 update algorithm:
/// 1. Transform x to s = L^(-1) x (forward substitution)
/// 2. Update L column by column using Givens rotations
///
/// # Arguments
///
/// * `l` - Lower triangular Cholesky factor (n×n, modified in-place)
/// * `x` - Update vector (length n)
/// * `alpha` - Scale factor (must be > 0 for positive definiteness)
/// * `workspace` - Temporary storage (length n, avoids allocation)
/// * `n` - Matrix dimension
///
/// # Returns
///
/// Returns error if update would make matrix non-positive definite.
pub fn cholesky_rank1_update(
    l: &mut [f64],
    x: &[f64],
    alpha: f64,
    workspace: &mut [f64],
    n: usize,
) -> Result<(), LinalgError> {
    debug_assert_eq!(l.len(), n * n, "Cholesky factor size mismatch");
    debug_assert_eq!(x.len(), n, "Update vector size mismatch");
    debug_assert!(workspace.len() >= n, "Workspace too small");

    if alpha <= 0.0 {
        return Err(LinalgError::InvalidOperation(
            "Rank-1 update requires positive alpha".into(),
        ));
    }

    // Copy x to workspace (will be modified)
    workspace[..n].copy_from_slice(x);
    let s = &mut workspace[..n];

    // Forward substitution: solve L s = x for s
    for i in 0..n {
        let l_ii = l[i * n + i];
        if l_ii <= 0.0 {
            return Err(LinalgError::DecompositionFailed(
                "Cholesky factor has non-positive diagonal",
            ));
        }

        // s[i] = (x[i] - sum_{j<i} L[i,j] * s[j]) / L[i,i]
        let mut sum = 0.0;
        for j in 0..i {
            sum += l[i * n + j] * s[j];
        }
        s[i] = (s[i] - sum) / l_ii;
    }

    // Now s = L^(-1) x, so L^T L + α x x^T = L^T (I + α s s^T) L
    // We need to update L to L' such that L'^T L' = L^T (I + α s s^T) L

    let mut beta = alpha.sqrt();

    // Apply sequence of Givens rotations to update L
    for k in 0..n {
        let r = (beta * beta * s[k]).mul_add(s[k], 1.0).sqrt();
        let c = 1.0 / r;
        let s_k = beta * s[k] / r;

        // Update diagonal element
        l[k * n + k] *= r;

        // Update column k below diagonal
        for i in (k + 1)..n {
            let l_ik = l[i * n + k];
            l[i * n + k] = (s_k * beta).mul_add(s[i], l_ik);
            s[i] -= s_k * l_ik / (beta * r);
        }

        // Update beta for next iteration
        beta *= c;
    }

    Ok(())
}

/// Perform rank-1 downdate on Cholesky factor: L' where L'^T L' = L^T L - α x x^T.
///
/// Given the Cholesky factor L of matrix A, computes the Cholesky factor L' of
/// A - α x x^T in O(n²) time.
///
/// # Safety
///
/// This operation can fail if the downdate makes the matrix non-positive definite.
/// The function checks this condition and returns an error if it would occur.
///
/// # Arguments
///
/// * `l` - Lower triangular Cholesky factor (n×n, modified in-place)
/// * `x` - Downdate vector (length n)
/// * `alpha` - Scale factor (must be > 0)
/// * `workspace` - Temporary storage (length n)
/// * `n` - Matrix dimension
pub fn cholesky_rank1_downdate(
    l: &mut [f64],
    x: &[f64],
    alpha: f64,
    workspace: &mut [f64],
    n: usize,
) -> Result<(), LinalgError> {
    debug_assert_eq!(l.len(), n * n, "Cholesky factor size mismatch");
    debug_assert_eq!(x.len(), n, "Downdate vector size mismatch");
    debug_assert!(workspace.len() >= n, "Workspace too small");

    if alpha <= 0.0 {
        return Err(LinalgError::InvalidOperation(
            "Rank-1 downdate requires positive alpha".into(),
        ));
    }

    // Copy x to workspace
    workspace[..n].copy_from_slice(x);
    let s = &mut workspace[..n];

    // Forward substitution: solve L s = x
    for i in 0..n {
        let l_ii = l[i * n + i];
        if l_ii <= 0.0 {
            return Err(LinalgError::DecompositionFailed(
                "Cholesky factor has non-positive diagonal",
            ));
        }

        let mut sum = 0.0;
        for j in 0..i {
            sum += l[i * n + j] * s[j];
        }
        s[i] = (s[i] - sum) / l_ii;
    }

    // Check if downdate would make matrix non-positive definite
    let beta_sq = alpha;
    let norm_s_sq: f64 = s.iter().map(|&x| x * x).sum();
    if beta_sq * norm_s_sq >= 1.0 {
        return Err(LinalgError::InvalidOperation(
            "Downdate would make matrix non-positive definite".into(),
        ));
    }

    let mut beta = beta_sq.sqrt();

    // Apply sequence of Givens rotations for downdate
    for k in 0..n {
        let temp = (beta * beta * s[k]).mul_add(-s[k], 1.0);
        if temp <= 0.0 {
            return Err(LinalgError::InvalidOperation(
                "Downdate would make matrix non-positive definite".into(),
            ));
        }

        let r = temp.sqrt();
        let c = r;
        let s_k = beta * s[k];

        // Update diagonal element
        l[k * n + k] *= r;

        // Update column k below diagonal
        for i in (k + 1)..n {
            let l_ik = l[i * n + k];
            l[i * n + k] = (s_k * beta).mul_add(-s[i], l_ik) / r;
            s[i] = s[i].mul_add(c, s_k * l_ik / beta);
        }

        // Update beta for next iteration
        beta *= c;
    }

    Ok(())
}

/// Rank-1 update for packed lower triangular storage.
///
/// Specialized version for matrices stored in packed format (only lower triangle).
/// Used by `SmallCovariance` for efficient stack-allocated matrices.
pub fn cholesky_rank1_update_packed(
    l: &mut [f64],
    x: &[f64],
    alpha: f64,
    workspace: &mut [f64],
    n: usize,
) -> Result<(), LinalgError> {
    let packed_size = n * (n + 1) / 2;
    debug_assert_eq!(l.len(), packed_size, "Packed Cholesky factor size mismatch");
    debug_assert_eq!(x.len(), n, "Update vector size mismatch");
    debug_assert!(workspace.len() >= n, "Workspace too small");

    if alpha <= 0.0 {
        return Err(LinalgError::InvalidOperation(
            "Rank-1 update requires positive alpha".into(),
        ));
    }

    // Copy x to workspace
    workspace[..n].copy_from_slice(x);
    let s = &mut workspace[..n];

    // Forward substitution with packed storage
    for i in 0..n {
        let diag_idx = i * (i + 1) / 2 + i;
        let l_ii = l[diag_idx];
        if l_ii <= 0.0 {
            return Err(LinalgError::DecompositionFailed(
                "Cholesky factor has non-positive diagonal",
            ));
        }

        let mut sum = 0.0;
        for j in 0..i {
            let idx = i * (i + 1) / 2 + j;
            sum += l[idx] * s[j];
        }
        s[i] = (s[i] - sum) / l_ii;
    }

    let mut beta = alpha.sqrt();

    // Apply Givens rotations with packed storage
    for k in 0..n {
        let r = (beta * beta * s[k]).mul_add(s[k], 1.0).sqrt();
        let c = 1.0 / r;
        let s_k = beta * s[k] / r;

        // Update diagonal
        let diag_idx = k * (k + 1) / 2 + k;
        l[diag_idx] *= r;

        // Update column k below diagonal
        for i in (k + 1)..n {
            let idx = i * (i + 1) / 2 + k;
            let l_ik = l[idx];
            l[idx] = (s_k * beta).mul_add(s[i], l_ik);
            s[i] -= s_k * l_ik / (beta * r);
        }

        // Update beta
        beta *= c;
    }

    Ok(())
}

/// Rank-1 downdate for packed lower triangular storage.
pub fn cholesky_rank1_downdate_packed(
    l: &mut [f64],
    x: &[f64],
    alpha: f64,
    workspace: &mut [f64],
    n: usize,
) -> Result<(), LinalgError> {
    let packed_size = n * (n + 1) / 2;
    debug_assert_eq!(l.len(), packed_size, "Packed Cholesky factor size mismatch");
    debug_assert_eq!(x.len(), n, "Downdate vector size mismatch");
    debug_assert!(workspace.len() >= n, "Workspace too small");

    if alpha <= 0.0 {
        return Err(LinalgError::InvalidOperation(
            "Rank-1 downdate requires positive alpha".into(),
        ));
    }

    // Copy x to workspace
    workspace[..n].copy_from_slice(x);
    let s = &mut workspace[..n];

    // Forward substitution with packed storage
    for i in 0..n {
        let diag_idx = i * (i + 1) / 2 + i;
        let l_ii = l[diag_idx];
        if l_ii <= 0.0 {
            return Err(LinalgError::DecompositionFailed(
                "Cholesky factor has non-positive diagonal",
            ));
        }

        let mut sum = 0.0;
        for j in 0..i {
            let idx = i * (i + 1) / 2 + j;
            sum += l[idx] * s[j];
        }
        s[i] = (s[i] - sum) / l_ii;
    }

    // Check if downdate is safe
    let beta_sq = alpha;
    let norm_s_sq: f64 = s.iter().map(|&x| x * x).sum();
    if beta_sq * norm_s_sq >= 1.0 {
        return Err(LinalgError::InvalidOperation(
            "Downdate would make matrix non-positive definite".into(),
        ));
    }

    let mut beta = beta_sq.sqrt();

    // Apply Givens rotations for downdate
    for k in 0..n {
        let temp = (beta * beta * s[k]).mul_add(-s[k], 1.0);
        if temp <= 0.0 {
            return Err(LinalgError::InvalidOperation(
                "Downdate would make matrix non-positive definite".into(),
            ));
        }

        let r = temp.sqrt();
        let c = r;
        let s_k = beta * s[k];

        // Update diagonal
        let diag_idx = k * (k + 1) / 2 + k;
        l[diag_idx] *= r;

        // Update column k below diagonal
        for i in (k + 1)..n {
            let idx = i * (i + 1) / 2 + k;
            let l_ik = l[idx];
            l[idx] = (s_k * beta).mul_add(-s[i], l_ik) / r;
            s[i] = s[i].mul_add(c, s_k * l_ik / beta);
        }

        // Update beta
        beta *= c;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_rank1_update_identity() {
        // Start with identity matrix (L = I)
        let n = 3;
        let mut l = vec![0.0; n * n];
        for i in 0..n {
            l[i * n + i] = 1.0;
        }

        // Update with e1 = [1, 0, 0], alpha = 0.5
        // Result should be Cholesky factor of I + 0.5 * e1 * e1^T
        let x = vec![1.0, 0.0, 0.0];
        let alpha = 0.5;
        let mut workspace = vec![0.0; n];

        let result = cholesky_rank1_update(&mut l, &x, alpha, &mut workspace, n);
        assert!(result.is_ok());

        // The (0,0) element should be sqrt(1 + 0.5) = sqrt(1.5)
        assert_relative_eq!(l[0], 1.5_f64.sqrt(), epsilon = 1e-10);
        // Other diagonal elements should remain 1
        assert_relative_eq!(l[4], 1.0, epsilon = 1e-10);
        assert_relative_eq!(l[8], 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_rank1_downdate_scaled() {
        // Start with scaled identity (diagonal = 2)
        let n = 3;
        let mut l = vec![0.0; n * n];
        for i in 0..n {
            l[i * n + i] = 2.0_f64.sqrt(); // Cholesky factor of 2*I
        }

        // Downdate with e1 = [1, 0, 0], alpha = 0.5
        let x = vec![1.0, 0.0, 0.0];
        let alpha = 0.5;
        let mut workspace = vec![0.0; n];

        let result = cholesky_rank1_downdate(&mut l, &x, alpha, &mut workspace, n);
        assert!(result.is_ok());

        // The (0,0) element should be sqrt(2 - 0.5) = sqrt(1.5)
        assert_relative_eq!(l[0], 1.5_f64.sqrt(), epsilon = 1e-10);
    }

    #[test]
    fn test_unsafe_downdate() {
        // Try to downdate identity by too much
        let n = 3;
        let mut l = vec![0.0; n * n];
        for i in 0..n {
            l[i * n + i] = 1.0;
        }

        let x = vec![1.0, 0.0, 0.0];
        let alpha = 2.0; // Would make matrix non-positive definite
        let mut workspace = vec![0.0; n];

        let result = cholesky_rank1_downdate(&mut l, &x, alpha, &mut workspace, n);
        assert!(result.is_err());
    }

    #[test]
    fn test_packed_update() {
        // Identity matrix in packed format
        let n = 3;
        let packed_size = n * (n + 1) / 2;
        let mut l = vec![0.0; packed_size];
        l[0] = 1.0; // (0,0)
        l[2] = 1.0; // (1,1)
        l[5] = 1.0; // (2,2)

        let x = vec![1.0, 0.0, 0.0];
        let alpha = 0.5;
        let mut workspace = vec![0.0; n];

        let result = cholesky_rank1_update_packed(&mut l, &x, alpha, &mut workspace, n);
        assert!(result.is_ok());

        assert_relative_eq!(l[0], 1.5_f64.sqrt(), epsilon = 1e-10);
        assert_relative_eq!(l[2], 1.0, epsilon = 1e-10);
        assert_relative_eq!(l[5], 1.0, epsilon = 1e-10);
    }
}
