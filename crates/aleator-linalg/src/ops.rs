//! Pure functions for linear algebra operations.
//!
//! This module provides low-level linear algebra operations as pure functions.
//! All functions operate on slices for maximum flexibility and zero-copy semantics.
//!
//! ## Why Pure Functions?
//!
//! Each function does ONE thing, has no state, and can be tested/optimized independently.
//! The compiler can inline aggressively and apply SIMD optimizations.
//!
//! ## Why These Specific Operations?
//!
//! These are the only operations actually used in MCMC:
//! - `axpy`: For vector updates (proposals)
//! - `dot`: For inner products (covariance)
//! - `gemv`: For applying Cholesky factor
//! - `outer_product_update`: For covariance updates

#![allow(dead_code)]

use tracing::{instrument, trace};

/// Compute y = a*x + b*y (AXPY operation).
///
/// Why this signature? Matches BLAS for familiarity, enables in-place updates.
/// Why inline(always)? Critical hot path, must be inlined for performance.
#[inline]
#[allow(clippy::many_single_char_names)]
pub fn axpy(a: f64, x: &[f64], b: f64, y: &mut [f64]) {
    debug_assert_eq!(x.len(), y.len(), "Vector dimension mismatch");

    // Use iterators - compiler will auto-vectorize when possible
    for (yi, xi) in y.iter_mut().zip(x.iter()) {
        *yi = a.mul_add(*xi, b * *yi);
    }
}

/// Compute dot product of two vectors.
///
/// Why return f64? Dot product always produces scalar.
/// Why not use iterator? Explicit loop enables better optimization.
#[inline]
pub fn dot(x: &[f64], y: &[f64]) -> f64 {
    debug_assert_eq!(x.len(), y.len(), "Vector dimension mismatch");

    // Iterator version - compiler optimizes this well
    x.iter().zip(y.iter()).map(|(xi, yi)| xi * yi).sum()
}

/// Compute sum of squares of vector elements.
///
/// Why this function? Common operation in NUTS for kinetic energy.
#[inline]
pub fn sum_of_squares(x: &[f64]) -> f64 {
    x.iter().map(|xi| xi * xi).sum()
}

/// Scale vector by scalar: x *= a.
///
/// Why separate from axpy? Common operation, simpler optimization.
#[inline]
pub fn scale(a: f64, x: &mut [f64]) {
    // Compiler recognizes this pattern and uses SIMD
    for xi in x.iter_mut() {
        *xi *= a;
    }
}

/// Copy vector: y = x.
///
/// Why wrap `copy_from_slice`? Consistent API, can add debug checks.
#[inline]
pub fn copy(x: &[f64], y: &mut [f64]) {
    debug_assert_eq!(x.len(), y.len(), "Vector dimension mismatch");
    y.copy_from_slice(x);
}

/// Matrix-vector multiply: y = alpha * A * x + beta * y.
///
/// Why GEMV signature? General form covers all use cases.
/// Why row-major? Better cache locality for our access patterns.
#[inline]
pub fn gemv(
    alpha: f64,
    a: &[f64], // Matrix in row-major order
    x: &[f64], // Input vector
    beta: f64,
    y: &mut [f64], // Output vector
    n: usize,      // Matrix dimension (n x n)
) {
    debug_assert_eq!(a.len(), n.saturating_mul(n), "Matrix size mismatch");
    debug_assert_eq!(x.len(), n, "Input vector size mismatch");
    debug_assert_eq!(y.len(), n, "Output vector size mismatch");

    // Scale y by beta first (handles beta = 0 case cleanly)
    #[allow(clippy::float_cmp)] // Exact comparisons are intentional for performance
    if beta == 0.0 {
        y.fill(0.0);
    } else if beta != 1.0 {
        scale(beta, y);
    }

    // Add alpha * A * x
    for i in 0..n {
        let row_start = i.saturating_mul(n);
        let row_end = row_start.saturating_add(n);

        if let Some(row) = a.get(row_start..row_end) {
            // Dot product of row with x
            let sum: f64 = row.iter().zip(x.iter()).map(|(aij, xj)| aij * xj).sum();

            if let Some(yi) = y.get_mut(i) {
                *yi = alpha.mul_add(sum, *yi);
            }
        }
    }
}

/// Lower triangular matrix-vector multiply: y = L * x.
///
/// Why separate function? Can skip upper triangle, better performance.
/// Why used? Applying Cholesky factor for multivariate proposals.
#[inline]
pub fn trmv_lower(
    l: &[f64],     // Lower triangular matrix in row-major order
    x: &[f64],     // Input vector
    y: &mut [f64], // Output vector
    n: usize,      // Matrix dimension
) {
    debug_assert_eq!(l.len(), n.saturating_mul(n), "Matrix size mismatch");
    debug_assert_eq!(x.len(), n, "Input vector size mismatch");
    debug_assert_eq!(y.len(), n, "Output vector size mismatch");

    y.fill(0.0);

    // For lower triangular: L[i,j] = 0 for j > i
    for i in 0..n {
        let row_start = i.saturating_mul(n);
        let mut sum = 0.0;

        // Only iterate up to diagonal
        for j in 0..=i {
            let idx = row_start.saturating_add(j);
            if let (Some(&lij), Some(&xj)) = (l.get(idx), x.get(j)) {
                sum = lij.mul_add(xj, sum);
            }
        }

        if let Some(yi) = y.get_mut(i) {
            *yi = sum;
        }
    }
}

/// Update covariance with outer product: C = C + a * x * x'.
///
/// Why this operation? Core of Welford's algorithm for covariance estimation.
/// Why in-place? Avoids allocation in hot path.
#[instrument(level = "trace", skip_all)]
pub fn outer_product_update(
    c: &mut [f64], // Covariance matrix (row-major, modified in-place)
    x: &[f64],     // Vector
    a: f64,        // Scale factor
    n: usize,      // Dimension
) {
    debug_assert_eq!(c.len(), n.saturating_mul(n), "Matrix size mismatch");
    debug_assert_eq!(x.len(), n, "Vector size mismatch");

    trace!(dim = n, scale = a, "Updating covariance with outer product");

    // C[i,j] += a * x[i] * x[j]
    // Why nested loops? Compiler optimizes better than iterator chains
    for i in 0..n {
        if let Some(&xi) = x.get(i) {
            let xi_scaled = a * xi;
            let row_start = i.saturating_mul(n);

            // Exploit symmetry: only compute lower triangle
            for j in 0..=i {
                if let Some(&xj) = x.get(j) {
                    let update = xi_scaled * xj;
                    let idx = row_start.saturating_add(j);

                    if let Some(cij) = c.get_mut(idx) {
                        *cij += update;
                    }

                    // Mirror to upper triangle
                    if i != j {
                        let idx_transpose = j.saturating_mul(n).saturating_add(i);
                        if let Some(cji) = c.get_mut(idx_transpose) {
                            *cji += update;
                        }
                    }
                }
            }
        }
    }
}

/// Solve triangular system: L * x = b or L' * x = b.
///
/// Why needed? Core operation for solving with Cholesky factors.
/// Why separate? Can optimize for triangular structure.
#[inline]
pub fn solve_triangular(
    l: &[f64],     // Triangular matrix in row-major order
    b: &[f64],     // Right-hand side
    x: &mut [f64], // Solution vector
    n: usize,      // Matrix dimension
    lower: bool,   // true for lower triangular, false for upper
) {
    debug_assert_eq!(l.len(), n.saturating_mul(n), "Matrix size mismatch");
    debug_assert_eq!(b.len(), n, "RHS size mismatch");
    debug_assert_eq!(x.len(), n, "Solution size mismatch");

    if lower {
        // Forward substitution for L * x = b
        for i in 0..n {
            let mut sum = b.get(i).copied().unwrap_or(0.0);
            let row_start = i.saturating_mul(n);

            for j in 0..i {
                let idx = row_start.saturating_add(j);
                if let (Some(&lij), Some(&xj)) = (l.get(idx), x.get(j)) {
                    sum -= lij * xj;
                }
            }

            let diag_idx = row_start.saturating_add(i);
            if let (Some(&lii), Some(xi)) = (l.get(diag_idx), x.get_mut(i)) {
                *xi = sum / lii;
            }
        }
    } else {
        // Backward substitution for L' * x = b
        for i in (0..n).rev() {
            let mut sum = b.get(i).copied().unwrap_or(0.0);

            for j in i.saturating_add(1)..n {
                let idx = j.saturating_mul(n).saturating_add(i);
                if let (Some(&lji), Some(&xj)) = (l.get(idx), x.get(j)) {
                    sum -= lji * xj;
                }
            }

            let diag_idx = i.saturating_mul(n).saturating_add(i);
            if let (Some(&lii), Some(xi)) = (l.get(diag_idx), x.get_mut(i)) {
                *xi = sum / lii;
            }
        }
    }
}

/// Add regularization to diagonal: C\[i,i\] += epsilon.
///
/// Why needed? Ensures positive definiteness for Cholesky decomposition.
/// Why separate function? Clear intent, easy to adjust regularization strategy.
#[inline]
pub fn add_diagonal(c: &mut [f64], epsilon: f64, n: usize) {
    debug_assert_eq!(c.len(), n.saturating_mul(n), "Matrix size mismatch");

    for i in 0..n {
        let idx = i.saturating_mul(n).saturating_add(i);
        if let Some(cii) = c.get_mut(idx) {
            *cii += epsilon;
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn test_axpy() {
        let x = vec![1.0, 2.0, 3.0];
        let mut y = vec![4.0, 5.0, 6.0];

        super::axpy(2.0, &x, 3.0, &mut y);

        approx::assert_relative_eq!(y[0], 2.0f64.mul_add(1.0, 3.0 * 4.0)); // 14.0
        approx::assert_relative_eq!(y[1], 2.0f64.mul_add(2.0, 3.0 * 5.0)); // 19.0
        approx::assert_relative_eq!(y[2], 2.0f64.mul_add(3.0, 3.0 * 6.0)); // 24.0
    }

    #[test]
    fn test_dot() {
        let x = vec![1.0, 2.0, 3.0];
        let y = vec![4.0, 5.0, 6.0];

        let result = super::dot(&x, &y);

        approx::assert_relative_eq!(result, 3.0f64.mul_add(6.0, 1.0f64.mul_add(4.0, 2.0 * 5.0))); // 32.0
    }

    #[test]
    fn test_gemv() {
        // 2x2 matrix in row-major order
        let a = vec![
            1.0, 2.0, // First row
            3.0, 4.0, // Second row
        ];
        let x = vec![5.0, 6.0];
        let mut y = vec![7.0, 8.0];

        super::gemv(2.0, &a, &x, 3.0, &mut y, 2);

        // y = 2.0 * A * x + 3.0 * y
        // A * x = [1*5 + 2*6, 3*5 + 4*6] = [17, 39]
        // Result = 2.0 * [17, 39] + 3.0 * [7, 8] = [34, 78] + [21, 24] = [55, 102]
        approx::assert_relative_eq!(y[0], 55.0);
        approx::assert_relative_eq!(y[1], 102.0);
    }

    #[test]
    fn test_outer_product_update() {
        let mut c = vec![0.0; 4]; // 2x2 matrix
        let x = vec![2.0, 3.0];

        super::outer_product_update(&mut c, &x, 0.5, 2);

        // C += 0.5 * x * x'
        // x * x' = [[4, 6], [6, 9]]
        // 0.5 * x * x' = [[2, 3], [3, 4.5]]
        approx::assert_relative_eq!(c[0], 2.0); // C[0,0]
        approx::assert_relative_eq!(c[1], 3.0); // C[0,1]
        approx::assert_relative_eq!(c[2], 3.0); // C[1,0]
        approx::assert_relative_eq!(c[3], 4.5); // C[1,1]
    }
}
