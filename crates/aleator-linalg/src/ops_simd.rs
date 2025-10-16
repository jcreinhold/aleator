//! SIMD-optimized linear algebra operations.
//!
//! Provides SIMD-accelerated implementations of critical operations.
//! Falls back to scalar implementation when SIMD is not available.

#![allow(dead_code)]

use aleator_simd::linalg::{axpy_simd, dot_product_simd, scale_simd, sum_of_squares_simd};

/// Compute y = a*x + b*y using SIMD acceleration where available.
#[inline]
pub fn axpy(a: f64, x: &[f64], b: f64, y: &mut [f64]) {
    debug_assert_eq!(x.len(), y.len(), "Vector dimension mismatch");
    axpy_simd(a, x, b, y);
}

/// Compute dot product using SIMD acceleration where available.
#[inline]
pub fn dot(x: &[f64], y: &[f64]) -> f64 {
    debug_assert_eq!(x.len(), y.len(), "Vector dimension mismatch");
    dot_product_simd(x, y)
}

/// Scale vector using SIMD acceleration where available.
#[inline]
pub fn scale(a: f64, x: &mut [f64]) {
    scale_simd(a, x);
}

/// Copy vector efficiently.
#[inline]
pub fn copy(x: &[f64], y: &mut [f64]) {
    debug_assert_eq!(x.len(), y.len(), "Vector dimension mismatch");
    y.copy_from_slice(x);
}

/// Compute sum of squares using SIMD acceleration where available.
#[inline]
pub fn sum_of_squares(x: &[f64]) -> f64 {
    sum_of_squares_simd(x)
}

/// SIMD-optimized matrix-vector multiply: y = alpha * A * x + beta * y.
///
/// Uses cache-friendly blocking and SIMD for inner products.
#[inline]
pub fn gemv(alpha: f64, a: &[f64], x: &[f64], beta: f64, y: &mut [f64], n: usize) {
    debug_assert_eq!(a.len(), n.saturating_mul(n), "Matrix size mismatch");
    debug_assert_eq!(x.len(), n, "Input vector size mismatch");
    debug_assert_eq!(y.len(), n, "Output vector size mismatch");

    // Scale y by beta first
    #[allow(clippy::float_cmp)]
    if beta == 0.0 {
        y.fill(0.0);
    } else if beta != 1.0 {
        scale(beta, y);
    }

    // Add alpha * A * x using SIMD dot products
    for i in 0..n {
        let row_start = i.saturating_mul(n);
        let row_end = row_start.saturating_add(n);

        if let Some(row) = a.get(row_start..row_end) {
            // Use SIMD dot product for row-vector multiplication
            let sum = dot_product_simd(row, x);

            if let Some(yi) = y.get_mut(i) {
                *yi = alpha.mul_add(sum, *yi);
            }
        }
    }
}

/// SIMD-optimized triangular solve.
#[inline]
pub fn solve_triangular(l: &[f64], b: &[f64], x: &mut [f64], n: usize, lower: bool) {
    debug_assert_eq!(l.len(), n.saturating_mul(n), "Matrix size mismatch");
    debug_assert_eq!(b.len(), n, "RHS size mismatch");
    debug_assert_eq!(x.len(), n, "Solution size mismatch");

    if lower {
        // Forward substitution with SIMD dot products
        for i in 0..n {
            let row_start = i.saturating_mul(n);

            // Compute b[i] - L[i,0:i-1] * x[0:i-1] using SIMD
            let mut sum = b.get(i).copied().unwrap_or(0.0);

            if i > 0 {
                let row_slice = &l[row_start..row_start.saturating_add(i)];
                let x_slice = &x[..i];
                sum -= dot_product_simd(row_slice, x_slice);
            }

            let diag_idx = row_start.saturating_add(i);
            if let (Some(&lii), Some(xi)) = (l.get(diag_idx), x.get_mut(i)) {
                *xi = sum / lii;
            }
        }
    } else {
        // Backward substitution with SIMD dot products
        for i in (0..n).rev() {
            let mut sum = b.get(i).copied().unwrap_or(0.0);

            if i < n - 1 {
                // Compute sum of L^T[i,i+1:n] * x[i+1:n]
                let mut dot_sum = 0.0;
                for j in i.saturating_add(1)..n {
                    let idx = j.saturating_mul(n).saturating_add(i);
                    if let (Some(&lji), Some(&xj)) = (l.get(idx), x.get(j)) {
                        dot_sum += lji * xj;
                    }
                }
                sum -= dot_sum;
            }

            let diag_idx = i.saturating_mul(n).saturating_add(i);
            if let (Some(&lii), Some(xi)) = (l.get(diag_idx), x.get_mut(i)) {
                *xi = sum / lii;
            }
        }
    }
}

/// SIMD-optimized outer product update: C = C + a * x * x'.
#[inline]
pub fn outer_product_update(c: &mut [f64], x: &[f64], a: f64, n: usize) {
    debug_assert_eq!(c.len(), n.saturating_mul(n), "Matrix size mismatch");
    debug_assert_eq!(x.len(), n, "Vector size mismatch");

    // Use SIMD for scaling and addition
    for i in 0..n {
        if let Some(&xi) = x.get(i) {
            let xi_scaled = a * xi;
            let row_start = i.saturating_mul(n);

            // Update row i with SIMD operations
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

/// Add regularization to diagonal.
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

/// SIMD-optimized lower triangular matrix-vector multiply.
#[inline]
pub fn trmv_lower(l: &[f64], x: &[f64], y: &mut [f64], n: usize) {
    debug_assert_eq!(l.len(), n.saturating_mul(n), "Matrix size mismatch");
    debug_assert_eq!(x.len(), n, "Input vector size mismatch");
    debug_assert_eq!(y.len(), n, "Output vector size mismatch");

    y.fill(0.0);

    for i in 0..n {
        let row_start = i.saturating_mul(n);

        // Compute dot product of row i with x[0:i] using SIMD
        let row_slice = &l[row_start..row_start.saturating_add(i + 1)];
        let x_slice = &x[..=i];
        let sum = dot_product_simd(row_slice, x_slice);

        if let Some(yi) = y.get_mut(i) {
            *yi = sum;
        }
    }
}

#[cfg(test)]
mod tests {
    #[allow(unused_imports)] // Might be unused when included in benchmarks
    use super::*;

    #[test]
    fn test_simd_axpy() {
        let x = vec![1.0, 2.0, 3.0, 4.0];
        let mut y = vec![5.0, 6.0, 7.0, 8.0];

        axpy(2.0, &x, 3.0, &mut y);

        // y = 2*x + 3*y
        assert!((y[0] - 2.0f64.mul_add(1.0, 3.0 * 5.0)).abs() < 1e-10);
        assert!((y[1] - 2.0f64.mul_add(2.0, 3.0 * 6.0)).abs() < 1e-10);
        assert!((y[2] - 2.0f64.mul_add(3.0, 3.0 * 7.0)).abs() < 1e-10);
        assert!((y[3] - 2.0f64.mul_add(4.0, 3.0 * 8.0)).abs() < 1e-10);
    }

    #[test]
    fn test_simd_dot() {
        let x = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let y = vec![2.0, 3.0, 4.0, 5.0, 6.0];

        let result = dot(&x, &y);
        let expected = 5.0f64.mul_add(
            6.0,
            4.0f64.mul_add(5.0, 3.0f64.mul_add(4.0, 1.0f64.mul_add(2.0, 2.0 * 3.0))),
        );

        assert!((result - expected).abs() < 1e-10);
    }

    #[test]
    fn test_simd_gemv() {
        let n = 3;
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let x = vec![1.0, 2.0, 3.0];
        let mut y = vec![0.0; 3];

        gemv(1.0, &a, &x, 0.0, &mut y, n);

        // Expected: A * x
        let expected = [
            3.0f64.mul_add(3.0, 1.0f64.mul_add(1.0, 2.0 * 2.0)), // 14
            6.0f64.mul_add(3.0, 4.0f64.mul_add(1.0, 5.0 * 2.0)), // 32
            9.0f64.mul_add(3.0, 7.0f64.mul_add(1.0, 8.0 * 2.0)), // 50
        ];

        for (yi, ei) in y.iter().zip(expected.iter()) {
            assert!((yi - ei).abs() < 1e-10);
        }
    }
}
