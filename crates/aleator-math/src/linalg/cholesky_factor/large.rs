//! Large Cholesky factor implementation (>32 dimensions).
//!
//! Uses full storage and heap allocation for larger matrices.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::needless_range_loop)] // Matrix operations need explicit indices
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use crate::linalg::cholesky::{cholesky_rank1_downdate, cholesky_rank1_update};
use crate::linalg::error::LinalgError;

/// Large Cholesky factor using full matrix storage.
///
/// Stores the full n×n matrix but only uses the lower triangle.
/// Upper triangle is zeroed for clarity but could be used for workspace.
///
/// # Why Full Storage for Large Matrices?
///
/// - Simpler indexing (no packed formula)
/// - Better for blocked algorithms
/// - Easier SIMD vectorization
#[derive(Clone, Debug)]
pub struct LargeCholeskyFactor {
    /// Full matrix storage (row-major)
    data: Box<[f64]>,
    /// Matrix dimension
    dim: usize,
}

impl LargeCholeskyFactor {
    /// Create identity factor.
    pub fn identity(dim: usize) -> Self {
        let mut data = vec![0.0; dim * dim].into_boxed_slice();
        for i in 0..dim {
            data[i * dim + i] = 1.0;
        }

        Self { data, dim }
    }

    /// Create scaled identity factor.
    pub fn scaled_identity(dim: usize, scale: f64) -> Self {
        let mut data = vec![0.0; dim * dim].into_boxed_slice();
        for i in 0..dim {
            data[i * dim + i] = scale;
        }

        Self { data, dim }
    }

    /// Get dimension.
    #[inline]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Apply L * v, storing result in output.
    pub fn apply(&self, v: &[f64], output: &mut [f64]) -> Result<(), LinalgError> {
        debug_assert_eq!(v.len(), self.dim);
        debug_assert!(output.len() >= self.dim);

        // L * v where L is lower triangular
        // output[i] = Σ_{j≤i} L[i,j] * v[j]
        for i in 0..self.dim {
            let mut sum = 0.0;
            let row_start = i * self.dim;

            // Process in chunks for better vectorization
            for j in 0..=i {
                sum += self.data[row_start + j] * v[j];
            }
            output[i] = sum;
        }

        Ok(())
    }

    /// Apply L * v in-place.
    pub fn apply_inplace(&self, v: &mut [f64]) -> Result<(), LinalgError> {
        debug_assert_eq!(v.len(), self.dim);

        // Process from bottom to top to avoid overwriting
        let mut result = vec![0.0; self.dim];
        self.apply(v, &mut result)?;
        v[..self.dim].copy_from_slice(&result);

        Ok(())
    }

    /// Rank-1 update using Givens rotations.
    pub fn rank1_update(&mut self, v: &[f64], alpha: f64, workspace: &mut [f64]) -> Result<(), LinalgError> {
        debug_assert_eq!(v.len(), self.dim);
        debug_assert!(workspace.len() >= self.dim);

        cholesky_rank1_update(&mut self.data, v, alpha, workspace, self.dim)
    }

    /// Rank-1 downdate using hyperbolic rotations.
    pub fn rank1_downdate(&mut self, v: &[f64], alpha: f64, workspace: &mut [f64]) -> Result<(), LinalgError> {
        debug_assert_eq!(v.len(), self.dim);
        debug_assert!(workspace.len() >= self.dim);

        cholesky_rank1_downdate(&mut self.data, v, alpha, workspace, self.dim)
    }

    /// Get diagonal elements.
    pub fn diagonal(&self) -> Vec<f64> {
        let mut diag = Vec::with_capacity(self.dim);
        for i in 0..self.dim {
            diag.push(self.data[i * self.dim + i]);
        }
        diag
    }

    /// Compute log determinant of covariance: 2 * Σ `log(L_ii)`.
    pub fn log_determinant(&self) -> f64 {
        let mut sum = 0.0;
        for i in 0..self.dim {
            let l_ii = self.data[i * self.dim + i];
            if l_ii > 0.0 {
                sum += l_ii.ln();
            } else {
                return f64::NEG_INFINITY;
            }
        }
        2.0 * sum
    }

    /// Scale by constant.
    pub fn scale(&mut self, c: f64) {
        // Only scale lower triangle
        for i in 0..self.dim {
            let row_start = i * self.dim;
            for j in 0..=i {
                self.data[row_start + j] *= c;
            }
        }
    }

    /// Check validity (positive diagonal).
    pub fn is_valid(&self) -> bool {
        for i in 0..self.dim {
            let l_ii = self.data[i * self.dim + i];
            if !l_ii.is_finite() || l_ii <= 0.0 {
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_large_identity_apply() {
        let factor = LargeCholeskyFactor::identity(50);
        let mut v = vec![0.0; 50];
        v[0] = 1.0;
        v[49] = 2.0;

        let mut result = vec![0.0; 50];
        factor.apply(&v, &mut result).unwrap();

        assert_relative_eq!(result[0], 1.0);
        assert_relative_eq!(result[49], 2.0);
    }

    #[test]
    fn test_large_rank1_update() {
        let mut factor = LargeCholeskyFactor::identity(50);
        let mut v = vec![0.0; 50];
        v[0] = 1.0;

        let mut workspace = vec![0.0; 50];

        factor.rank1_update(&v, 0.5, &mut workspace).unwrap();

        let diag = factor.diagonal();
        assert_relative_eq!(diag[0], 1.5_f64.sqrt(), epsilon = 1e-10);
        assert_relative_eq!(diag[1], 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_large_scale() {
        let mut factor = LargeCholeskyFactor::identity(50);
        factor.scale(3.0);

        let diag = factor.diagonal();
        for &d in &diag {
            assert_relative_eq!(d, 3.0);
        }
    }
}
