//! Small Cholesky factor implementation (≤32 dimensions).
//!
//! Uses packed storage and stack allocation for cache efficiency.

// Matrix operations require explicit indices for packed storage access
#![allow(clippy::needless_range_loop)]

use crate::linalg::cholesky::{cholesky_rank1_downdate_packed, cholesky_rank1_update_packed};
use crate::linalg::error::LinalgError;

/// Small Cholesky factor using packed lower triangular storage.
///
/// For a matrix of dimension n, stores n*(n+1)/2 elements in row-major order:
/// L[0,0], L[1,0], L[1,1], L[2,0], L[2,1], L[2,2], ...
///
/// # Memory Layout
///
/// Maximum size for n=32: 32*33/2 = 528 elements = 4.2KB
/// This fits comfortably in L1 cache (typically 32KB).
#[derive(Clone, Debug)]
pub struct SmallCholeskyFactor {
    /// Packed lower triangular storage
    data: [f64; 528], // 32*(32+1)/2 = 528
    /// Actual dimension (≤ 32)
    dim: usize,
}

impl SmallCholeskyFactor {
    /// Get packed index for element (i, j) where i >= j.
    #[inline]
    fn packed_index(i: usize, j: usize) -> usize {
        debug_assert!(i >= j, "Invalid packed index: i={i}, j={j}");
        (i * (i + 1)) / 2 + j
    }

    /// Create identity factor.
    pub fn identity(dim: usize) -> Self {
        debug_assert!(dim <= 32, "SmallCholeskyFactor dimension must be ≤ 32");

        let mut data = [0.0; 528];
        for i in 0..dim {
            let idx = Self::packed_index(i, i);
            data[idx] = 1.0;
        }

        Self { data, dim }
    }

    /// Create scaled identity factor.
    pub fn scaled_identity(dim: usize, scale: f64) -> Self {
        debug_assert!(dim <= 32, "SmallCholeskyFactor dimension must be ≤ 32");

        let mut data = [0.0; 528];
        for i in 0..dim {
            let idx = Self::packed_index(i, i);
            data[idx] = scale;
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
            for j in 0..=i {
                let idx = Self::packed_index(i, j);
                sum += self.data[idx] * v[j];
            }
            output[i] = sum;
        }

        Ok(())
    }

    /// Apply L * v in-place.
    pub fn apply_inplace(&self, v: &mut [f64]) -> Result<(), LinalgError> {
        debug_assert_eq!(v.len(), self.dim);

        // Process from bottom to top to avoid overwriting needed values
        let mut result = vec![0.0; self.dim];
        self.apply(v, &mut result)?;
        v[..self.dim].copy_from_slice(&result);

        Ok(())
    }

    /// Rank-1 update using Givens rotations.
    pub fn rank1_update(&mut self, v: &[f64], alpha: f64, workspace: &mut [f64]) -> Result<(), LinalgError> {
        debug_assert_eq!(v.len(), self.dim);
        debug_assert!(workspace.len() >= self.dim);

        let n = self.dim;
        let packed_size = n * (n + 1) / 2;

        cholesky_rank1_update_packed(&mut self.data[..packed_size], v, alpha, workspace, n)
    }

    /// Rank-1 downdate using hyperbolic rotations.
    pub fn rank1_downdate(&mut self, v: &[f64], alpha: f64, workspace: &mut [f64]) -> Result<(), LinalgError> {
        debug_assert_eq!(v.len(), self.dim);
        debug_assert!(workspace.len() >= self.dim);

        let n = self.dim;
        let packed_size = n * (n + 1) / 2;

        cholesky_rank1_downdate_packed(&mut self.data[..packed_size], v, alpha, workspace, n)
    }

    /// Get diagonal elements.
    pub fn diagonal(&self) -> Vec<f64> {
        let mut diag = Vec::with_capacity(self.dim);
        for i in 0..self.dim {
            let idx = Self::packed_index(i, i);
            diag.push(self.data[idx]);
        }
        diag
    }

    /// Compute log determinant of covariance: 2 * Σ `log(L_ii)`.
    pub fn log_determinant(&self) -> f64 {
        let mut sum = 0.0;
        for i in 0..self.dim {
            let idx = Self::packed_index(i, i);
            let l_ii = self.data[idx];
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
        let packed_size = self.dim * (self.dim + 1) / 2;
        for i in 0..packed_size {
            self.data[i] *= c;
        }
    }

    /// Check validity (positive diagonal).
    pub fn is_valid(&self) -> bool {
        for i in 0..self.dim {
            let idx = Self::packed_index(i, i);
            let l_ii = self.data[idx];
            if !l_ii.is_finite() || l_ii <= 0.0 {
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::arithmetic_side_effects)]
    #![allow(clippy::expect_used)]
    #![allow(clippy::indexing_slicing)]
    #![allow(clippy::panic)]
    #![allow(clippy::unwrap_used)]

    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_packed_indexing() {
        // Test the packed index formula
        assert_eq!(SmallCholeskyFactor::packed_index(0, 0), 0);
        assert_eq!(SmallCholeskyFactor::packed_index(1, 0), 1);
        assert_eq!(SmallCholeskyFactor::packed_index(1, 1), 2);
        assert_eq!(SmallCholeskyFactor::packed_index(2, 0), 3);
        assert_eq!(SmallCholeskyFactor::packed_index(2, 1), 4);
        assert_eq!(SmallCholeskyFactor::packed_index(2, 2), 5);
    }

    #[test]
    fn test_identity_apply() {
        let factor = SmallCholeskyFactor::identity(3);
        let v = vec![1.0, 2.0, 3.0];
        let mut result = vec![0.0; 3];

        factor.apply(&v, &mut result).unwrap();

        // Identity matrix: L * v = v
        assert_relative_eq!(result[0], 1.0);
        assert_relative_eq!(result[1], 2.0);
        assert_relative_eq!(result[2], 3.0);
    }

    #[test]
    fn test_scaled_apply() {
        let factor = SmallCholeskyFactor::scaled_identity(3, 2.0);
        let v = vec![1.0, 2.0, 3.0];
        let mut result = vec![0.0; 3];

        factor.apply(&v, &mut result).unwrap();

        // 2*I matrix: L * v = 2*v
        assert_relative_eq!(result[0], 2.0);
        assert_relative_eq!(result[1], 4.0);
        assert_relative_eq!(result[2], 6.0);
    }

    #[test]
    fn test_rank1_update() {
        let mut factor = SmallCholeskyFactor::identity(3);
        let v = vec![1.0, 0.0, 0.0];
        let mut workspace = vec![0.0; 3];

        // Update: L' where L'(L')^T = I + 0.5 * v*v^T
        factor.rank1_update(&v, 0.5, &mut workspace).unwrap();

        // After update, (0,0) element should be sqrt(1.5)
        let diag = factor.diagonal();
        assert_relative_eq!(diag[0], 1.5_f64.sqrt(), epsilon = 1e-10);
        assert_relative_eq!(diag[1], 1.0, epsilon = 1e-10);
        assert_relative_eq!(diag[2], 1.0, epsilon = 1e-10);
    }
}
