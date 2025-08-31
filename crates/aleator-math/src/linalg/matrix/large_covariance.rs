//! Large covariance matrix implementation with heap allocation.
//!
//! This module provides storage for large symmetric positive definite matrices
//! (> 32x32) using heap allocation and full matrix format.

use crate::linalg::cholesky::cholesky_decompose_regularized;
use crate::linalg::error::LinalgError;
use tracing::{instrument, trace};

/// Large covariance matrix with heap allocation.
///
/// For dimensions > 16, we use traditional full matrix storage
/// since the relative memory savings of packed format decrease
/// and the indexing overhead increases.
#[derive(Clone)]
pub struct LargeCovariance {
    /// Matrix data in row-major order
    pub data: Box<[f64]>,
    /// Cholesky lower triangular factor
    pub cholesky_l: Box<[f64]>,
    /// Whether Cholesky decomposition is current
    pub(crate) cholesky_valid: bool,
    /// Regularization parameter
    pub(crate) epsilon: f64,
    /// Matrix dimension
    pub(crate) dim: usize,
}

impl LargeCovariance {
    /// Create identity covariance matrix.
    pub fn identity(dim: usize, epsilon: f64) -> Self {
        let size = dim.saturating_mul(dim);
        let mut data = vec![0.0; size].into_boxed_slice();
        let mut cholesky_l = vec![0.0; size].into_boxed_slice();

        // Set diagonal to 1
        for i in 0..dim {
            let idx = i.saturating_mul(dim).saturating_add(i);
            if let Some(elem) = data.get_mut(idx) {
                *elem = 1.0;
            }
            if let Some(elem) = cholesky_l.get_mut(idx) {
                *elem = 1.0;
            }
        }

        Self {
            data,
            cholesky_l,
            cholesky_valid: true,
            epsilon,
            dim,
        }
    }

    /// Get dimension.
    #[inline]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Update covariance with outer product.
    pub fn update(&mut self, x: &[f64], a: f64) {
        debug_assert_eq!(x.len(), self.dim, "Vector dimension mismatch");

        // Implement outer product update inline: C += a * x * x^T
        for (i, &xi) in x.iter().enumerate().take(self.dim) {
            let xi_scaled = a * xi;
            let row_start = i * self.dim;

            for (j, &xj) in x.iter().enumerate().take(i + 1) {
                let update = xi_scaled * xj;
                let idx = row_start + j;
                self.data[idx] += update;

                // Mirror to upper triangle
                if i != j {
                    let idx_transpose = j * self.dim + i;
                    self.data[idx_transpose] += update;
                }
            }
        }

        self.cholesky_valid = false;
    }

    /// Get Cholesky factor, computing if needed.
    ///
    /// # Errors
    ///
    /// Returns `LinalgError::DecompositionFailed` if the Cholesky decomposition fails
    /// (typically indicates the matrix is not positive definite).
    #[instrument(level = "trace", skip(self))]
    pub fn cholesky_factor(&mut self) -> Result<&[f64], LinalgError> {
        if !self.cholesky_valid {
            trace!("Recomputing Cholesky decomposition");

            // Copy data and add regularization
            let mut temp = self.data.to_vec();
            // Add regularization to diagonal
            for i in 0..self.dim {
                let idx = i * self.dim + i;
                temp[idx] += self.epsilon;
            }

            // Compute decomposition
            if cholesky_decompose_regularized(&temp, &mut self.cholesky_l, self.dim, self.epsilon).is_none() {
                return Err(LinalgError::DecompositionFailed("Cholesky decomposition failed"));
            }

            self.cholesky_valid = true;
        }

        Ok(&self.cholesky_l)
    }
}
