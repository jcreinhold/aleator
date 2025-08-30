//! Small covariance matrix implementation with stack allocation.
//!
//! This module provides efficient storage for small symmetric positive definite
//! matrices (≤ 32x32) using stack allocation and packed lower triangular format.

use crate::linalg::cholesky::cholesky_decompose_packed;
use crate::linalg::error::LinalgError;
use tracing::{instrument, trace};

/// Get packed index for lower triangular storage.
///
/// For element (i,j) with i >= j, computes index i*(i+1)/2 + j safely.
#[inline]
pub fn packed_index(i: usize, j: usize) -> usize {
    debug_assert!(i >= j, "Invalid packed index: i={i}, j={j}");
    // Safe: i*(i+1)/2 + j where i >= j >= 0
    // Using bitshift for division by 2 (more efficient, no panic)
    (i.saturating_mul(i.saturating_add(1)) >> 1).saturating_add(j)
}

/// Small covariance matrix with stack allocation.
///
/// ## Memory-Efficient Design
///
/// We only store the lower triangle of the symmetric covariance matrix,
/// reducing memory usage by ~50%. For a 32x32 matrix:
/// - Full storage: 1024 elements = 8KB
/// - Lower triangle: 528 elements (n*(n+1)/2) = 4.2KB
/// - Both data + cholesky: 1056 elements = 8.4KB
///
/// ## Cache Locality Analysis
///
/// **Excellent cache behavior**:
/// - 8.4KB fits entirely in L1 cache (32KB typical)
/// - Packed row-major storage provides spatial locality
/// - Sequential access patterns in Cholesky decomposition
/// - Stack allocation keeps data "hot" vs heap fragmentation
/// - ~66 cache lines (64-byte lines) with high utilization
///
/// **Algorithm-specific benefits**:
/// - Cholesky naturally accesses lower triangle → zero cache misses on upper triangle
/// - Matrix-vector multiply: sequential row access → perfect prefetching
/// - Outer product updates: (i,j) access with i≥j → optimal for symmetric operations
#[repr(C)]
#[derive(Clone)]
pub struct SmallCovariance {
    /// Lower triangle of covariance matrix in packed format
    /// For symmetric matrix C, we store: C\[0,0\], C\[1,0\], C\[1,1\], C\[2,0\], C\[2,1\], C\[2,2\], ...
    /// Index (i,j) with i >= j maps to: i*(i+1)/2 + j
    pub data: [f64; 528], // 32*(32+1)/2 = 528
    /// Cholesky lower triangular factor (computed in-place from data)
    pub cholesky_l: [f64; 528], // 32*(32+1)/2 = 528
    /// Whether Cholesky decomposition is current
    pub(crate) cholesky_valid: bool,
    /// Regularization parameter
    pub(crate) epsilon: f64,
    /// Actual dimension (≤ 32)
    pub(crate) dim: usize,
}

impl SmallCovariance {
    /// Create identity covariance matrix.
    ///
    /// Why identity? Safe default, represents independent parameters.
    pub fn identity(dim: usize, epsilon: f64) -> Self {
        debug_assert!(dim <= 32, "SmallCovariance dimension must be ≤ 32");

        let mut data = [0.0; 528];
        let mut cholesky_l = [0.0; 528];

        // Set diagonal to 1 in packed format
        // Diagonal element i is at index i*(i+1)/2 + i = i*(i+3)/2
        for i in 0..dim {
            let idx = packed_index(i, i);
            if let Some(elem) = data.get_mut(idx) {
                *elem = 1.0;
            }
            if let Some(elem) = cholesky_l.get_mut(idx) {
                *elem = 1.0; // Cholesky of identity is identity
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

    /// Update covariance with outer product: C = C + a * x * x'.
    ///
    /// Why outer product? Core of Welford's algorithm for online updates.
    pub fn update(&mut self, x: &[f64], a: f64) {
        debug_assert_eq!(x.len(), self.dim, "Vector dimension mismatch");

        // Update only lower triangle in packed format
        for i in 0..self.dim {
            if let Some(&xi) = x.get(i) {
                let xi_scaled = a * xi;
                for j in 0..=i {
                    if let Some(&xj) = x.get(j) {
                        let idx = packed_index(i, j);
                        if let Some(elem) = self.data.get_mut(idx) {
                            *elem += xi_scaled * xj;
                        }
                    }
                }
            }
        }

        self.cholesky_valid = false;
    }

    /// Get Cholesky factor, computing if needed.
    ///
    /// Why return error? Decomposition can fail for near-singular matrices.
    ///
    /// # Errors
    ///
    /// Returns `LinalgError::DecompositionFailed` if the Cholesky decomposition fails
    /// (typically indicates the matrix is not positive definite).
    #[instrument(level = "trace", skip(self))]
    pub fn cholesky_factor(&mut self) -> Result<&[f64], LinalgError> {
        if !self.cholesky_valid {
            trace!("Recomputing Cholesky decomposition");

            let elements_needed = self.dim.saturating_mul(self.dim.saturating_add(1)) >> 1;

            // Copy only the valid portion of data to cholesky_l and add regularization
            // Use safe bounds checking instead of direct slicing
            if let (Some(dest), Some(src)) = (
                self.cholesky_l.get_mut(..elements_needed),
                self.data.get(..elements_needed),
            ) {
                dest.copy_from_slice(src);
            } else {
                return Err(LinalgError::DecompositionFailed(
                    "Invalid matrix dimensions for packed storage",
                ));
            }

            // Add regularization to diagonal elements
            for i in 0..self.dim {
                let idx = packed_index(i, i);
                if let Some(elem) = self.cholesky_l.get_mut(idx) {
                    *elem += self.epsilon;
                }
            }

            // Compute Cholesky decomposition in packed format
            // Use safe bounds checking instead of direct slicing
            if let Some(cholesky_slice) = self.cholesky_l.get_mut(..elements_needed) {
                if !cholesky_decompose_packed(cholesky_slice, self.dim) {
                    return Err(LinalgError::DecompositionFailed("Cholesky decomposition failed"));
                }
            } else {
                return Err(LinalgError::DecompositionFailed(
                    "Invalid matrix dimensions for Cholesky decomposition",
                ));
            }

            self.cholesky_valid = true;
        }

        let elements_needed = self.dim.saturating_mul(self.dim.saturating_add(1)) >> 1;
        // Use safe bounds checking instead of direct slicing
        self.cholesky_l
            .get(..elements_needed)
            .ok_or(LinalgError::DecompositionFailed(
                "Invalid matrix dimensions for result slice",
            ))
    }
}
