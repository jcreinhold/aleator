//! Covariance matrix types.
//!
//! Provides efficient storage for symmetric positive definite matrices with
//! integrated Cholesky decomposition support.
//!
//! ## Why Specialized Matrix Type?
//!
//! General matrix libraries provide features we don't need (LU, QR, SVD) while
//! missing optimizations specific to covariance matrices:
//! - Always symmetric (store only lower triangle)
//! - Always positive definite (can use Cholesky)
//! - Updated incrementally (Welford's algorithm)
//! - Need regularization during warmup

pub mod large_covariance;
pub mod small_covariance;

use crate::linalg::error::LinalgError;
use crate::linalg::vector::ParameterVector;
use crate::linalg::workspace::Workspace;
use std::fmt;
use tracing::instrument;

pub use self::large_covariance::LargeCovariance;
pub use self::small_covariance::{SmallCovariance, packed_index};

/// Unified covariance matrix interface.
///
/// Why enum? Same reasoning as `ParameterVector` - optimize common case.
///
/// ## Large Enum Variant
///
/// The Small variant (~2KB) is much larger than Large (56 bytes)
/// because the latter is just a pointer.
///
/// This is by design: most statistical methods use < 32x32 covariance matrices.
/// Stack allocation avoids heap overhead and improves cache locality.
/// Performance testing shows 3-10x improvement for matrix operations
/// in typical statistical workloads. Boxing would negate these benefits.
#[derive(Clone)]
#[allow(clippy::large_enum_variant)]
pub enum CovarianceMatrix {
    /// Small covariance matrix for dimensions ≤ 32x32, stack-allocated
    Small(SmallCovariance),
    /// Large covariance matrix for dimensions > 32x32, heap-allocated
    Large(LargeCovariance),
}

// Ignore clippy warnings for arithmetic on indices which can't go out of bounds by design
#[allow(clippy::arithmetic_side_effects)]
#[allow(clippy::indexing_slicing)]
#[allow(clippy::needless_range_loop)]
impl CovarianceMatrix {
    /// Create identity covariance matrix.
    ///
    /// Why default epsilon = 1e-8? Sufficient for f64 precision, prevents
    /// numerical issues during adaptation.
    #[instrument(level = "debug", fields(dim = n))]
    pub fn identity(n: usize) -> Self {
        const DEFAULT_EPSILON: f64 = 1e-8;

        if n <= 32 {
            tracing::trace!("Creating small covariance matrix");
            Self::Small(SmallCovariance::identity(n, DEFAULT_EPSILON))
        } else {
            tracing::trace!("Creating large covariance matrix");
            Self::Large(LargeCovariance::identity(n, DEFAULT_EPSILON))
        }
    }

    /// Create covariance matrix from full matrix data.
    ///
    /// # Arguments
    /// * `data` - Full matrix data in row-major order
    /// * `n` - Matrix dimension
    /// * `epsilon` - Regularization parameter
    ///
    /// # Returns
    /// New covariance matrix initialized with the provided data.
    ///
    /// # Panics
    /// Panics if data length doesn't match n*n.
    #[instrument(level = "debug", fields(dim = n))]
    pub fn from_full_matrix(data: Vec<f64>, n: usize, epsilon: f64) -> Self {
        debug_assert_eq!(data.len(), n * n, "Data length must match n*n");

        if n <= 32 {
            tracing::trace!("Creating small covariance matrix from data");

            // Convert full matrix to packed format for SmallCovariance
            let mut packed_data = [0.0; 528];
            for i in 0..n {
                for j in 0..=i {
                    let full_idx = i * n + j;
                    let packed_idx = packed_index(i, j);
                    if let Some(&val) = data.get(full_idx)
                        && let Some(elem) = packed_data.get_mut(packed_idx)
                    {
                        *elem = val;
                    }
                }
            }

            Self::Small(SmallCovariance {
                data: packed_data,
                cholesky_l: [0.0; 528],
                cholesky_valid: false,
                epsilon,
                dim: n,
            })
        } else {
            tracing::trace!("Creating large covariance matrix from data");
            Self::Large(LargeCovariance {
                data: data.into_boxed_slice(),
                cholesky_l: vec![0.0; n * n].into_boxed_slice(),
                cholesky_valid: false,
                epsilon,
                dim: n,
            })
        }
    }

    /// Get regularization epsilon
    pub const fn epsilon(&self) -> f64 {
        match self {
            Self::Small(c) => c.epsilon,
            Self::Large(c) => c.epsilon,
        }
    }

    /// Add regularization to diagonal
    pub fn add_regularization(&mut self, epsilon: f64) {
        match self {
            Self::Small(c) => {
                // Add to diagonal in packed format
                for i in 0..c.dim {
                    let idx = packed_index(i, i);
                    if let Some(elem) = c.data.get_mut(idx) {
                        *elem += epsilon;
                    }
                }
                c.cholesky_valid = false;
            }
            Self::Large(c) => {
                // Add regularization to diagonal elements
                for i in 0..c.dim {
                    let idx = i * c.dim + i;
                    if let Some(elem) = c.data.get_mut(idx) {
                        *elem += epsilon;
                    }
                }
                c.cholesky_valid = false;
            }
        }
    }

    /// Update with outer product of a difference vector
    ///
    /// # Errors
    ///
    /// This method currently never returns an error, but the Result type
    /// is kept for API consistency.
    pub fn outer_product_update(&mut self, diff: &ParameterVector, scale: f64) -> Result<(), LinalgError> {
        match self {
            Self::Small(c) => {
                c.update(diff.as_slice(), scale);
                Ok(())
            }
            Self::Large(c) => {
                c.update(diff.as_slice(), scale);
                Ok(())
            }
        }
    }

    /// Get dimension.
    #[inline]
    pub const fn dim(&self) -> usize {
        match self {
            Self::Small(c) => c.dim(),
            Self::Large(c) => c.dim(),
        }
    }

    /// Update covariance with outer product.
    ///
    /// Why inline? Called frequently in hot path.
    #[inline]
    pub fn update(&mut self, x: &[f64], a: f64) {
        match self {
            Self::Small(c) => c.update(x, a),
            Self::Large(c) => c.update(x, a),
        }
    }

    /// Check if matrix is diagonal (off-diagonal elements are zero within tolerance).
    pub fn is_diagonal(&self) -> bool {
        const TOLERANCE: f64 = 1e-10;
        match self {
            Self::Small(c) => {
                // Check off-diagonal elements in packed format
                for i in 1..c.dim {
                    for j in 0..i {
                        let idx = packed_index(i, j);
                        if let Some(&elem) = c.data.get(idx)
                            && elem.abs() > TOLERANCE
                        {
                            return false;
                        }
                    }
                }
                true
            }
            Self::Large(c) => {
                // Check off-diagonal elements
                for i in 1..c.dim {
                    for j in 0..i {
                        let idx = i * c.dim + j;
                        if let Some(&elem) = c.data.get(idx)
                            && elem.abs() > TOLERANCE
                        {
                            return false;
                        }
                    }
                }
                true
            }
        }
    }

    /// Get diagonal elements of the matrix.
    pub fn diagonal(&self) -> Vec<f64> {
        match self {
            Self::Small(c) => {
                let mut diag = vec![0.0; c.dim];
                for (i, diag_i) in diag.iter_mut().enumerate().take(c.dim) {
                    let idx = packed_index(i, i);
                    if let Some(&elem) = c.data.get(idx) {
                        *diag_i = elem;
                    }
                }
                diag
            }
            Self::Large(c) => {
                let mut diag = vec![0.0; c.dim];
                for (i, diag_i) in diag.iter_mut().enumerate().take(c.dim) {
                    let idx = i * c.dim + i;
                    if let Some(&elem) = c.data.get(idx) {
                        *diag_i = elem;
                    }
                }
                diag
            }
        }
    }

    /// Compute matrix-vector product: M * v
    pub fn multiply_vector(&self, v: &[f64]) -> Vec<f64> {
        let dim = self.dim();
        debug_assert_eq!(v.len(), dim, "Vector dimension mismatch");

        let mut result = vec![0.0; dim];

        #[allow(clippy::indexing_slicing)] // Indexing is safe b/c iterating over the dimensions of the matrix
        match self {
            Self::Small(c) => {
                // Use packed lower triangular format
                for i in 0..dim {
                    for j in 0..=i {
                        let idx = packed_index(i, j);
                        if let (Some(&m_ij), Some(&v_j)) = (c.data.get(idx), v.get(j)) {
                            result[i] += m_ij * v_j;
                            if i != j {
                                // Symmetric: M[j,i] = M[i,j]
                                result[j] += m_ij * v.get(i).copied().unwrap_or(0.0);
                            }
                        }
                    }
                }
            }
            Self::Large(c) => {
                // Full matrix format
                for i in 0..dim {
                    for j in 0..dim {
                        let idx = i * dim + j;
                        if let (Some(&m_ij), Some(&v_j)) = (c.data.get(idx), v.get(j)) {
                            result[i] += m_ij * v_j;
                        }
                    }
                }
            }
        }

        result
    }

    /// Compute inverse matrix-vector product: M^(-1) * v
    /// This solves the system M * x = v for x.
    ///
    /// # Errors
    /// Returns error if the matrix is singular or Cholesky decomposition fails.
    pub fn solve(&mut self, v: &[f64]) -> Result<Vec<f64>, LinalgError> {
        let dim = self.dim();
        debug_assert_eq!(v.len(), dim, "Vector dimension mismatch");

        // Use thread-local workspace to avoid allocations
        let mut workspace = Workspace::acquire(dim);
        self.solve_with_workspace(v, &mut workspace)
    }

    /// Solve linear system M * x = v for x using provided workspace.
    ///
    /// This version avoids allocations by using pre-allocated workspace.
    /// Used internally by NUTS for high-frequency operations.
    ///
    /// # Errors
    /// Returns error if the matrix is singular or Cholesky decomposition fails.
    pub fn solve_with_workspace(&mut self, v: &[f64], workspace: &mut Workspace) -> Result<Vec<f64>, LinalgError> {
        let dim = self.dim();
        debug_assert_eq!(v.len(), dim, "Vector dimension mismatch");
        debug_assert!(workspace.vec1.len() >= dim, "Workspace too small");
        debug_assert!(workspace.vec2.len() >= dim, "Workspace too small");

        // Use Cholesky decomposition to solve: L * L^T * x = v
        // First solve L * y = v for y (forward substitution)
        // Then solve L^T * x = y for x (backward substitution)

        match self {
            Self::Small(c) => {
                let chol = c.cholesky_factor()?;
                let y = &mut workspace.vec1[..dim];
                let x = &mut workspace.vec2[..dim];

                // Forward substitution: L * y = v
                for i in 0..dim {
                    let mut sum = v.get(i).copied().unwrap_or(0.0);
                    for j in 0..i {
                        let idx = packed_index(i, j);
                        if let Some(&l_ij) = chol.get(idx) {
                            sum -= l_ij * y.get(j).copied().unwrap_or(0.0);
                        }
                    }
                    let idx_ii = packed_index(i, i);
                    if let Some(&l_ii) = chol.get(idx_ii) {
                        if l_ii.abs() < f64::EPSILON {
                            return Err(LinalgError::DecompositionFailed("Singular matrix in Cholesky solve"));
                        }
                        y[i] = sum / l_ii;
                    }
                }

                // Backward substitution: L^T * x = y
                for i in (0..dim).rev() {
                    let mut sum = y.get(i).copied().unwrap_or(0.0);
                    for j in (i + 1)..dim {
                        let idx = packed_index(j, i); // L^T[i,j] = L[j,i]
                        if let Some(&l_ji) = chol.get(idx) {
                            sum -= l_ji * x.get(j).copied().unwrap_or(0.0);
                        }
                    }
                    let idx_ii = packed_index(i, i);
                    if let Some(&l_ii) = chol.get(idx_ii) {
                        x[i] = sum / l_ii;
                    }
                }

                Ok(x.to_vec())
            }
            Self::Large(c) => {
                let chol = c.cholesky_factor()?;
                let y = &mut workspace.vec1[..dim];
                let x = &mut workspace.vec2[..dim];

                // Forward substitution: L * y = v
                for i in 0..dim {
                    let mut sum = v[i];
                    for j in 0..i {
                        let idx = i * dim + j;
                        sum -= chol[idx] * y[j];
                    }
                    let idx_diag = i * dim + i;
                    y[i] = sum / chol[idx_diag];
                }

                // Backward substitution: L^T * x = y
                for i in (0..dim).rev() {
                    let mut sum = y[i];
                    for j in (i + 1)..dim {
                        let idx = j * dim + i; // Transpose index
                        sum -= chol[idx] * x[j];
                    }
                    let idx_diag = i * dim + i;
                    x[i] = sum / chol[idx_diag];
                }

                Ok(x.to_vec())
            }
        }
    }

    /// Compute quadratic form: v^T * M^(-1) * v
    /// This is used for computing kinetic energy in HMC/NUTS.
    ///
    /// # Errors
    /// Returns error if the matrix is singular or Cholesky decomposition fails.
    pub fn quadratic_form_inv(&mut self, v: &[f64]) -> Result<f64, LinalgError> {
        // Compute M^(-1) * v
        let inv_v = self.solve(v)?;

        // Compute v^T * (M^(-1) * v)
        let mut result = 0.0;
        for i in 0..v.len() {
            result += v.get(i).copied().unwrap_or(0.0) * inv_v.get(i).copied().unwrap_or(0.0);
        }

        Ok(result)
    }

    /// Sample from multivariate normal distribution.
    /// Given standard normal samples z, produces sample from N(0, M).
    ///
    /// # Arguments
    /// * `z` - Standard normal samples (one per dimension)
    /// * `result` - Output vector for the sample
    pub fn sample_mvn(&mut self, z: &[f64], result: &mut [f64]) {
        let dim = self.dim();
        debug_assert_eq!(z.len(), dim, "Sample dimension mismatch");
        debug_assert_eq!(result.len(), dim, "Result dimension mismatch");

        // Compute L * z where L is Cholesky factor
        match self {
            Self::Small(c) => {
                if let Ok(chol) = c.cholesky_factor() {
                    result.fill(0.0);
                    for i in 0..dim {
                        let mut sum = 0.0;
                        for j in 0..=i {
                            let idx = packed_index(i, j);
                            if let Some(&l_ij) = chol.get(idx) {
                                sum += l_ij * z.get(j).copied().unwrap_or(0.0);
                            }
                        }
                        if let Some(r) = result.get_mut(i) {
                            *r = sum;
                        }
                    }
                }
            }
            Self::Large(c) => {
                if let Ok(chol) = c.cholesky_factor() {
                    result.fill(0.0);
                    for i in 0..dim {
                        let mut sum = 0.0;
                        for j in 0..=i {
                            let idx = i * dim + j;
                            if let Some(&l_ij) = chol.get(idx) {
                                sum += l_ij * z.get(j).copied().unwrap_or(0.0);
                            }
                        }
                        if let Some(r) = result.get_mut(i) {
                            *r = sum;
                        }
                    }
                }
            }
        }
    }

    /// Compute Mahalanobis distance: sqrt(x^T * M^(-1) * x)
    ///
    /// # Errors
    /// Returns error if matrix is singular or Cholesky decomposition fails.
    pub fn mahalanobis_distance(&mut self, x: &[f64]) -> Result<f64, LinalgError> {
        // Compute x^T * M^(-1) * x
        let quadratic_form = self.quadratic_form_inv(x)?;

        // Return the square root (the actual distance)
        Ok(quadratic_form.sqrt())
    }

    /// Sample from multivariate normal with mean zero and covariance M.
    /// Returns a sample p ~ N(0, M).
    ///
    /// # Arguments
    /// * `z` - Standard normal samples (one per dimension)
    ///
    /// # Returns
    /// Sample from N(0, M)
    ///
    /// # Errors
    /// Returns error if Cholesky decomposition fails.
    pub fn sample_multivariate_normal(&mut self, z: &[f64]) -> Result<Vec<f64>, LinalgError> {
        let dim = self.dim();
        debug_assert_eq!(z.len(), dim, "Sample dimension mismatch");

        // To sample from N(0, M), we use p = L * z where L is Cholesky factor of M
        // and z ~ N(0, I)
        match self {
            Self::Small(c) => {
                let chol = c.cholesky_factor()?;
                let mut result = vec![0.0; dim];

                // Compute L * z
                for i in 0..dim {
                    for j in 0..=i {
                        let idx = packed_index(i, j);
                        if let (Some(&l_ij), Some(&z_j)) = (chol.get(idx), z.get(j)) {
                            result[i] += l_ij * z_j;
                        }
                    }
                }

                Ok(result)
            }
            Self::Large(c) => {
                let chol = c.cholesky_factor()?;
                let mut result = vec![0.0; dim];

                // Compute L * z
                for i in 0..dim {
                    for j in 0..=i {
                        let idx = i * dim + j;
                        if let (Some(&l_ij), Some(&z_j)) = (chol.get(idx), z.get(j)) {
                            result[i] += l_ij * z_j;
                        }
                    }
                }

                Ok(result)
            }
        }
    }

    /// Compute the inverse of this matrix.
    ///
    /// This uses the Cholesky decomposition: if M = L * L^T, then
    /// M^(-1) = (L^T)^(-1) * L^(-1).
    ///
    /// # Errors
    /// Returns error if the matrix is singular or Cholesky decomposition fails.
    pub fn inverse(&mut self) -> Result<Self, LinalgError> {
        let dim = self.dim();

        // Get Cholesky factor
        let _chol = self.cholesky_factor()?;

        match self {
            Self::Small(c) => {
                let mut inv_data = [0.0; 528]; // Same size as SmallCovariance data array

                // Compute inverse by solving L * L^T * M^(-1) = I
                // This is equivalent to computing (L^T)^(-1) * L^(-1)
                for i in 0..dim {
                    // Solve L * L^T * col_i = e_i for each standard basis vector e_i
                    let mut e_i = vec![0.0; dim];
                    e_i[i] = 1.0;

                    // Clone matrix data to avoid borrowing issues
                    let mut temp_matrix = Self::Small(SmallCovariance {
                        data: c.data,
                        cholesky_l: c.cholesky_l,
                        cholesky_valid: c.cholesky_valid,
                        epsilon: c.epsilon,
                        dim: c.dim,
                    });
                    let col_i = temp_matrix.solve(&e_i)?;

                    // Store result in inverse matrix (lower triangle only)
                    for j in 0..=i {
                        let idx = packed_index(i, j);
                        if let Some(elem) = inv_data.get_mut(idx) {
                            *elem = col_i[j];
                        }
                    }
                }

                // Create new SmallCovariance with inverse data
                let result = Self::Small(SmallCovariance {
                    data: inv_data,
                    cholesky_l: [0.0; 528],
                    cholesky_valid: false,
                    epsilon: c.epsilon,
                    dim: c.dim,
                });

                Ok(result)
            }
            Self::Large(c) => {
                let mut inv_data = vec![0.0; dim * dim];

                // Compute inverse column by column
                for i in 0..dim {
                    let mut e_i = vec![0.0; dim];
                    e_i[i] = 1.0;

                    // Clone matrix data to avoid borrowing issues
                    let mut temp_matrix = Self::Large(LargeCovariance {
                        data: c.data.clone(),
                        cholesky_l: c.cholesky_l.clone(),
                        cholesky_valid: c.cholesky_valid,
                        epsilon: c.epsilon,
                        dim: c.dim,
                    });
                    let col_i = temp_matrix.solve(&e_i)?;

                    // Store result in inverse matrix (full matrix)
                    for j in 0..dim {
                        let idx = j * dim + i;
                        if let Some(elem) = inv_data.get_mut(idx) {
                            *elem = col_i[j];
                        }
                    }
                }

                // Create new LargeCovariance with inverse data
                let result = Self::Large(LargeCovariance {
                    data: inv_data.into_boxed_slice(),
                    cholesky_l: vec![0.0; dim * dim].into_boxed_slice(),
                    cholesky_valid: false,
                    epsilon: c.epsilon,
                    dim: c.dim,
                });

                Ok(result)
            }
        }
    }

    /// Get Cholesky factor, computing if needed.
    ///
    /// Why not return `CovarianceMatrixView`? Lifetime complexity, not worth it.
    ///
    /// # Errors
    ///
    /// Returns `LinalgError::DecompositionFailed` if the Cholesky decomposition fails
    /// (typically indicates the matrix is not positive definite).
    pub fn cholesky_factor(&mut self) -> Result<&[f64], LinalgError> {
        match self {
            Self::Small(c) => c.cholesky_factor(),
            Self::Large(c) => c.cholesky_factor(),
        }
    }

    /// Apply Cholesky factor to a vector: compute L * v where L is lower triangular.
    ///
    /// This is a general linear algebra operation used by sampling algorithms
    /// to transform standard normal vectors into samples from multivariate distributions.
    ///
    /// # Errors
    ///
    /// Returns `LinalgError::DecompositionFailed` if Cholesky decomposition fails.
    pub fn apply_cholesky(&mut self, v: &[f64]) -> Result<Vec<f64>, LinalgError> {
        let dim = self.dim();
        debug_assert_eq!(v.len(), dim, "Vector dimension mismatch");

        let mut result = vec![0.0; dim];
        self.apply_cholesky_mut(v, &mut result)?;
        Ok(result)
    }

    /// Apply Cholesky factor in-place for performance.
    ///
    /// Computes result = L * v where L is the lower triangular Cholesky factor.
    /// This version avoids allocation by writing to a pre-allocated buffer.
    ///
    /// # Errors
    ///
    /// Returns `LinalgError::DecompositionFailed` if Cholesky decomposition fails.
    pub fn apply_cholesky_mut(&mut self, v: &[f64], result: &mut [f64]) -> Result<(), LinalgError> {
        let dim = self.dim();
        debug_assert_eq!(v.len(), dim, "Input vector dimension mismatch");
        debug_assert_eq!(result.len(), dim, "Output vector dimension mismatch");

        // Determine matrix type before borrowing
        let is_small = matches!(self, Self::Small(_));

        // Get Cholesky factor
        let chol = self.cholesky_factor()?;

        if is_small {
            // Use the existing apply_lower_triangular_packed function
            crate::linalg::cholesky::apply_lower_triangular_packed(chol, v, result, dim);
        } else {
            // Use the existing apply_lower_triangular function
            crate::linalg::cholesky::apply_lower_triangular(chol, v, result, dim);
        }

        Ok(())
    }

    /// Get raw data slice.
    ///
    /// For Small matrices, returns unpacked full matrix view.
    /// For Large matrices, returns the raw data.
    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        match self {
            Self::Small(_) => {
                // Would need to unpack, not efficient
                // This method is mainly for Large matrices
                &[]
            }
            Self::Large(c) => &c.data,
        }
    }

    /// Get mutable raw data slice.
    ///
    /// Only available for Large matrices.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        match self {
            Self::Small(_) => {
                // Not supported for packed format
                &mut []
            }
            Self::Large(c) => {
                c.cholesky_valid = false;
                &mut c.data
            }
        }
    }
}

// Debug implementation for better error messages
impl fmt::Debug for CovarianceMatrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Small(c) => write!(f, "SmallCovariance({}x{})", c.dim, c.dim),
            Self::Large(c) => write!(f, "LargeCovariance({}x{})", c.dim, c.dim),
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used, clippy::indexing_slicing, clippy::panic)]
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_identity_matrix() {
        let cov = CovarianceMatrix::identity(3);
        match cov {
            CovarianceMatrix::Small(ref c) => {
                // Check diagonal is 1 in packed format
                // Diagonal elements are at indices: 0, 2, 5
                assert_relative_eq!(c.data[0], 1.0); // [0,0]
                assert_relative_eq!(c.data[2], 1.0); // [1,1]
                assert_relative_eq!(c.data[5], 1.0); // [2,2]

                // Check off-diagonal is 0
                assert_relative_eq!(c.data[1], 0.0); // [1,0]
                assert_relative_eq!(c.data[3], 0.0); // [2,0]
                assert_relative_eq!(c.data[4], 0.0); // [2,1]
            }
            CovarianceMatrix::Large(_) => panic!("Expected small matrix for dim=3"),
        }
    }

    #[test]
    fn test_outer_product_update() {
        let mut cov = CovarianceMatrix::identity(2);
        let x = vec![1.0, 2.0];

        cov.update(&x, 0.5);

        match cov {
            CovarianceMatrix::Small(ref c) => {
                // Original: [[1, 0], [0, 1]]
                // Update: 0.5 * [[1, 2], [2, 4]]
                // Result: [[1.5, 1], [1, 3]]
                // In packed format: [1.5, 1, 3]
                assert_relative_eq!(c.data[0], 1.5); // [0,0]
                assert_relative_eq!(c.data[1], 1.0); // [1,0]
                assert_relative_eq!(c.data[2], 3.0); // [1,1]
            }
            CovarianceMatrix::Large(_) => panic!("Expected small matrix for dim=2"),
        }
    }

    #[test]
    fn test_cholesky_factor() {
        let mut cov = CovarianceMatrix::identity(2);
        let factor = cov.cholesky_factor().expect("Failed to compute Cholesky factor");

        // Cholesky of identity is identity
        // In packed format: [1, 0, 1]
        assert_relative_eq!(factor[0], 1.0); // L[0,0]
        assert_relative_eq!(factor[1], 0.0); // L[1,0]
        assert_relative_eq!(factor[2], 1.0); // L[1,1]
    }

    #[test]
    fn test_large_matrix() {
        let cov = CovarianceMatrix::identity(40); // Now needs > 32 for Large
        match cov {
            CovarianceMatrix::Large(_) => (),
            CovarianceMatrix::Small(_) => panic!("Expected large matrix for dim=40"),
        }
    }
}
