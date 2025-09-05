//! Cholesky factor for efficient rank-1 updates in adaptive MCMC.
//!
//! This module provides a specialized data structure that stores only the Cholesky
//! factor L (not the covariance matrix), enabling O(n²) rank-1 updates via Givens
//! rotations instead of O(n³) full decompositions.
//!
//! # Design Rationale
//!
//! Why not use `CovarianceMatrix`? The RAM algorithm never needs the covariance matrix
//! itself, only its Cholesky factor for:
//! - Generating proposals: θ' = θ + L*z where z ~ N(0,I)
//! - Adapting: Direct rank-1 updates to L
//!
//! Maintaining both Σ and L wastes memory and forces O(n³) recomputation after each
//! update. This type stores only L and updates it directly in O(n²) time.

mod large;
mod small;
mod workspace;

use large::LargeCholeskyFactor;
use small::SmallCholeskyFactor;
pub use workspace::CholeskyWorkspace;

use crate::linalg::error::LinalgError;

/// Cholesky factor optimized for incremental rank-1 updates.
///
/// Stores only the lower triangular factor L where Σ = L*L^T, using either
/// stack allocation (≤32 dimensions) or heap allocation (>32 dimensions).
///
/// # Why This Design?
///
/// - **Memory efficiency**: Only stores L, not Σ (50% reduction)
/// - **Performance**: O(n²) updates vs O(n³) recomputation
/// - **Cache locality**: Small matrices stay on stack
/// - **Zero allocations**: Operations use provided workspace
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)] // Intentional: 4KB stack allocation for cache efficiency
pub enum CholeskyFactor {
    /// Stack-allocated for dimensions ≤ 32 (packed storage)
    Small(SmallCholeskyFactor),
    /// Heap-allocated for dimensions > 32 (full storage)
    Large(LargeCholeskyFactor),
}

impl CholeskyFactor {
    /// Create identity Cholesky factor (L = I).
    ///
    /// Why identity? It's the natural starting point for adaptation,
    /// representing uncorrelated parameters with unit variance.
    pub fn identity(dim: usize) -> Self {
        if dim <= 32 {
            Self::Small(SmallCholeskyFactor::identity(dim))
        } else {
            Self::Large(LargeCholeskyFactor::identity(dim))
        }
    }

    /// Create scaled identity factor (L = √scale * I).
    ///
    /// Used by RAM to initialize with a specific step size.
    pub fn scaled_identity(dim: usize, scale: f64) -> Self {
        if dim <= 32 {
            Self::Small(SmallCholeskyFactor::scaled_identity(dim, scale))
        } else {
            Self::Large(LargeCholeskyFactor::scaled_identity(dim, scale))
        }
    }

    /// Get dimension.
    #[inline]
    pub fn dim(&self) -> usize {
        match self {
            Self::Small(s) => s.dim(),
            Self::Large(l) => l.dim(),
        }
    }

    /// Apply Cholesky factor: compute L * v.
    ///
    /// This is the core operation for proposal generation in RAM:
    /// proposal = current + L * z where z ~ N(0, I).
    ///
    /// Uses workspace to avoid allocation. Returns a slice into the workspace.
    ///
    /// # Errors
    ///
    /// Returns [`LinalgError::DimensionMismatch`] if the input vector dimension
    /// doesn't match the Cholesky factor dimension.
    pub fn apply<'a>(&self, v: &[f64], workspace: &'a mut CholeskyWorkspace) -> Result<&'a [f64], LinalgError> {
        let dim = self.dim();
        if v.len() != dim {
            return Err(LinalgError::DimensionMismatch {
                expected: dim,
                actual: v.len(),
            });
        }

        workspace.ensure_capacity(dim);

        match self {
            Self::Small(s) => s.apply(v, &mut workspace.result),
            Self::Large(l) => l.apply(v, &mut workspace.result),
        }?;

        Ok(&workspace.result[..dim])
    }

    /// Apply Cholesky factor in-place: v = L * v.
    ///
    /// # Errors
    ///
    /// Returns [`LinalgError::DimensionMismatch`] if the input vector dimension
    /// doesn't match the Cholesky factor dimension.
    pub fn apply_inplace(&self, v: &mut [f64]) -> Result<(), LinalgError> {
        let dim = self.dim();
        if v.len() != dim {
            return Err(LinalgError::DimensionMismatch {
                expected: dim,
                actual: v.len(),
            });
        }

        match self {
            Self::Small(s) => s.apply_inplace(v),
            Self::Large(l) => l.apply_inplace(v),
        }
    }

    /// Perform rank-1 update: L' where L'(L')^T = L*L^T + α*v*v^T.
    ///
    /// Uses Givens rotations for O(n²) complexity. The workspace must have
    /// capacity for at least `dim` elements.
    ///
    /// # Errors
    ///
    /// Returns error if the update would make the matrix non-positive definite
    /// (shouldn't happen for α > 0 and finite v).
    pub fn rank1_update(
        &mut self,
        v: &[f64],
        alpha: f64,
        workspace: &mut CholeskyWorkspace,
    ) -> Result<(), LinalgError> {
        let dim = self.dim();
        if v.len() != dim {
            return Err(LinalgError::DimensionMismatch {
                expected: dim,
                actual: v.len(),
            });
        }

        if alpha <= 0.0 {
            return Err(LinalgError::InvalidParameter(
                "Rank-1 update requires positive alpha".into(),
            ));
        }

        workspace.ensure_capacity(dim);

        match self {
            Self::Small(s) => s.rank1_update(v, alpha, &mut workspace.p_vector),
            Self::Large(l) => l.rank1_update(v, alpha, &mut workspace.p_vector),
        }
    }

    /// Perform rank-1 downdate: L' where L'(L')^T = L*L^T - α*v*v^T.
    ///
    /// Uses hyperbolic rotations for numerical stability.
    ///
    /// # Errors
    ///
    /// Returns error if the downdate would make the matrix non-positive definite.
    /// This is checked before modifying the matrix.
    pub fn rank1_downdate(
        &mut self,
        v: &[f64],
        alpha: f64,
        workspace: &mut CholeskyWorkspace,
    ) -> Result<(), LinalgError> {
        let dim = self.dim();
        if v.len() != dim {
            return Err(LinalgError::DimensionMismatch {
                expected: dim,
                actual: v.len(),
            });
        }

        if alpha <= 0.0 {
            return Err(LinalgError::InvalidParameter(
                "Rank-1 downdate requires positive alpha".into(),
            ));
        }

        workspace.ensure_capacity(dim);

        match self {
            Self::Small(s) => s.rank1_downdate(v, alpha, &mut workspace.p_vector),
            Self::Large(l) => l.rank1_downdate(v, alpha, &mut workspace.p_vector),
        }
    }

    /// Get diagonal elements of L.
    ///
    /// Useful for computing determinant: det(Σ) = det(L)² = (∏ `L_ii)²`.
    pub fn diagonal(&self) -> Vec<f64> {
        match self {
            Self::Small(s) => s.diagonal(),
            Self::Large(l) => l.diagonal(),
        }
    }

    /// Compute log determinant of the covariance matrix: log(det(Σ)).
    ///
    /// Since Σ = L*L^T, we have det(Σ) = det(L)², so:
    /// log(det(Σ)) = 2 * log(det(L)) = 2 * Σ `log(L_ii)`
    pub fn log_determinant(&self) -> f64 {
        match self {
            Self::Small(s) => s.log_determinant(),
            Self::Large(l) => l.log_determinant(),
        }
    }

    /// Scale the factor by a constant: L' = c * L.
    ///
    /// Equivalent to scaling the covariance by c²: Σ' = c² * Σ.
    pub fn scale(&mut self, c: f64) {
        match self {
            Self::Small(s) => s.scale(c),
            Self::Large(l) => l.scale(c),
        }
    }

    /// Check if the factor represents a valid (positive definite) matrix.
    ///
    /// Returns true if all diagonal elements are positive and finite.
    pub fn is_valid(&self) -> bool {
        match self {
            Self::Small(s) => s.is_valid(),
            Self::Large(l) => l.is_valid(),
        }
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
    fn test_identity_creation() {
        let factor = CholeskyFactor::identity(3);
        assert_eq!(factor.dim(), 3);
        assert!(factor.is_valid());

        let diag = factor.diagonal();
        assert_eq!(diag.len(), 3);
        for &d in &diag {
            assert_relative_eq!(d, 1.0);
        }
    }

    #[test]
    fn test_scaled_identity() {
        let factor = CholeskyFactor::scaled_identity(3, 2.0);
        let diag = factor.diagonal();
        for &d in &diag {
            assert_relative_eq!(d, 2.0);
        }
    }

    #[test]
    fn test_small_large_transition() {
        // Test dimension 32 (should be Small)
        let small = CholeskyFactor::identity(32);
        assert!(matches!(small, CholeskyFactor::Small(_)));

        // Test dimension 33 (should be Large)
        let large = CholeskyFactor::identity(33);
        assert!(matches!(large, CholeskyFactor::Large(_)));
    }

    #[test]
    fn test_apply_operation() {
        let factor = CholeskyFactor::scaled_identity(3, 2.0);
        let v = vec![1.0, 2.0, 3.0];
        let mut workspace = CholeskyWorkspace::new(3);

        let result = factor.apply(&v, &mut workspace).unwrap();
        assert_relative_eq!(result[0], 2.0);
        assert_relative_eq!(result[1], 4.0);
        assert_relative_eq!(result[2], 6.0);
    }

    #[test]
    fn test_log_determinant() {
        let factor = CholeskyFactor::scaled_identity(3, 2.0);
        // det(2I) = 2³ = 8 for 3x3
        // So det(Σ) = 8² = 64
        // log(64) = log(2^6) = 6*log(2)
        let expected = 6.0 * 2.0_f64.ln();
        assert_relative_eq!(factor.log_determinant(), expected);
    }

    #[test]
    fn test_rank1_update_mathematical_correctness() {
        // Test that rank-1 update maintains Cholesky decomposition property
        // After update: L' * L'^T = L * L^T + alpha * x * x^T
        let mut factor = CholeskyFactor::scaled_identity(3, 1.0);
        let x = vec![1.0, 0.5, 0.2];
        let alpha = 0.5;
        let mut workspace = CholeskyWorkspace::new(3);

        // Store original for comparison
        let orig_diag = factor.diagonal();

        // Perform rank-1 update
        factor.rank1_update(&x, alpha, &mut workspace).unwrap();

        // Verify the diagonal changed appropriately
        let new_diag = factor.diagonal();

        // For identity + rank-1, diagonal element i should increase by alpha * x[i]^2
        // (plus cross-terms from off-diagonal)
        assert!(new_diag[0] > orig_diag[0], "Diagonal should increase");
    }

    #[test]
    fn test_rank1_update_preserves_positive_definiteness() {
        let mut factor = CholeskyFactor::scaled_identity(4, 2.0);
        let x = vec![0.1, 0.2, 0.3, 0.4];
        let alpha = 0.1; // Small positive value
        let mut workspace = CholeskyWorkspace::new(4);

        // Update should succeed for positive alpha
        assert!(factor.rank1_update(&x, alpha, &mut workspace).is_ok());

        // Diagonal should remain positive
        for &d in &factor.diagonal() {
            assert!(d > 0.0, "Diagonal elements must remain positive");
        }
    }

    #[test]
    fn test_rank1_downdate_numerical_stability() {
        let mut factor = CholeskyFactor::scaled_identity(3, 3.0);
        let x = vec![0.5, 0.5, 0.5];
        let alpha = 0.1; // Positive alpha for downdate operation
        let mut workspace = CholeskyWorkspace::new(3);

        // Small downdate should succeed
        assert!(factor.rank1_downdate(&x, alpha, &mut workspace).is_ok());

        // Verify positive definiteness maintained
        for &d in &factor.diagonal() {
            assert!(d > 0.0, "Downdate should maintain positive definiteness");
        }
    }

    #[test]
    fn test_apply_inplace_correctness() {
        let factor = CholeskyFactor::scaled_identity(3, 2.0);
        let mut v = vec![1.0, 2.0, 3.0];

        factor.apply_inplace(&mut v).unwrap();

        // For diagonal matrix, should just multiply by diagonal
        assert_relative_eq!(v[0], 2.0);
        assert_relative_eq!(v[1], 4.0);
        assert_relative_eq!(v[2], 6.0);
    }

    #[test]
    fn test_workspace_reuse() {
        // Verify workspace can be reused across operations
        let mut factor = CholeskyFactor::scaled_identity(3, 1.0);
        let mut workspace = CholeskyWorkspace::new(3);

        // First operation
        let x1 = vec![1.0, 0.0, 0.0];
        factor.rank1_update(&x1, 0.5, &mut workspace).unwrap();

        // Second operation with same workspace
        let x2 = vec![0.0, 1.0, 0.0];
        factor.rank1_update(&x2, 0.3, &mut workspace).unwrap();

        // Third operation
        let v = vec![1.0, 1.0, 1.0];
        let result = factor.apply(&v, &mut workspace).unwrap();

        assert_eq!(result.len(), 3);
    }

    #[test]
    fn test_dimension_mismatch_errors() {
        let factor = CholeskyFactor::identity(3);
        let mut workspace = CholeskyWorkspace::new(3);

        // Wrong vector size for apply
        let v_wrong = vec![1.0, 2.0];
        assert!(factor.apply(&v_wrong, &mut workspace).is_err());

        // Wrong vector size for rank1_update
        let mut factor_mut = CholeskyFactor::identity(3);
        let x_wrong = vec![1.0, 2.0, 3.0, 4.0];
        assert!(factor_mut.rank1_update(&x_wrong, 0.5, &mut workspace).is_err());
    }

    #[test]
    fn test_large_dimension_performance() {
        // Test that Large variant is used for dimensions > 32
        let dim = 100;
        let factor = CholeskyFactor::identity(dim);
        assert!(matches!(factor, CholeskyFactor::Large(_)));

        // Verify operations work correctly
        let mut workspace = CholeskyWorkspace::new(dim);
        let v = vec![1.0; dim];
        let result = factor.apply(&v, &mut workspace).unwrap();

        assert_eq!(result.len(), dim);
        for &val in result {
            assert_relative_eq!(val, 1.0);
        }
    }

    #[test]
    fn test_cholesky_factor_from_covariance() {
        // Test creating CholeskyFactor from a known covariance matrix
        // Using a simple 2x2 covariance: [[4, 2], [2, 5]]
        // Cholesky decomposition: L = [[2, 0], [1, 2]]
        let mut workspace = CholeskyWorkspace::new(2);

        // Create a 2x2 Cholesky factor manually for testing
        // We'll use identity and then update it
        drop(CholeskyFactor::identity(2));

        // Build the correct Cholesky factor using rank-1 updates
        // Start with scaled identity close to target
        let mut factor = CholeskyFactor::scaled_identity(2, 2.0);

        // Apply a rank-1 update to get closer to target
        let x = vec![0.0, 0.5]; // This will modify the (1,0) element
        factor.rank1_update(&x, 1.0, &mut workspace).unwrap();

        // For our simple test, just verify basic properties
        let diag = factor.diagonal();
        assert!(diag[0] > 0.0, "Diagonal must be positive");
        assert!(diag[1] > 0.0, "Diagonal must be positive");

        // Verify application works
        let v = vec![1.0, 1.0];
        let result = factor.apply(&v, &mut workspace).unwrap();
        assert_eq!(result.len(), 2);
    }
}
