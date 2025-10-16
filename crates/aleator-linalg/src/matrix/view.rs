//! Immutable view types for covariance matrices.
//!
//! This module provides view types for borrowing matrix data without
//! knowing the concrete underlying type.

/// Immutable view of covariance matrix data.
///
/// Why separate type? Borrowing without knowing concrete type.
pub struct CovarianceMatrixView<'a> {
    data: &'a [f64],
    dim: usize,
}

impl<'a> CovarianceMatrixView<'a> {
    /// Create a new matrix view from a slice and dimension
    pub fn new(data: &'a [f64], dim: usize) -> Self {
        debug_assert_eq!(data.len(), dim.saturating_mul(dim));
        Self { data, dim }
    }

    /// Get the dimension of the matrix
    #[inline]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Get the matrix data as a slice
    #[inline]
    pub const fn as_slice(&self) -> &[f64] {
        self.data
    }
}
