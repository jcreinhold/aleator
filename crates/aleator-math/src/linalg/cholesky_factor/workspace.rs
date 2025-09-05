//! Workspace for Cholesky factor operations.
//!
//! Provides reusable memory buffers to avoid allocations in hot paths.

/// Workspace for Cholesky factor operations.
///
/// Contains pre-allocated buffers that are reused across operations to avoid
/// allocation overhead in performance-critical paths like MCMC adaptation.
///
/// # Why Separate Workspace?
///
/// - **Zero allocations**: Reuse memory across iterations
/// - **Cache locality**: Keep working memory hot
/// - **Flexibility**: Can be thread-local or shared as needed
///
/// # Important Usage Contract
///
/// Workspace fields are for INTERNAL use by Cholesky operations only.
/// DO NOT use workspace fields to pass data between functions - this creates
/// aliasing conflicts with the borrow checker. Instead:
///
/// ```rust,no_run
/// # use aleator_math::{CholeskyFactor, CholeskyWorkspace};
/// # let mut factor = CholeskyFactor::identity(3);
/// # let my_data = vec![1.0, 2.0, 3.0];
/// # let alpha = 0.5;
/// # let mut workspace = CholeskyWorkspace::new(3);
/// // WRONG: Using workspace to pass data
/// // workspace.p_vector.copy_from_slice(&my_data);
/// // factor.rank1_update(&workspace.p_vector, alpha, &mut workspace); // Conflict!
///
/// // CORRECT: Pass data directly, let function use workspace internally
/// factor.rank1_update(&my_data, alpha, &mut workspace); // No conflict
/// ```
#[derive(Clone, Debug)]
pub struct CholeskyWorkspace {
    /// Vector p for forward substitution in rank-1 updates
    pub p_vector: Vec<f64>,
    /// Result vector for apply operations
    pub result: Vec<f64>,
    /// Temporary vector for intermediate calculations
    pub temp: Vec<f64>,
}

impl CholeskyWorkspace {
    /// Create workspace for given dimension.
    pub fn new(dim: usize) -> Self {
        Self {
            p_vector: vec![0.0; dim],
            result: vec![0.0; dim],
            temp: vec![0.0; dim],
        }
    }

    /// Ensure workspace has capacity for at least `dim` elements.
    ///
    /// Resizes vectors if needed, reusing existing capacity when possible.
    pub fn ensure_capacity(&mut self, dim: usize) {
        if self.p_vector.len() < dim {
            self.p_vector.resize(dim, 0.0);
            self.result.resize(dim, 0.0);
            self.temp.resize(dim, 0.0);
        }
    }

    /// Clear workspace vectors (set to zero).
    ///
    /// Not usually necessary as operations overwrite, but useful for debugging.
    pub fn clear(&mut self) {
        self.p_vector.fill(0.0);
        self.result.fill(0.0);
        self.temp.fill(0.0);
    }

    /// Get current capacity.
    pub fn capacity(&self) -> usize {
        self.p_vector.len()
    }
}
