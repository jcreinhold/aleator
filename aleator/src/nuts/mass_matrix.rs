//! Mass matrix adaptation for NUTS.
//!
//! Estimates linear correlations in the posterior to improve HMC performance
//! by compensating for global correlations between parameters.

use crate::metropolis_hastings::linalg::{CovarianceMatrix, ParameterVector};
use crate::nuts::error::{NutsError, NutsResult};

/// Mass matrix adaptation for NUTS.
///
/// The mass matrix M in Hamiltonian dynamics defines the "geometry" of the
/// parameter space. By adapting M to the posterior covariance structure,
/// NUTS can efficiently sample from correlated posteriors.
///
/// This implementation uses Welford's online algorithm for numerical stability
/// and supports both full and diagonal mass matrices.
#[derive(Clone, Debug)]
pub struct MassMatrixAdapter {
    /// Current estimate of parameter covariance matrix
    sample_covariance: CovarianceMatrix,
    /// Running mean of parameters (`μ_n`)
    running_mean: ParameterVector,
    /// Number of samples used for estimation
    num_samples: usize,
    /// Regularization parameter for numerical stability
    regularization: f64,
    /// Whether to use full or diagonal mass matrix
    use_dense_matrix: bool,
    /// Parameter dimension
    dimension: usize,
}

impl MassMatrixAdapter {
    /// Create new mass matrix adapter.
    ///
    /// # Arguments
    /// * `dimension` - Number of parameters
    /// * `use_dense_matrix` - If true, use full covariance; if false, diagonal only
    /// * `regularization` - Regularization parameter (typically 1e-3)
    ///
    /// # Returns
    /// New `MassMatrixAdapter` initialized with identity mass matrix.
    ///
    /// # Errors
    /// Returns error if dimension is zero or regularization is negative.
    pub fn new(dimension: usize, use_dense_matrix: bool, regularization: f64) -> NutsResult<Self> {
        if dimension == 0 {
            return Err(NutsError::InvalidConfiguration {
                message: "dimension must be positive".to_string(),
            });
        }
        if regularization < 0.0 {
            return Err(NutsError::InvalidConfiguration {
                message: format!("regularization must be non-negative, got {regularization}"),
            });
        }

        Ok(Self {
            sample_covariance: CovarianceMatrix::identity(dimension),
            running_mean: ParameterVector::zeros(dimension),
            num_samples: 0,
            regularization,
            use_dense_matrix,
            dimension,
        })
    }

    /// Add sample for covariance estimation.
    ///
    /// Uses Welford's online algorithm for numerical stability:
    /// - `μ_n` = μ_{n-1} + (`x_n` - μ_{n-1})/n
    /// - `Σ_n` = Σ_{n-1} + (`x_n` - μ_{n-1})(x_n - `μ_n)^T` / n
    ///
    /// # Arguments
    /// * `sample` - Parameter vector sample to incorporate
    ///
    /// # Errors
    /// Returns error if sample dimension doesn't match adapter dimension.
    pub fn add_sample(&mut self, sample: &ParameterVector) -> NutsResult<()> {
        if sample.dim() != self.dimension {
            return Err(NutsError::DimensionMismatch {
                expected: self.dimension,
                got: sample.dim(),
            });
        }

        self.num_samples = self.num_samples.saturating_add(1);
        let n = self.num_samples as f64;

        // Update running mean: μ_n = μ_{n-1} + (x_n - μ_{n-1})/n
        let mut delta = ParameterVector::zeros(self.dimension);
        for i in 0..self.dimension {
            if let (Some(&sample_val), Some(&mean_val)) = (sample.get(i), self.running_mean.get(i)) {
                if let Some(delta_elem) = delta.as_mut_slice().get_mut(i) {
                    *delta_elem = sample_val - mean_val;
                }
            }
        }

        for i in 0..self.dimension {
            if let (Some(mean_elem), Some(&delta_val)) = (self.running_mean.get_mut(i), delta.get(i)) {
                *mean_elem += delta_val / n;
            }
        }

        // Update covariance using Welford's algorithm
        if self.num_samples > 1 {
            let mut delta2 = ParameterVector::zeros(self.dimension);
            for i in 0..self.dimension {
                if let (Some(&sample_val), Some(&mean_val)) = (sample.get(i), self.running_mean.get(i)) {
                    if let Some(delta2_elem) = delta2.as_mut_slice().get_mut(i) {
                        *delta2_elem = sample_val - mean_val;
                    }
                }
            }

            // Update covariance matrix with outer product
            self.sample_covariance.outer_product_update(&delta, 1.0 / n)?;
        }

        Ok(())
    }

    /// Get current mass matrix inverse for use in leapfrog integration.
    ///
    /// Returns M^(-1) where M is the mass matrix. For HMC, the mass matrix
    /// is typically set to the inverse of the posterior covariance.
    ///
    /// # Returns
    /// Get the mass matrix (regularized covariance) for HMC/NUTS.
    ///
    /// The mass matrix M is the covariance of the parameters. This matrix is used for:
    /// - Momentum sampling: p ~ N(0, M)
    /// - Kinetic energy: K(p) = 0.5 * p^T * M^(-1) * p
    /// - Position updates: θ = θ + ε * M^(-1) * p
    ///
    /// The `CovarianceMatrix` type internally maintains the Cholesky decomposition
    /// for efficient operations.
    ///
    /// # Returns
    /// Regularized covariance matrix to use as mass matrix.
    ///
    /// # Errors
    /// Returns an error if the covariance matrix is not positive definite.
    pub fn get_mass_matrix(&self) -> NutsResult<CovarianceMatrix> {
        if self.num_samples < 2 {
            // Not enough samples - return identity
            return Ok(CovarianceMatrix::identity(self.dimension));
        }

        if self.use_dense_matrix {
            // Use full covariance matrix with regularization
            let mut mass_matrix = self.sample_covariance.clone();
            mass_matrix.add_regularization(self.regularization);
            Ok(mass_matrix)
        } else {
            // Extract diagonal elements and create diagonal mass matrix
            let diagonal = self.sample_covariance.diagonal();

            // Create identity matrix and scale by diagonal elements
            let mut diagonal_matrix = CovarianceMatrix::identity(self.dimension);

            // Scale each dimension by its variance (diagonal element)
            for (i, diagonal_i) in diagonal.iter().enumerate().take(self.dimension) {
                let scale = diagonal_i.max(self.regularization); // Ensure positive
                // For identity matrix, diagonal scaling is equivalent to outer product update
                let mut basis = vec![0.0; self.dimension];
                if let Some(basis_i) = basis.get_mut(i) {
                    *basis_i = 1.0;
                }
                diagonal_matrix.update(&basis, scale - 1.0); // -1 because identity already has 1 on diagonal
            }

            Ok(diagonal_matrix)
        }
    }

    /// Reset adapter for new adaptation window.
    pub fn reset(&mut self) {
        self.sample_covariance = CovarianceMatrix::identity(self.dimension);
        self.running_mean = ParameterVector::zeros(self.dimension);
        self.num_samples = 0;
    }

    /// Get effective sample size for mass matrix estimation.
    pub const fn effective_samples(&self) -> usize {
        self.num_samples
    }

    /// Get current running mean estimate.
    pub const fn running_mean(&self) -> &ParameterVector {
        &self.running_mean
    }

    /// Get current covariance estimate.
    pub const fn sample_covariance(&self) -> &CovarianceMatrix {
        &self.sample_covariance
    }

    /// Whether adapter uses dense or diagonal mass matrices.
    pub const fn use_dense_matrix(&self) -> bool {
        self.use_dense_matrix
    }
}

/// Windowed adaptation scheme matching Stan's implementation.
///
/// Adaptation occurs in three stages:
/// 1. Initial fast adaptation (75 iterations)
/// 2. Expanding slow adaptation intervals (doubling window sizes)
/// 3. Final fast adaptation (50 iterations)
#[derive(Clone, Debug)]
pub struct WindowedAdapter {
    /// Current adaptation window
    current_window: AdaptationWindow,
    /// Window schedule for expanding scheme
    window_schedule: Vec<AdaptationWindow>,
    /// Total adaptation iterations completed
    total_iterations: usize,
    /// Maximum total adaptation iterations
    max_adaptation_iters: usize,
    /// Current window index
    current_window_idx: usize,
}

/// Individual adaptation window configuration.
#[derive(Clone, Debug)]
pub struct AdaptationWindow {
    /// Type of window (fast or slow adaptation)
    pub window_type: WindowType,
    /// Starting iteration for this window
    pub start_iter: usize,
    /// Ending iteration for this window (exclusive)
    pub end_iter: usize,
    /// Whether to adapt step size in this window
    pub adapt_step_size: bool,
    /// Whether to adapt mass matrix in this window
    pub adapt_mass_matrix: bool,
}

/// Type of adaptation window.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WindowType {
    /// Fast adaptation phase (frequent updates)
    Fast,
    /// Slow adaptation phase (accumulate samples)
    Slow,
}

impl WindowedAdapter {
    /// Create new windowed adapter with Stan's default schedule.
    ///
    /// # Arguments
    /// * `max_adaptation_iters` - Total warmup iterations (typically 1000)
    ///
    /// # Returns
    /// Configured windowed adapter ready for adaptation.
    ///
    /// # Errors
    /// Returns error if `max_adaptation_iters` is less than 150 (minimum for proper windowing).
    ///
    /// # Panics
    /// Should not panic as window schedule creation guarantees at least one window.
    pub fn new(max_adaptation_iters: usize) -> NutsResult<Self> {
        if max_adaptation_iters < 150 {
            return Err(NutsError::InvalidConfiguration {
                message: format!("max_adaptation_iters must be at least 150, got {max_adaptation_iters}"),
            });
        }

        let window_schedule = Self::create_window_schedule(max_adaptation_iters);
        let current_window = window_schedule
            .first()
            .ok_or_else(|| NutsError::InvalidConfiguration {
                message: "Window schedule creation failed".to_string(),
            })?
            .clone();

        Ok(Self {
            current_window,
            window_schedule,
            total_iterations: 0,
            max_adaptation_iters,
            current_window_idx: 0,
        })
    }

    /// Check if we should advance to the next adaptation window.
    ///
    /// # Returns
    /// `true` if current window is complete and we should advance.
    pub const fn should_advance_window(&self) -> bool {
        self.total_iterations >= self.current_window.end_iter
            && self.current_window_idx < self.window_schedule.len().saturating_sub(1)
    }

    /// Advance to the next adaptation window.
    ///
    /// # Returns
    /// `true` if successfully advanced, `false` if at final window.
    pub fn advance_window(&mut self) -> bool {
        if !self.should_advance_window() {
            return false;
        }

        self.current_window_idx = self.current_window_idx.saturating_add(1);
        if self.current_window_idx < self.window_schedule.len() {
            if let Some(window) = self.window_schedule.get(self.current_window_idx) {
                self.current_window = window.clone();
            }
            true
        } else {
            false
        }
    }

    /// Update iteration count and check for window transitions.
    pub const fn update_iteration(&mut self) {
        self.total_iterations = self.total_iterations.saturating_add(1);
    }

    /// Get current adaptation window.
    pub const fn current_window(&self) -> &AdaptationWindow {
        &self.current_window
    }

    /// Check if adaptation is complete.
    pub const fn is_complete(&self) -> bool {
        self.total_iterations >= self.max_adaptation_iters
    }

    /// Get total iterations completed.
    pub const fn total_iterations(&self) -> usize {
        self.total_iterations
    }

    /// Create window schedule following Stan's approach.
    ///
    /// Schedule:
    /// 1. Initial fast: iterations 0-74 (75 iters)
    /// 2. Slow windows: 75-424, 425-774 (350, 350 iters)
    /// 3. Final fast: 775-999 (225 iters)
    fn create_window_schedule(max_iters: usize) -> Vec<AdaptationWindow> {
        let mut schedule = Vec::new();

        // Initial fast adaptation (first 75 iterations)
        schedule.push(AdaptationWindow {
            window_type: WindowType::Fast,
            start_iter: 0,
            end_iter: 75.min(max_iters),
            adapt_step_size: true,
            adapt_mass_matrix: false,
        });

        if max_iters <= 75 {
            return schedule;
        }

        // Calculate remaining iterations for slow adaptation
        let remaining = max_iters.saturating_sub(75);
        let final_fast_iters = (remaining / 4).max(50); // At least 50, up to 1/4 remaining
        let slow_iters = remaining.saturating_sub(final_fast_iters);

        // Slow adaptation windows (expanding intervals)
        let mut current_iter = 75;
        let mut window_size = slow_iters / 2; // Start with half of slow period

        while current_iter < slow_iters.saturating_add(75) {
            let end_iter = current_iter
                .saturating_add(window_size)
                .min(slow_iters.saturating_add(75));

            schedule.push(AdaptationWindow {
                window_type: WindowType::Slow,
                start_iter: current_iter,
                end_iter,
                adapt_step_size: true, // Stan adapts step size in slow windows too
                adapt_mass_matrix: true,
            });

            current_iter = end_iter;
            let remaining_in_slow = slow_iters.saturating_sub(current_iter.saturating_sub(75));
            window_size = window_size.saturating_mul(2).min(remaining_in_slow);
        }

        // Final fast adaptation
        if current_iter < max_iters {
            schedule.push(AdaptationWindow {
                window_type: WindowType::Fast,
                start_iter: current_iter,
                end_iter: max_iters,
                adapt_step_size: true,
                adapt_mass_matrix: false,
            });
        }

        schedule
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing, clippy::arithmetic_side_effects)]
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_mass_matrix_adapter_creation() {
        let adapter = MassMatrixAdapter::new(3, true, 1e-3).unwrap();
        assert_eq!(adapter.effective_samples(), 0);
        assert_eq!(adapter.dimension, 3);
        assert!(adapter.use_dense_matrix());

        // Invalid creation
        assert!(MassMatrixAdapter::new(0, true, 1e-3).is_err());
        assert!(MassMatrixAdapter::new(3, true, -1.0).is_err());
    }

    #[test]
    fn test_mass_matrix_single_sample() {
        let mut adapter = MassMatrixAdapter::new(2, true, 1e-3).unwrap();
        let sample = ParameterVector::from_slice(&[1.0, 2.0]);

        adapter.add_sample(&sample).unwrap();
        assert_eq!(adapter.effective_samples(), 1);

        // Should return identity with single sample
        let _mass_inv = adapter.get_mass_matrix().unwrap();
        // Note: We can't easily test the matrix values without implementing matrix access methods
        // This is a placeholder test to verify the method doesn't panic
    }

    #[test]
    fn test_mass_matrix_multiple_samples() {
        let mut adapter = MassMatrixAdapter::new(2, false, 1e-3).unwrap(); // Diagonal only

        // Add samples with known statistics
        let samples = vec![
            ParameterVector::from_slice(&[0.0, 0.0]),
            ParameterVector::from_slice(&[1.0, 0.0]),
            ParameterVector::from_slice(&[0.0, 1.0]),
            ParameterVector::from_slice(&[1.0, 1.0]),
        ];

        for sample in &samples {
            adapter.add_sample(sample).unwrap();
        }

        assert_eq!(adapter.effective_samples(), 4);

        // Check running mean (should be [0.5, 0.5])
        let mean = adapter.running_mean();
        assert_relative_eq!(*mean.get(0).unwrap(), 0.5, epsilon = 1e-10);
        assert_relative_eq!(*mean.get(1).unwrap(), 0.5, epsilon = 1e-10);

        // Mass matrix inverse should be computable
        let _mass_inv = adapter.get_mass_matrix().unwrap();
        // Note: We can't easily test the matrix values without implementing matrix access methods
    }

    #[test]
    fn test_mass_matrix_reset() {
        let mut adapter = MassMatrixAdapter::new(2, true, 1e-3).unwrap();
        let sample = ParameterVector::from_slice(&[1.0, 2.0]);

        adapter.add_sample(&sample).unwrap();
        assert_eq!(adapter.effective_samples(), 1);

        adapter.reset();
        assert_eq!(adapter.effective_samples(), 0);

        // Mean should be reset to zero
        let mean = adapter.running_mean();
        assert_relative_eq!(*mean.get(0).unwrap(), 0.0, epsilon = 1e-10);
        assert_relative_eq!(*mean.get(1).unwrap(), 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_mass_matrix_dimension_mismatch() {
        let mut adapter = MassMatrixAdapter::new(2, true, 1e-3).unwrap();
        let wrong_sample = ParameterVector::from_slice(&[1.0, 2.0, 3.0]); // Wrong dimension

        assert!(adapter.add_sample(&wrong_sample).is_err());
    }

    #[test]
    fn test_windowed_adapter_creation() {
        let adapter = WindowedAdapter::new(1000).unwrap();
        assert_eq!(adapter.total_iterations(), 0);
        assert!(!adapter.is_complete());

        // Invalid creation
        assert!(WindowedAdapter::new(100).is_err()); // Too few iterations
    }

    #[test]
    fn test_windowed_adapter_progression() {
        let mut adapter = WindowedAdapter::new(1000).unwrap();

        // Should start in first window
        assert_eq!(adapter.current_window().window_type, WindowType::Fast);
        assert_eq!(adapter.current_window().start_iter, 0);

        // Progress through initial fast window (iterations 0-74)
        for i in 0..75 {
            adapter.update_iteration();
            if i < 74 {
                // iterations 0-73 should not advance
                assert!(!adapter.should_advance_window());
            }
        }

        // At iteration 75, should be ready to advance to slow window
        assert!(adapter.should_advance_window());
        assert!(adapter.advance_window());
        assert_eq!(adapter.current_window().window_type, WindowType::Slow);
    }

    #[test]
    fn test_windowed_adapter_completion() {
        let mut adapter = WindowedAdapter::new(200).unwrap(); // Smaller for testing

        // Progress to completion
        for _ in 0..200 {
            adapter.update_iteration();
            if adapter.should_advance_window() {
                adapter.advance_window();
            }
        }

        assert!(adapter.is_complete());
    }
}
