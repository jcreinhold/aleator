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
    /// Running mean of parameters (`μ_n`)
    running_mean: ParameterVector,
    /// M2 matrix for Welford's algorithm (sum of squared deviations)
    m2_matrix: Vec<Vec<f64>>,
    /// Number of samples used for estimation
    num_samples: usize,
    /// Regularization parameter for numerical stability
    regularization: f64,
    /// Whether to use full or diagonal mass matrix
    use_dense_matrix: bool,
    /// Parameter dimension
    dimension: usize,
}

#[allow(clippy::arithmetic_side_effects)]
#[allow(clippy::indexing_slicing)]
#[allow(clippy::needless_range_loop)]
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
            running_mean: ParameterVector::zeros(dimension),
            m2_matrix: vec![vec![0.0; dimension]; dimension],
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
    /// - `M2_n` = M2_{n-1} + (`x_n` - μ_{n-1})(x_n - `μ_n)^T`
    /// - `Σ_n` = M2_n/(n-1)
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

        // Welford's algorithm for numerically stable variance computation
        // Step 1: Compute delta_old = x - mean_old
        let mut delta_old = vec![0.0; self.dimension];
        for i in 0..self.dimension {
            if let (Some(&sample_val), Some(&mean_val)) = (sample.get(i), self.running_mean.get(i)) {
                delta_old[i] = sample_val - mean_val;
            }
        }

        // Step 2: Update mean: mean_new = mean_old + delta_old / n
        for i in 0..self.dimension {
            if let Some(mean_elem) = self.running_mean.get_mut(i) {
                *mean_elem += delta_old[i] / n;
            }
        }

        // Step 3: Compute delta_new = x - mean_new
        let mut delta_new = vec![0.0; self.dimension];
        for i in 0..self.dimension {
            if let (Some(&sample_val), Some(&mean_val)) = (sample.get(i), self.running_mean.get(i)) {
                delta_new[i] = sample_val - mean_val;
            }
        }

        // Step 4: Update M2 matrix: M2[i,j] += delta_old[i] * delta_new[j]
        for i in 0..self.dimension {
            for j in 0..self.dimension {
                self.m2_matrix[i][j] += delta_old[i] * delta_new[j];
            }
        }

        Ok(())
    }

    /// Get the mass matrix (regularized covariance) for HMC/NUTS.
    ///
    /// The mass matrix M is the covariance of the parameters. This matrix is used for:
    /// - Momentum sampling: p ~ N(0, M)
    /// - Kinetic energy: K(p) = 0.5 * p^T * M^(-1) * p
    /// - Position updates: θ = θ + ε * M^(-1) * p
    ///
    /// The covariance is computed from the M2 matrix using:
    /// Σ[i,j] = M2[i,j] / (n-1)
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

        // Compute covariance from M2 matrix: Σ[i,j] = M2[i,j] / (n-1)
        let divisor = (self.num_samples - 1) as f64;
        let mut covariance_data = vec![0.0; self.dimension * self.dimension];

        for i in 0..self.dimension {
            for j in 0..self.dimension {
                let idx = i * self.dimension + j;
                covariance_data[idx] = self.m2_matrix[i][j] / divisor;
            }
        }

        // Create covariance matrix from computed values
        let mut mass_matrix = if self.use_dense_matrix {
            // Use full covariance matrix
            let mut matrix = CovarianceMatrix::identity(self.dimension);

            // Update matrix with computed covariance
            // We need to decompose the covariance into a sum of outer products
            // For now, directly update the matrix elements
            for i in 0..self.dimension {
                for j in 0..=i {
                    let value = self.m2_matrix[i][j] / divisor;
                    // To set element (i,j), we can use a rank-1 update
                    // This is not the most efficient but works with the existing API
                    if i == j {
                        // Diagonal element: add (value - 1) since identity has 1
                        let mut basis = vec![0.0; self.dimension];
                        basis[i] = 1.0;
                        matrix.update(&basis, value - 1.0);
                    } else if value.abs() > 1e-10 {
                        // Off-diagonal element: use two rank-1 updates
                        // value = 0.5 * (e_i * e_j^T + e_j * e_i^T)
                        let mut e_i = vec![0.0; self.dimension];
                        let mut e_j = vec![0.0; self.dimension];
                        e_i[i] = 1.0;
                        e_j[j] = 1.0;

                        // Add e_i * e_j^T contribution
                        let mut basis = vec![0.0; self.dimension];
                        basis[i] = e_j[j];
                        basis[j] = e_i[i];
                        matrix.update(&basis, value * 0.5);
                    }
                }
            }

            matrix
        } else {
            // Create diagonal mass matrix
            let mut diagonal_matrix = CovarianceMatrix::identity(self.dimension);

            // Extract and use only diagonal elements
            for i in 0..self.dimension {
                let variance = self.m2_matrix[i][i] / divisor;
                let scale = variance.max(self.regularization); // Ensure positive

                // Update diagonal element
                let mut basis = vec![0.0; self.dimension];
                basis[i] = 1.0;
                diagonal_matrix.update(&basis, scale - 1.0); // -1 because identity already has 1 on diagonal
            }

            diagonal_matrix
        };

        // Add regularization for numerical stability
        mass_matrix.add_regularization(self.regularization);
        Ok(mass_matrix)
    }

    /// Reset adapter for new adaptation window.
    pub fn reset(&mut self) {
        self.running_mean = ParameterVector::zeros(self.dimension);
        self.m2_matrix = vec![vec![0.0; self.dimension]; self.dimension];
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

    /// Get current covariance estimate as a matrix.
    /// Note: This computes the covariance from the M2 matrix.
    pub fn sample_covariance(&self) -> Vec<Vec<f64>> {
        if self.num_samples < 2 {
            // Return identity matrix
            let mut identity = vec![vec![0.0; self.dimension]; self.dimension];
            for i in 0..self.dimension {
                identity[i][i] = 1.0;
            }
            return identity;
        }

        let divisor = (self.num_samples - 1) as f64;
        let mut covariance = vec![vec![0.0; self.dimension]; self.dimension];

        for i in 0..self.dimension {
            for j in 0..self.dimension {
                covariance[i][j] = self.m2_matrix[i][j] / divisor;
            }
        }

        covariance
    }

    /// Get diagonal of covariance estimate.
    #[allow(clippy::arithmetic_side_effects)]
    pub fn diagonal(&self) -> Vec<f64> {
        if self.num_samples < 2 {
            vec![1.0; self.dimension]
        } else {
            let divisor = (self.num_samples - 1) as f64;
            (0..self.dimension).map(|i| self.m2_matrix[i][i] / divisor).collect()
        }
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

    /// Get the window schedule (for testing/debugging).
    pub fn get_windows(&self) -> &[AdaptationWindow] {
        &self.window_schedule
    }

    /// Create window schedule following Stan's approach.
    ///
    /// Schedule for 1000 iterations:
    /// 1. Initial fast: iterations 0-149 (15%)
    /// 2. Slow windows: 150-899 (75%) with doubling intervals
    /// 3. Final fast: 900-999 (10%)
    fn create_window_schedule(max_iters: usize) -> Vec<AdaptationWindow> {
        // Pre-allocate with reasonable capacity to avoid repeated allocations
        let mut schedule = Vec::with_capacity(15); // Typically need ~10-15 windows

        // Stan uses 15% initial fast, 75% slow, 10% final fast
        let initial_fast_iters = (max_iters as f64 * 0.15).round() as usize;
        let final_fast_iters = (max_iters as f64 * 0.10).round() as usize;
        let slow_iters = max_iters
            .saturating_sub(initial_fast_iters)
            .saturating_sub(final_fast_iters);

        // Initial fast adaptation (15% of iterations)
        schedule.push(AdaptationWindow {
            window_type: WindowType::Fast,
            start_iter: 0,
            end_iter: initial_fast_iters.min(max_iters),
            adapt_step_size: true,
            adapt_mass_matrix: false,
        });

        if max_iters <= initial_fast_iters {
            return schedule;
        }

        // Slow adaptation windows with doubling intervals
        // Stan uses: base window 25, then 50, 100, 200, 400, etc.
        let mut current_iter = initial_fast_iters;
        let slow_end = initial_fast_iters.saturating_add(slow_iters);

        // Use doubling window sizes: 25, 50, 100, 200, 400, ...
        for power in 0..10 {
            // 10 iterations is more than enough (25 * 2^9 = 12,800)
            if current_iter >= slow_end {
                break;
            }

            let base_size = 25;
            let window_size = (base_size << power).min(slow_end.saturating_sub(current_iter));

            if window_size == 0 {
                break;
            }

            let end_iter = current_iter.saturating_add(window_size).min(slow_end);

            schedule.push(AdaptationWindow {
                window_type: WindowType::Slow,
                start_iter: current_iter,
                end_iter,
                adapt_step_size: true, // Stan adapts step size in slow windows too
                adapt_mass_matrix: true,
            });

            current_iter = end_iter;
        }

        // Final fast adaptation (10% of iterations)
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

        // Progress through initial fast window (iterations 0-149)
        for i in 0..150 {
            adapter.update_iteration();
            if i < 149 {
                // iterations 0-148 should not advance
                assert!(!adapter.should_advance_window());
            }
        }

        // After 150 iterations, should be ready to advance to slow window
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
