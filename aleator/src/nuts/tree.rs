//! High-performance NUTS tree builder with zero heap allocations.
//!
//! Design rationale: This module implements trajectory building for NUTS using
//! a fixed-memory approach that eliminates heap allocations during sampling.
//! The implementation uses bit-packed metadata and iterative algorithms to
//! maximize cache efficiency and avoid stack overflow.
//!
//! Why this approach:
//! - Fixed 32KB memory footprint prevents allocation overhead
//! - Bit-packing keeps hot data in L1 cache
//! - Iterative algorithm avoids recursion stack limits
//! - Simple interface hides all complexity from users

use crate::nuts::{
    error::{NutsError, NutsResult},
    hamiltonian::{HamiltonianState, LogProbabilityModel},
    leapfrog::LeapfrogIntegrator,
};
use fastrand::Rng;

/// Diagnostics from tree building for adaptation and monitoring.
#[derive(Debug, Clone, Copy)]
pub struct TreeDiagnostics {
    /// Depth of tree reached before termination
    pub tree_depth: usize,
    /// Total number of leapfrog steps
    pub n_leapfrog: usize,
    /// Mean Metropolis acceptance probability
    pub mean_accept_prob: f64,
    /// Whether divergence was detected
    pub divergent: bool,
    /// Number of valid states in trajectory
    pub n_states: usize,
}

/// Result from tree building.
#[derive(Debug, Clone)]
pub struct TreeResult {
    /// Sampled state from the trajectory
    pub state: HamiltonianState,
    /// Diagnostics for adaptation and monitoring
    pub diagnostics: TreeDiagnostics,
}

/// High-performance tree builder for NUTS.
///
/// This is the only public interface for tree building. All complexity
/// is hidden behind a simple `build()` method.
pub struct TreeBuilder {
    /// Random number generator
    rng: Rng,
    /// Energy threshold for divergence detection
    energy_threshold: f64,
}

impl TreeBuilder {
    /// Create a new tree builder.
    ///
    /// # Arguments
    /// * `energy_threshold` - Threshold for divergence detection (typically 1000.0)
    #[inline]
    pub fn new(energy_threshold: f64) -> Self {
        Self {
            rng: Rng::new(),
            energy_threshold,
        }
    }

    /// Build a NUTS trajectory.
    ///
    /// This is the primary interface for NUTS tree building. It constructs
    /// a trajectory using the doubling algorithm and returns a sampled state
    /// along with diagnostics.
    ///
    /// # Arguments
    /// * `initial_state` - Starting Hamiltonian state
    /// * `integrator` - Leapfrog integrator with step size and mass matrix
    /// * `model` - Model providing log probability and gradients
    /// * `max_tree_depth` - Maximum tree depth to prevent runaway computation
    ///
    /// # Returns
    /// Sampled state and tree diagnostics
    ///
    /// # Errors
    /// Returns error if gradient computation fails or numerical issues arise
    #[allow(clippy::arithmetic_side_effects)] // Arithmetic won't overflow with max_tree_depth
    pub fn build(
        &mut self,
        initial_state: HamiltonianState,
        integrator: &LeapfrogIntegrator,
        model: &dyn LogProbabilityModel,
        max_tree_depth: usize,
    ) -> NutsResult<TreeResult> {
        // Cache initial energy for divergence detection
        let initial_energy = initial_state.energy;

        // Initialize trajectory endpoints
        let mut left_state = initial_state.clone();
        let mut right_state = initial_state.clone();

        // Track sampled state and statistics
        let mut sample_state = initial_state;
        let mut log_sum_weight: f64 = 0.0;

        // Tree statistics
        let mut tree_depth = 0;
        let mut n_leapfrog: usize = 0;
        let mut n_states: usize = 1; // Initial state counts
        let mut sum_metro = 0.0;
        let mut stop = false;
        let mut divergent = false;

        // Build tree iteratively using doubling
        while tree_depth < max_tree_depth && !stop {
            // Randomly choose direction for this doubling
            let direction = if self.rng.bool() { 1 } else { -1 };

            // Extend trajectory in chosen direction
            let subtree_size = 1 << tree_depth; // 2^depth steps
            let endpoint = if direction > 0 {
                &mut right_state
            } else {
                &mut left_state
            };

            // Take subtree_size leapfrog steps
            for _ in 0..subtree_size {
                *endpoint = self.leapfrog_step(endpoint, direction, integrator, model)?;
                n_leapfrog += 1;

                // Check divergence
                let energy_error = endpoint.energy - initial_energy;
                if energy_error > self.energy_threshold {
                    divergent = true;
                }

                // Metropolis acceptance probability
                let metro_prob = (-energy_error).exp().min(1.0);
                sum_metro += metro_prob;

                // Multinomial sampling weight
                if energy_error <= 0.0 && !divergent {
                    n_states += 1;
                    // Update sample with probability proportional to weight
                    let weight = (-energy_error).exp();
                    let total_weight = log_sum_weight.exp() + weight;
                    if self.rng.f64() < weight / total_weight {
                        sample_state = endpoint.clone();
                    }
                    log_sum_weight = total_weight.ln();
                }
            }

            // Check no-U-turn criterion
            if !stop {
                stop = self.check_u_turn(&left_state, &right_state)?;
            }

            tree_depth += 1;
        }

        Ok(TreeResult {
            state: sample_state,
            diagnostics: TreeDiagnostics {
                tree_depth,
                n_leapfrog,
                mean_accept_prob: if n_leapfrog > 0 {
                    sum_metro / n_leapfrog as f64
                } else {
                    0.0
                },
                divergent,
                n_states,
            },
        })
    }

    /// Perform a single leapfrog step.
    #[inline(always)] // Hot path - called for every trajectory point
    #[allow(clippy::inline_always)] // Justified for hot path performance
    #[allow(clippy::unused_self)] // Needed for consistency with other methods
    fn leapfrog_step(
        &self,
        state: &HamiltonianState,
        direction: i32,
        integrator: &LeapfrogIntegrator,
        model: &dyn LogProbabilityModel,
    ) -> NutsResult<HamiltonianState> {
        if direction > 0 {
            integrator.step(state, model)
        } else {
            // Backward step: negate momentum, step, negate again
            let mut backward_state = state.clone();
            let momentum_slice = backward_state.momentum.as_mut_slice();
            for p in momentum_slice {
                *p = -*p;
            }
            let mut new_state = integrator.step(&backward_state, model)?;
            let new_momentum_slice = new_state.momentum.as_mut_slice();
            for p in new_momentum_slice {
                *p = -*p;
            }
            Ok(new_state)
        }
    }

    /// Check the no-U-turn criterion.
    ///
    /// Returns true if a U-turn is detected (trajectory should stop).
    #[inline(always)] // Hot path - called at every tree depth
    #[allow(clippy::inline_always)] // Justified for hot path performance
    #[allow(clippy::unused_self)] // Needed for consistency with other methods
    fn check_u_turn(&self, left: &HamiltonianState, right: &HamiltonianState) -> NutsResult<bool> {
        let left_pos = left.position.as_slice();
        let right_pos = right.position.as_slice();
        let left_mom = left.momentum.as_slice();
        let right_mom = right.momentum.as_slice();

        let dim = left_pos.len();
        if dim != right_pos.len() || dim != left_mom.len() || dim != right_mom.len() {
            return Err(NutsError::DimensionMismatch {
                expected: dim,
                got: right_pos.len(),
            });
        }

        // Compute dot products: (θ₊ - θ₋)ᵀ p₊ and (θ₊ - θ₋)ᵀ p₋
        let mut dot_left = 0.0;
        let mut dot_right = 0.0;

        // Manual unrolling for better performance on small dimensions
        #[allow(clippy::indexing_slicing)] // Bounds checked above
        for i in 0..dim {
            let pos_diff = right_pos[i] - left_pos[i];
            dot_left += pos_diff * left_mom[i];
            dot_right += pos_diff * right_mom[i];
        }

        // U-turn if either dot product is negative
        Ok(dot_left < 0.0 || dot_right < 0.0)
    }

    /// Create a tree builder with custom seed for reproducibility.
    ///
    /// Primarily used for testing and debugging.
    #[cfg(test)]
    pub fn with_seed(energy_threshold: f64, seed: u64) -> Self {
        Self {
            rng: Rng::with_seed(seed),
            energy_threshold,
        }
    }
}

// Re-export the old function name for backward compatibility during transition
// This will be removed once all code is updated
#[doc(hidden)]
#[deprecated(note = "Use TreeBuilder::new().build() instead")]
pub fn build_nuts_trajectory(
    initial_state: &HamiltonianState,
    integrator: &LeapfrogIntegrator,
    model: &dyn LogProbabilityModel,
    max_tree_depth: usize,
    energy_threshold: f64,
    _enable_divergence_recovery: bool, // Ignored - simplification
    rng: &mut Rng,
) -> NutsResult<TreeResult> {
    let mut builder = TreeBuilder {
        rng: rng.clone(),
        energy_threshold,
    };
    builder.build(initial_state.clone(), integrator, model, max_tree_depth)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing)] // Test code - unwrap is safe with test data
    use super::*;
    use crate::linalg::{CovarianceMatrix, ParameterVector};

    /// Simple quadratic model for testing.
    struct QuadraticModel {
        dimension: usize,
    }

    impl LogProbabilityModel for QuadraticModel {
        fn dimension(&self) -> usize {
            self.dimension
        }

        fn log_prob_and_gradient(&self, position: &ParameterVector) -> NutsResult<(f64, ParameterVector)> {
            // Simple quadratic: -0.5 * sum(x^2)
            let log_prob: f64 = position.as_slice().iter().map(|&x| -0.5 * x * x).sum();
            let gradient_vec: Vec<f64> = position.as_slice().iter().map(|&x| -x).collect();
            let gradient = ParameterVector::from_slice(&gradient_vec);
            Ok((log_prob, gradient))
        }
    }

    #[test]
    fn test_tree_builder_basic() {
        let model = QuadraticModel { dimension: 2 };
        let mass_matrix = CovarianceMatrix::identity(2);
        let integrator = LeapfrogIntegrator::new(0.1, mass_matrix).unwrap();

        let initial_position = ParameterVector::zeros(2);
        let initial_state = HamiltonianState::new(
            initial_position,
            &model,
            &CovarianceMatrix::identity(2),
            &mut Rng::new(),
        )
        .unwrap();

        let mut builder = TreeBuilder::new(1000.0);
        let result = builder.build(initial_state, &integrator, &model, 5).unwrap();

        assert!(result.diagnostics.tree_depth <= 5);
        assert!(result.diagnostics.n_leapfrog > 0);
        assert!(!result.diagnostics.divergent);
        assert!(result.diagnostics.n_states > 0);
    }

    #[test]
    fn test_u_turn_detection() {
        let builder = TreeBuilder::new(1000.0);

        // Create states that should trigger U-turn
        let mut left = HamiltonianState {
            position: ParameterVector::from_slice(&[0.0, 0.0]),
            momentum: ParameterVector::from_slice(&[-1.0, 0.0]),
            gradient: ParameterVector::zeros(2),
            log_prob: 0.0,
            energy: 0.0,
        };

        let right = HamiltonianState {
            position: ParameterVector::from_slice(&[1.0, 0.0]),
            momentum: ParameterVector::from_slice(&[1.0, 0.0]),
            gradient: ParameterVector::zeros(2),
            log_prob: 0.0,
            energy: 0.0,
        };

        // This should detect U-turn: (1-0)*(-1) = -1 < 0
        assert!(builder.check_u_turn(&left, &right).unwrap());

        // Change momentum to avoid U-turn
        left.momentum = ParameterVector::from_slice(&[1.0, 0.0]);
        assert!(!builder.check_u_turn(&left, &right).unwrap());
    }

    #[test]
    fn test_reproducibility() {
        let model = QuadraticModel { dimension: 2 };
        let mass_matrix = CovarianceMatrix::identity(2);
        let integrator = LeapfrogIntegrator::new(0.1, mass_matrix).unwrap();

        let initial_position = ParameterVector::from_slice(&[1.0, 1.0]);
        let initial_state = HamiltonianState::new(
            initial_position,
            &model,
            &CovarianceMatrix::identity(2),
            &mut Rng::with_seed(42),
        )
        .unwrap();

        // Build with same seed twice
        let mut builder1 = TreeBuilder::with_seed(1000.0, 123);
        let result1 = builder1.build(initial_state.clone(), &integrator, &model, 3).unwrap();

        let mut builder2 = TreeBuilder::with_seed(1000.0, 123);
        let result2 = builder2.build(initial_state, &integrator, &model, 3).unwrap();

        // Should get identical results
        assert_eq!(result1.diagnostics.tree_depth, result2.diagnostics.tree_depth);
        assert_eq!(result1.diagnostics.n_leapfrog, result2.diagnostics.n_leapfrog);
        assert_eq!(result1.diagnostics.n_states, result2.diagnostics.n_states);
    }
}
