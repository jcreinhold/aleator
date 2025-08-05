//! Binary tree building for NUTS trajectory exploration.
//!
//! This module implements the core NUTS tree-building algorithm that recursively
//! constructs a binary tree of trajectory points until the no-U-turn criterion
//! is satisfied. The tree structure enables efficient trajectory exploration
//! while maintaining detailed balance.
//!
//! ## Mathematical Foundation
//!
//! The NUTS algorithm builds a balanced binary tree of trajectory points:
//! ```text
//! Tree depth d contains 2^d trajectory segments
//! Each segment represents L leapfrog steps
//! Total trajectory length: 2^d * L steps
//! ```
//!
//! ## No-U-Turn Criterion
//!
//! A trajectory exhibits a U-turn when:
//! ```text
//! (θ₊ - θ₋)ᵀ p₊ < 0  OR  (θ₊ - θ₋)ᵀ p₋ < 0
//! ```
//! where θ₊, p₊ are rightmost states and θ₋, p₋ are leftmost states.
//!
//! ## Key Properties
//!
//! - **Multinomial sampling**: Each valid trajectory point can be selected
//! - **Detailed balance**: Tree construction preserves detailed balance
//! - **Automatic termination**: Stops when trajectory starts to double back
//! - **Efficient**: O(log L) tree operations for L-step trajectories

use crate::nuts::{
    error::{NutsError, NutsResult},
    hamiltonian::{HamiltonianState, LogProbabilityModel},
    leapfrog::LeapfrogIntegrator,
};
use fastrand::Rng;
use tracing::{debug, instrument, trace, warn};

/// Compute log(exp(a) + exp(b)) in a numerically stable way.
///
/// This is essential for combining weights in log space without overflow/underflow.
fn log_sum_exp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        b
    } else if b == f64::NEG_INFINITY {
        a
    } else {
        let max = a.max(b);
        let sum = (a - max).exp() + (b - max).exp();
        max + sum.ln()
    }
}

/// Node in the NUTS binary tree representing a trajectory segment.
///
/// Each node represents a contiguous trajectory segment with known
/// endpoints and statistical properties for efficient sampling.
#[derive(Debug, Clone)]
pub struct TreeNode {
    /// Leftmost state of this trajectory segment
    pub left_state: HamiltonianState,
    /// Rightmost state of this trajectory segment
    pub right_state: HamiltonianState,
    /// Number of valid states in this segment for multinomial sampling
    pub num_states: usize,
    /// Sum of slice sampling weights for this segment
    pub sum_slice_weight: f64,
    /// Log sum of weights for multinomial sampling (log of sum(exp(-energy)))
    pub log_sum_weight: f64,
    /// Representative state for potential sampling (with slice weight)
    pub sample_state: HamiltonianState,
    /// Slice sampling weight for the sample state
    pub sample_slice_weight: f64,
    /// Whether this segment contains any divergent trajectories
    pub has_divergence: bool,
    /// Maximum depth reached in tree construction
    pub tree_depth: usize,
    /// Total number of leapfrog steps taken
    pub n_leapfrog: usize,
    /// Sum of Metropolis acceptance probabilities for step size adaptation
    pub sum_metropolis_prob: f64,
    /// Sum of absolute energy errors for diagnostics
    pub sum_energy_error: f64,
}

impl TreeNode {
    /// Create a divergent single-state tree node.
    ///
    /// This is used when divergence recovery fails to signal that
    /// this trajectory segment should not be used for sampling.
    pub fn divergent_state(state: HamiltonianState) -> Self {
        Self {
            left_state: state.clone(),
            right_state: state.clone(),
            num_states: 0, // No valid states
            sum_slice_weight: 0.0,
            log_sum_weight: f64::NEG_INFINITY,
            sample_state: state,
            sample_slice_weight: 0.0,
            has_divergence: true,
            tree_depth: 0,
            n_leapfrog: 1,
            sum_metropolis_prob: 0.0,
            sum_energy_error: 0.0,
        }
    }

    /// Create a single-state tree node.
    ///
    /// This is the base case for tree recursion, representing a single
    /// Hamiltonian state as both left and right endpoints.
    ///
    /// # Arguments
    ///
    /// * `state` - The Hamiltonian state for this leaf node
    /// * `slice_weight` - Slice sampling weight for this state (0 if slice criterion not satisfied)
    /// * `initial_energy` - Energy at trajectory start for divergence detection
    /// * `energy_threshold` - Threshold for divergence detection
    ///
    /// # Returns
    ///
    /// New tree node representing a single state
    pub fn single_state(
        state: HamiltonianState,
        slice_weight: f64,
        initial_energy: f64,
        energy_threshold: f64,
    ) -> Self {
        let has_divergence = state.is_divergent(initial_energy, energy_threshold);

        // For multinomial sampling, weight = exp(initial_energy - current_energy)
        // In log space: log_weight = initial_energy - current_energy
        let log_weight = initial_energy - state.energy;

        // Calculate Metropolis acceptance probability for step size adaptation
        let energy_diff = state.energy - initial_energy;
        let metropolis_prob = if energy_diff.is_finite() {
            // Standard Metropolis acceptance: min(1, exp(-ΔE))
            // Clamp energy difference to prevent numerical overflow in exp()
            let clamped_diff = energy_diff.clamp(-100.0, 100.0);
            (-clamped_diff).exp().min(1.0)
        } else {
            // Non-finite energy difference means numerical issues
            0.0
        };

        let energy_error = energy_diff.abs();

        trace!(
            energy = %state.energy,
            initial_energy = %initial_energy,
            energy_diff = %energy_diff,
            metropolis_prob = %metropolis_prob,
            has_divergence = %has_divergence,
            "Calculated Metropolis acceptance for single state"
        );

        if has_divergence {
            // Divergent states get zero weight but still count for adaptation
            Self {
                left_state: state.clone(),
                right_state: state.clone(),
                num_states: 0,
                sum_slice_weight: 0.0,
                log_sum_weight: f64::NEG_INFINITY, // log(0) = -inf
                sample_state: state,
                sample_slice_weight: 0.0,
                has_divergence,
                tree_depth: 0,
                n_leapfrog: 1,
                sum_metropolis_prob: metropolis_prob,
                sum_energy_error: energy_error,
            }
        } else {
            Self {
                left_state: state.clone(),
                right_state: state.clone(),
                num_states: 1,
                sum_slice_weight: slice_weight,
                log_sum_weight: log_weight,
                sample_state: state,
                sample_slice_weight: slice_weight,
                has_divergence: false,
                tree_depth: 0,
                n_leapfrog: 1,
                sum_metropolis_prob: metropolis_prob,
                sum_energy_error: energy_error,
            }
        }
    }

    /// Combine two tree nodes into a parent node.
    ///
    /// This implements the recursive combination step of the NUTS algorithm,
    /// merging two trajectory segments while preserving sampling properties.
    ///
    /// # Arguments
    ///
    /// * `left` - Left child trajectory segment
    /// * `right` - Right child trajectory segment
    /// * `rng` - Random number generator for multinomial sampling
    ///
    /// # Returns
    ///
    /// Combined tree node representing both segments
    ///
    /// # Errors
    ///
    /// Returns error if multinomial sampling fails
    pub fn combine(left: Self, right: Self, rng: &mut Rng) -> NutsResult<Self> {
        // Combined endpoints
        let left_state = left.left_state;
        let right_state = right.right_state;

        // Aggregate statistics
        let num_states = left.num_states.saturating_add(right.num_states);
        let sum_slice_weight = left.sum_slice_weight + right.sum_slice_weight;
        let has_divergence = left.has_divergence || right.has_divergence;
        let n_leapfrog = left.n_leapfrog.saturating_add(right.n_leapfrog);
        let sum_metropolis_prob = left.sum_metropolis_prob + right.sum_metropolis_prob;
        let sum_energy_error = left.sum_energy_error + right.sum_energy_error;

        // Compute log-sum-exp of weights for numerical stability
        let log_sum_weight = log_sum_exp(left.log_sum_weight, right.log_sum_weight);

        // Multinomial sampling: choose sample state proportional to weight
        let (sample_state, sample_slice_weight) = if log_sum_weight == f64::NEG_INFINITY {
            // No valid states to sample from, use left by default
            (left.sample_state, left.sample_slice_weight)
        } else {
            // Probability of choosing right segment using log-space arithmetic
            // P(right) = exp(log_weight_right - log_sum_weight)
            let right_prob = (right.log_sum_weight - log_sum_weight).exp();

            if rng.f64() < right_prob {
                (right.sample_state, right.sample_slice_weight)
            } else {
                (left.sample_state, left.sample_slice_weight)
            }
        };

        Ok(Self {
            left_state,
            right_state,
            num_states,
            sum_slice_weight,
            log_sum_weight,
            sample_state,
            sample_slice_weight,
            has_divergence,
            tree_depth: left.tree_depth.max(right.tree_depth), // Track maximum depth
            n_leapfrog,
            sum_metropolis_prob,
            sum_energy_error,
        })
    }

    /// Check if this trajectory segment satisfies the no-U-turn criterion.
    ///
    /// The no-U-turn criterion prevents the trajectory from doubling back
    /// by checking momentum alignment with position differences.
    ///
    /// # Returns
    ///
    /// `true` if a U-turn is detected (trajectory should terminate)
    ///
    /// # Errors
    ///
    /// Returns error if dimension mismatch occurs
    pub fn has_u_turn(&self) -> NutsResult<bool> {
        // Check both directions of the no-U-turn criterion:
        // (θ₊ - θ₋)ᵀ p₊ < 0  OR  (θ₊ - θ₋)ᵀ p₋ < 0

        let left_pos = &self.left_state.position;
        let right_pos = &self.right_state.position;
        let left_mom = &self.left_state.momentum;
        let right_mom = &self.right_state.momentum;

        if left_pos.dim() != right_pos.dim() || left_pos.dim() != left_mom.dim() {
            return Err(NutsError::DimensionMismatch {
                expected: left_pos.dim(),
                got: right_pos.dim(),
            });
        }

        // Compute position difference: θ₊ - θ₋
        let mut pos_diff_dot_left_mom = 0.0;
        let mut pos_diff_dot_right_mom = 0.0;

        for i in 0..left_pos.dim() {
            let pos_diff = right_pos.as_slice().get(i).copied().unwrap_or(0.0)
                - left_pos.as_slice().get(i).copied().unwrap_or(0.0);
            pos_diff_dot_left_mom += pos_diff * left_mom.as_slice().get(i).copied().unwrap_or(0.0);
            pos_diff_dot_right_mom += pos_diff * right_mom.as_slice().get(i).copied().unwrap_or(0.0);
        }

        // U-turn criterion: either dot product is negative
        let has_u_turn = pos_diff_dot_left_mom < 0.0 || pos_diff_dot_right_mom < 0.0;

        trace!(
            pos_diff_dot_left_mom = %pos_diff_dot_left_mom,
            pos_diff_dot_right_mom = %pos_diff_dot_right_mom,
            has_u_turn = %has_u_turn,
            "U-turn check completed"
        );

        Ok(has_u_turn)
    }

    /// Check if this node is viable for continued tree building.
    ///
    /// A node is viable if it contains valid states and no U-turn is detected.
    ///
    /// # Returns
    ///
    /// `true` if tree building can continue from this node
    ///
    /// # Errors
    ///
    /// Returns error if U-turn check fails
    pub fn is_viable(&self) -> NutsResult<bool> {
        if self.num_states == 0 {
            trace!("Node not viable: no valid states");
            return Ok(false);
        }

        // Check for severe divergence - if all states have very low weight
        // This indicates numerical instability
        if self.has_divergence && self.sum_slice_weight < 1e-10 {
            trace!("Node not viable: divergence with very low acceptance probability");
            return Ok(false);
        }

        // Check for U-turn
        let has_u_turn = self.has_u_turn()?;
        let viable = !has_u_turn;

        trace!(
            num_states = %self.num_states,
            sum_slice_weight = %self.sum_slice_weight,
            has_u_turn = %has_u_turn,
            viable = %viable,
            "Node viability check"
        );

        Ok(viable)
    }

    /// Get the effective sample size of this trajectory segment.
    ///
    /// This provides a metric for the quality of the trajectory segment
    /// based on acceptance probabilities.
    ///
    /// # Returns
    ///
    /// Effective sample size approximation
    pub fn effective_sample_size(&self) -> f64 {
        if self.sum_slice_weight <= 0.0 {
            0.0
        } else {
            // Rough approximation: ESS ≈ (sum α)² / sum(α²)
            // For now, use simplified version
            self.sum_slice_weight.min(self.num_states as f64)
        }
    }
}

/// NUTS tree builder for trajectory exploration.
///
/// This implements the recursive binary tree construction algorithm
/// that forms the core of NUTS sampling.
#[derive(Debug)]
pub struct NutsTreeBuilder {
    /// Maximum tree depth to prevent infinite loops
    max_depth: usize,
    /// Energy threshold for divergence detection
    energy_threshold: f64,
    /// Initial energy for divergence comparisons
    initial_energy: f64,
    /// Whether to enable divergence recovery attempts
    enable_divergence_recovery: bool,
}

impl NutsTreeBuilder {
    /// Create new tree builder with specified limits.
    ///
    /// # Arguments
    ///
    /// * `max_depth` - Maximum tree depth (typically 10-15)
    /// * `energy_threshold` - Divergence detection threshold (typically 1000)
    /// * `initial_energy` - Starting energy for trajectory
    ///
    /// # Returns
    ///
    /// New tree builder instance
    pub const fn new(max_depth: usize, energy_threshold: f64, initial_energy: f64) -> Self {
        Self {
            max_depth,
            energy_threshold,
            initial_energy,
            enable_divergence_recovery: false, // Default off for backward compatibility
        }
    }

    /// Create new tree builder with divergence recovery enabled.
    pub const fn with_divergence_recovery(max_depth: usize, energy_threshold: f64, initial_energy: f64) -> Self {
        Self {
            max_depth,
            energy_threshold,
            initial_energy,
            enable_divergence_recovery: true,
        }
    }

    /// Build NUTS tree starting from initial state.
    ///
    /// This is the main entry point for NUTS tree construction, implementing
    /// the recursive algorithm from Hoffman & Gelman (2014).
    ///
    /// # Arguments
    ///
    /// * `initial_state` - Starting Hamiltonian state
    /// * `direction` - Tree building direction (+1 or -1)
    /// * `integrator` - Leapfrog integrator for dynamics
    /// * `model` - Log-probability model for gradient computation
    /// * `rng` - Random number generator
    ///
    /// # Returns
    ///
    /// Tree node representing the complete trajectory, or error if failed
    ///
    /// # Errors
    ///
    /// Returns error if tree building fails or maximum depth exceeded
    #[instrument(level = "debug", skip(self, initial_state, integrator, model, rng))]
    pub fn build_tree(
        &self,
        initial_state: &HamiltonianState,
        direction: i32,
        integrator: &LeapfrogIntegrator,
        model: &dyn LogProbabilityModel,
        rng: &mut Rng,
    ) -> NutsResult<TreeNode> {
        debug!(direction, "Starting NUTS tree building");

        // Start recursion at depth 0
        self.build_tree_recursive(initial_state, direction, 0, integrator, model, rng)
    }

    /// Recursive tree building implementation.
    ///
    /// This implements the core recursive algorithm that builds the binary tree
    /// of trajectory points, automatically terminating on U-turns or divergences.
    ///
    /// # Arguments
    ///
    /// * `state` - Current Hamiltonian state
    /// * `direction` - Building direction (+1 forward, -1 backward)
    /// * `depth` - Current tree depth
    /// * `integrator` - Leapfrog integrator
    /// * `model` - Probability model
    /// * `rng` - Random generator
    ///
    /// # Returns
    ///
    /// Tree node for this recursive call
    ///
    /// # Errors
    ///
    /// Returns error if integration fails or limits exceeded
    #[instrument(level = "trace", skip(self, state, integrator, model, rng))]
    fn build_tree_recursive(
        &self,
        state: &HamiltonianState,
        direction: i32,
        depth: usize,
        integrator: &LeapfrogIntegrator,
        model: &dyn LogProbabilityModel,
        rng: &mut Rng,
    ) -> NutsResult<TreeNode> {
        trace!(depth, direction, "Recursive tree building step");

        // Base case: maximum depth reached
        if depth >= self.max_depth {
            trace!("Maximum tree depth reached");
            return Err(NutsError::MaxTreeDepthExceeded {
                max_depth: self.max_depth,
            });
        }

        // Base case: single leapfrog step (depth 0)
        if depth == 0 {
            // Try integration with recovery on divergence if enabled
            let next_state = if self.enable_divergence_recovery {
                match self.try_leapfrog_with_recovery(state, direction, integrator, model) {
                    Ok(state) => state,
                    Err(e) => {
                        debug!("Divergence recovery failed: {}", e);
                        // Return a divergent single-state node
                        return Ok(TreeNode::divergent_state(state.clone()));
                    }
                }
            } else {
                // Original behavior - no recovery
                if direction > 0 {
                    integrator.step(state, model)?
                } else {
                    integrator.integrate_backward(state, 1, model)?
                }
            };

            // Compute slice sampling weight relative to initial energy
            let energy_diff_from_initial = next_state.energy - self.initial_energy;
            let slice_weight = if energy_diff_from_initial < 0.0 {
                1.0 // Energy decreased from initial
            } else {
                (-energy_diff_from_initial).exp() // Standard Metropolis probability
            };

            trace!(
                energy_diff_from_initial = %energy_diff_from_initial,
                slice_weight = %slice_weight,
                new_energy = %next_state.energy,
                initial_energy = %self.initial_energy,
                log_weight = %(self.initial_energy - next_state.energy),
                "Created leaf node with single leapfrog step"
            );

            return Ok(TreeNode::single_state(
                next_state,
                slice_weight,
                self.initial_energy,
                self.energy_threshold,
            ));
        }

        // Recursive case: build left and right subtrees
        let left_subtree =
            self.build_tree_recursive(state, direction, depth.saturating_sub(1), integrator, model, rng)?;

        // Always try to build right subtree, even if left isn't viable
        // This allows for more exploration

        // Choose the appropriate state for right subtree building
        // Always use the boundary state that connects the subtrees
        let right_start_state = if direction > 0 {
            &left_subtree.right_state // Forward: start from rightmost of left
        } else {
            &left_subtree.left_state // Backward: start from leftmost of left
        };

        let right_subtree = self.build_tree_recursive(
            right_start_state,
            direction,
            depth.saturating_sub(1),
            integrator,
            model,
            rng,
        )?;

        // Combine subtrees
        let combined = if direction > 0 {
            TreeNode::combine(left_subtree, right_subtree, rng)?
        } else {
            TreeNode::combine(right_subtree, left_subtree, rng)?
        };

        trace!(
            depth = %depth,
            num_states = %combined.num_states,
            sum_slice_weight = %combined.sum_slice_weight,
            has_divergence = %combined.has_divergence,
            n_leapfrog = %combined.n_leapfrog,
            "Combined subtrees"
        );

        Ok(combined)
    }

    /// Try leapfrog integration with recovery on divergence.
    fn try_leapfrog_with_recovery(
        &self,
        state: &HamiltonianState,
        direction: i32,
        integrator: &LeapfrogIntegrator,
        model: &dyn LogProbabilityModel,
    ) -> NutsResult<HamiltonianState> {
        // First attempt with normal step size
        let result = if direction > 0 {
            integrator.step(state, model)
        } else {
            integrator.integrate_backward(state, 1, model)
        };

        match result {
            Ok(next_state) => {
                // Check for divergence
                if next_state.is_divergent(self.initial_energy, self.energy_threshold) {
                    debug!(
                        "Divergence detected: energy {} -> {}, attempting recovery",
                        self.initial_energy, next_state.energy
                    );
                    // Try recovery with smaller step size
                    self.attempt_divergence_recovery(state, direction, integrator, model)
                } else {
                    Ok(next_state)
                }
            }
            Err(_) => {
                debug!("Model evaluation failed, attempting recovery");
                // Model evaluation failed, try recovery
                self.attempt_divergence_recovery(state, direction, integrator, model)
            }
        }
    }

    /// Attempt divergence recovery by trying smaller step sizes.
    fn attempt_divergence_recovery(
        &self,
        state: &HamiltonianState,
        direction: i32,
        integrator: &LeapfrogIntegrator,
        model: &dyn LogProbabilityModel,
    ) -> NutsResult<HamiltonianState> {
        let recovery_factors = [0.5, 0.25, 0.1]; // Try progressively smaller steps

        for factor in &recovery_factors {
            // Create temporary integrator with smaller step size
            let temp_step_size = integrator.step_size() * factor;
            let temp_integrator = LeapfrogIntegrator::new(temp_step_size, integrator.mass_matrix().clone())?;

            let result = if direction > 0 {
                temp_integrator.step(state, model)
            } else {
                temp_integrator.integrate_backward(state, 1, model)
            };

            if let Ok(next_state) = result {
                if !next_state.is_divergent(self.initial_energy, self.energy_threshold) {
                    debug!("Divergence recovery succeeded with step size factor {}", factor);
                    return Ok(next_state);
                }
            }
        }

        Err(NutsError::DivergenceRecoveryFailed)
    }
}

/// Build a complete NUTS trajectory using doubling procedure.
///
/// This function implements the main NUTS sampling step, building trees
/// in both directions until termination criteria are met.
///
/// # Arguments
///
/// * `initial_state` - Starting point for trajectory
/// * `integrator` - Leapfrog integrator for dynamics
/// * `model` - Probability model for gradients
/// * `max_depth` - Maximum tree depth
/// * `energy_threshold` - Divergence detection threshold
/// * `enable_divergence_recovery` - Whether to attempt recovery on divergences
/// * `rng` - Random number generator
///
/// # Returns
///
/// Tree node representing complete bidirectional trajectory
///
/// # Errors
///
/// Returns error if tree building fails
#[instrument(level = "debug", skip(initial_state, integrator, model, rng))]
pub fn build_nuts_trajectory(
    initial_state: &HamiltonianState,
    integrator: &LeapfrogIntegrator,
    model: &dyn LogProbabilityModel,
    max_depth: usize,
    energy_threshold: f64,
    enable_divergence_recovery: bool,
    rng: &mut Rng,
) -> NutsResult<TreeNode> {
    debug!("Building complete NUTS trajectory");

    let builder = if enable_divergence_recovery {
        NutsTreeBuilder::with_divergence_recovery(max_depth, energy_threshold, initial_state.energy)
    } else {
        NutsTreeBuilder::new(max_depth, energy_threshold, initial_state.energy)
    };

    // Start with single state
    // The initial state represents our starting position, not a leapfrog step
    let slice_weight = 1.0; // Initial state has slice weight 1
    let mut current_tree = TreeNode {
        left_state: initial_state.clone(),
        right_state: initial_state.clone(),
        num_states: 1,
        sum_slice_weight: slice_weight,
        log_sum_weight: 0.0, // log(1) = 0
        sample_state: initial_state.clone(),
        sample_slice_weight: slice_weight,
        has_divergence: false,
        tree_depth: 0,
        n_leapfrog: 0,            // Initial state is NOT a leapfrog step
        sum_metropolis_prob: 0.0, // No Metropolis acceptance yet
        sum_energy_error: 0.0,
    };

    // Build trees in both directions using doubling
    for depth in 1..=max_depth {
        trace!(depth, "Building tree at depth {}", depth);

        // Randomly choose direction for this depth
        let direction = if rng.bool() { 1 } else { -1 };

        // Build tree in chosen direction
        let mut new_subtree = if direction > 0 {
            builder.build_tree_recursive(
                &current_tree.right_state,
                direction,
                depth.saturating_sub(1),
                integrator,
                model,
                rng,
            )?
        } else {
            builder.build_tree_recursive(
                &current_tree.left_state,
                direction,
                depth.saturating_sub(1),
                integrator,
                model,
                rng,
            )?
        };

        // Update subtree depth to current depth
        new_subtree.tree_depth = depth;

        // Check if new subtree is viable
        if !new_subtree.is_viable()? {
            debug!(
                depth = %depth,
                subtree_num_states = %new_subtree.num_states,
                subtree_has_divergence = %new_subtree.has_divergence,
                "New subtree not viable, stopping"
            );
            break;
        }

        // Combine with existing tree
        current_tree = if direction > 0 {
            TreeNode::combine(current_tree, new_subtree, rng)?
        } else {
            TreeNode::combine(new_subtree, current_tree, rng)?
        };

        // Update combined tree depth
        current_tree.tree_depth = depth;

        // Check combined tree for U-turn
        if !current_tree.is_viable()? {
            debug!(
                depth = %depth,
                tree_num_states = %current_tree.num_states,
                tree_has_divergence = %current_tree.has_divergence,
                "Combined tree not viable, stopping"
            );
            break;
        }

        debug!(
            depth,
            num_states = current_tree.num_states,
            ess = current_tree.effective_sample_size(),
            "Completed tree building at depth"
        );
    }

    debug!(
        final_states = %current_tree.num_states,
        final_ess = %current_tree.effective_sample_size(),
        final_tree_depth = %current_tree.tree_depth,
        final_n_leapfrog = %current_tree.n_leapfrog,
        "Completed NUTS trajectory building"
    );

    Ok(current_tree)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing, clippy::arithmetic_side_effects)]
    use super::*;
    use crate::autodiff::Variable;
    use crate::metropolis_hastings::linalg::{CovarianceMatrix, ParameterVector};
    use crate::nuts::hamiltonian::AutodiffModelAdapter;
    use approx::assert_relative_eq;

    /// Simple quadratic model for testing: f(x) = -0.5 * x^2
    fn quadratic_model(vars: &[Variable]) -> crate::autodiff::AutodiffResult<Variable> {
        let x = vars[0].clone();
        Variable::constant(-0.5) * x.square()?
    }

    #[test]
    fn test_single_state_tree_node() {
        let position = ParameterVector::from_slice(&[1.0]);
        let momentum = ParameterVector::from_slice(&[0.5]);
        let gradient = ParameterVector::from_slice(&[-1.0]);

        let state = HamiltonianState {
            position,
            momentum,
            log_prob: -0.5,
            gradient,
            energy: 0.625, // U + K = 0.5 + 0.125
        };

        let node = TreeNode::single_state(state.clone(), 0.8, 0.5, 1000.0);

        assert_eq!(node.num_states, 1);
        assert_relative_eq!(node.sum_slice_weight, 0.8);
        assert_relative_eq!(node.sample_slice_weight, 0.8);
        assert!(!node.has_divergence);
        assert_relative_eq!(node.left_state.energy, state.energy);
        assert_relative_eq!(node.right_state.energy, state.energy);
    }

    #[test]
    fn test_divergent_state_tree_node() {
        let position = ParameterVector::from_slice(&[1.0]);
        let momentum = ParameterVector::from_slice(&[0.5]);
        let gradient = ParameterVector::from_slice(&[-1.0]);

        let state = HamiltonianState {
            position,
            momentum,
            log_prob: -0.5,
            gradient,
            energy: 1500.0, // Very high energy indicating divergence
        };

        let node = TreeNode::single_state(state, 0.8, 0.5, 1000.0);

        assert_eq!(node.num_states, 0); // Divergent states don't count
        assert_relative_eq!(node.sum_slice_weight, 0.0);
        assert!(node.has_divergence);
    }

    #[test]
    fn test_tree_node_combination() {
        let mut rng = fastrand::Rng::new();

        // Create two simple tree nodes
        let position1 = ParameterVector::from_slice(&[0.0]);
        let momentum1 = ParameterVector::from_slice(&[1.0]);
        let gradient1 = ParameterVector::from_slice(&[0.0]);
        let state1 = HamiltonianState {
            position: position1,
            momentum: momentum1,
            log_prob: 0.0,
            gradient: gradient1,
            energy: 0.5,
        };

        let position2 = ParameterVector::from_slice(&[2.0]);
        let momentum2 = ParameterVector::from_slice(&[-1.0]);
        let gradient2 = ParameterVector::from_slice(&[-2.0]);
        let state2 = HamiltonianState {
            position: position2,
            momentum: momentum2,
            log_prob: -2.0,
            gradient: gradient2,
            energy: 2.5,
        };

        let node1 = TreeNode::single_state(state1, 0.6, 0.5, 1000.0);
        let node2 = TreeNode::single_state(state2, 0.4, 0.5, 1000.0);

        let combined = TreeNode::combine(node1, node2, &mut rng).unwrap();

        assert_eq!(combined.num_states, 2);
        assert_relative_eq!(combined.sum_slice_weight, 1.0);
        assert!(!combined.has_divergence);

        // Left state should be from node1, right from node2
        assert_relative_eq!(combined.left_state.position.as_slice()[0], 0.0);
        assert_relative_eq!(combined.right_state.position.as_slice()[0], 2.0);
    }

    #[test]
    fn test_u_turn_detection() {
        // Create a trajectory that should exhibit U-turn behavior
        let left_pos = ParameterVector::from_slice(&[0.0]);
        let left_mom = ParameterVector::from_slice(&[1.0]); // Moving right
        let left_gradient = ParameterVector::from_slice(&[0.0]);
        let left_state = HamiltonianState {
            position: left_pos,
            momentum: left_mom,
            log_prob: 0.0,
            gradient: left_gradient,
            energy: 0.5,
        };

        let right_pos = ParameterVector::from_slice(&[2.0]);
        let right_mom = ParameterVector::from_slice(&[-0.5]); // Moving left (U-turn!)
        let right_gradient = ParameterVector::from_slice(&[-2.0]);
        let right_state = HamiltonianState {
            position: right_pos,
            momentum: right_mom,
            log_prob: -2.0,
            gradient: right_gradient,
            energy: 2.125,
        };

        let node = TreeNode {
            left_state,
            right_state: right_state.clone(),
            num_states: 2,
            sum_slice_weight: 1.0,
            log_sum_weight: 0.0, // Placeholder for test
            sample_state: right_state,
            sample_slice_weight: 0.5,
            has_divergence: false,
            tree_depth: 1, // Test depth
            n_leapfrog: 2,
            sum_metropolis_prob: 1.0,
            sum_energy_error: 0.0,
        };

        // Should detect U-turn: (2-0) * (-0.5) = -1 < 0
        assert!(node.has_u_turn().unwrap());
        assert!(!node.is_viable().unwrap());
    }

    #[test]
    fn test_no_u_turn_case() {
        // Create a trajectory with consistent momentum direction
        let left_pos = ParameterVector::from_slice(&[0.0]);
        let left_mom = ParameterVector::from_slice(&[1.0]); // Moving right
        let left_gradient = ParameterVector::from_slice(&[0.0]);
        let left_state = HamiltonianState {
            position: left_pos,
            momentum: left_mom,
            log_prob: 0.0,
            gradient: left_gradient,
            energy: 0.5,
        };

        let right_pos = ParameterVector::from_slice(&[2.0]);
        let right_mom = ParameterVector::from_slice(&[0.8]); // Still moving right
        let right_gradient = ParameterVector::from_slice(&[-2.0]);
        let right_state = HamiltonianState {
            position: right_pos,
            momentum: right_mom,
            log_prob: -2.0,
            gradient: right_gradient,
            energy: 2.32,
        };

        let node = TreeNode {
            left_state,
            right_state: right_state.clone(),
            num_states: 2,
            sum_slice_weight: 1.0,
            log_sum_weight: 0.0, // Placeholder for test
            sample_state: right_state,
            sample_slice_weight: 0.5,
            has_divergence: false,
            tree_depth: 1, // Test depth
            n_leapfrog: 2,
            sum_metropolis_prob: 1.0,
            sum_energy_error: 0.0,
        };

        // Should NOT detect U-turn: (2-0) * 0.8 = 1.6 > 0
        assert!(!node.has_u_turn().unwrap());
        assert!(node.is_viable().unwrap());
    }

    #[test]
    fn test_tree_builder_basic() {
        let adapter = AutodiffModelAdapter::new(quadratic_model, 1);
        let mass_matrix_inv = CovarianceMatrix::identity(1);
        let integrator = crate::nuts::leapfrog::LeapfrogIntegrator::new(0.1, mass_matrix_inv.clone()).unwrap();

        let position = ParameterVector::from_slice(&[1.0]);
        let momentum = ParameterVector::from_slice(&[0.0]);
        let initial_state = HamiltonianState::with_momentum(position, momentum, &adapter, &mass_matrix_inv).unwrap();

        let mut rng = fastrand::Rng::new();
        let builder = NutsTreeBuilder::new(3, 1000.0, initial_state.energy);

        // Test building tree in forward direction
        let tree = builder.build_tree(&initial_state, 1, &integrator, &adapter, &mut rng);
        assert!(tree.is_ok());

        let tree = tree.unwrap();
        assert!(tree.num_states > 0);
        assert!(tree.sum_slice_weight >= 0.0);
    }

    #[test]
    fn test_nuts_trajectory_building() {
        let adapter = AutodiffModelAdapter::new(quadratic_model, 1);
        let mass_matrix_inv = CovarianceMatrix::identity(1);
        let integrator = crate::nuts::leapfrog::LeapfrogIntegrator::new(0.05, mass_matrix_inv.clone()).unwrap();

        let position = ParameterVector::from_slice(&[0.5]);
        let momentum = ParameterVector::from_slice(&[0.3]);
        let initial_state = HamiltonianState::with_momentum(position, momentum, &adapter, &mass_matrix_inv).unwrap();

        let mut rng = fastrand::Rng::new();

        let trajectory = build_nuts_trajectory(
            &initial_state,
            &integrator,
            &adapter,
            5,      // max_depth
            1000.0, // energy_threshold
            false,  // enable_divergence_recovery
            &mut rng,
        );

        assert!(trajectory.is_ok());
        let trajectory = trajectory.unwrap();

        assert!(trajectory.num_states > 0);
        assert!(trajectory.sum_slice_weight >= 0.0);
        assert!(trajectory.sample_state.is_finite());

        // Check that we built a reasonable trajectory
        println!(
            "Built trajectory with {} states, ESS = {:.2}",
            trajectory.num_states,
            trajectory.effective_sample_size()
        );
    }

    #[test]
    fn test_effective_sample_size() {
        let position = ParameterVector::from_slice(&[1.0]);
        let momentum = ParameterVector::from_slice(&[0.5]);
        let gradient = ParameterVector::from_slice(&[-1.0]);

        let state = HamiltonianState {
            position,
            momentum,
            log_prob: -0.5,
            gradient,
            energy: 0.625,
        };

        let node = TreeNode::single_state(state, 0.8, 0.5, 1000.0);

        let ess = node.effective_sample_size();
        assert!(ess > 0.0);
        assert!(ess <= 1.0); // Single state can't have ESS > 1
    }
}
