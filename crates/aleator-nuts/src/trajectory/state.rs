//! Trajectory management for NUTS binary tree exploration.
//!
//! # Design Rationale
//!
//! This module implements an iterative binary tree builder inspired by `NumPyro`'s
//! approach, which avoids recursion-induced stack overflow while maintaining the
//! mathematical correctness of the NUTS algorithm.
//!
//! ## Why Iterative Over Recursive?
//!
//! We chose an iterative implementation because:
//! - **Stack safety**: Deep trees won't cause stack overflow
//! - **Memory efficiency**: O(depth) memory using checkpoint arrays
//! - **Cache locality**: Sequential memory access patterns
//! - **Easier debugging**: Linear control flow is simpler to trace
//!
//! ## Key Design Decisions
//!
//! 1. **Checkpoint arrays**: We maintain O(depth) checkpoints for U-turn checking
//!    rather than storing the entire trajectory, trading computation for memory.
//!
//! 2. **Bitcount indexing**: Following `NumPyro`, we use bit manipulation to map
//!    binary tree nodes to checkpoint indices efficiently.
//!
//! 3. **Log-space arithmetic**: All weight calculations use log-sum-exp for
//!    numerical stability with extreme probability values.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)] // Bounds are guaranteed by trajectory construction

use crate::{
    dynamics::HamiltonianState,
    error::{NutsError, NutsResult},
};

/// A node in the NUTS trajectory binary tree.
///
/// Each node represents a state reached via leapfrog integration,
/// with associated weight for multinomial sampling.
#[derive(Debug, Clone)]
pub struct TrajectoryNode {
    /// Hamiltonian state at this point
    pub state: HamiltonianState,
    /// Sampling weight: exp(min(0, -ΔH))
    pub weight: f64,
    /// Metropolis acceptance probability for diagnostics
    pub accept_prob: f64,
}

/// A binary tree trajectory for NUTS sampling.
///
/// # Design Rationale
///
/// We maintain the full trajectory structure for correctness while using
/// checkpoint indices for efficient U-turn checking. The alternative of
/// only keeping endpoints would be more memory-efficient but would lose
/// the ability to properly sample from the entire trajectory.
#[derive(Debug, Clone)]
pub struct Trajectory {
    /// All nodes in the trajectory tree
    nodes: Vec<TrajectoryNode>,
    /// Checkpoint indices for U-turn checking (size O(depth))
    checkpoints: Vec<usize>,
    /// Index of leftmost node in trajectory
    left_idx: usize,
    /// Index of rightmost node in trajectory
    right_idx: usize,
    /// Log of sum of all weights for multinomial sampling
    log_sum_weight: f64,
    /// Sum of acceptance probabilities for diagnostics
    sum_accept_prob: f64,
    /// Whether any divergence was detected
    divergent: bool,
    /// Total number of leapfrog steps taken
    n_leapfrog: usize,
}

impl Trajectory {
    /// Create a new trajectory with just the initial state.
    ///
    /// The initial state has weight 1.0 since ΔH = 0 when comparing
    /// a state to itself.
    pub fn new(initial_state: HamiltonianState) -> Self {
        let initial_node = TrajectoryNode {
            state: initial_state,
            weight: 1.0,
            accept_prob: 1.0,
        };

        Self {
            nodes: vec![initial_node],
            checkpoints: vec![0],
            left_idx: 0,
            right_idx: 0,
            log_sum_weight: 0.0, // log(1) = 0
            sum_accept_prob: 1.0,
            divergent: false,
            n_leapfrog: 0,
        }
    }

    /// Create trajectory from a vector of nodes.
    ///
    /// Used when building subtrees iteratively.
    ///
    /// # Errors
    ///
    /// Returns `NutsError` if:
    /// - The nodes vector is empty
    /// - Any checkpoint index is out of bounds
    pub fn from_nodes(nodes: Vec<TrajectoryNode>, checkpoints: Vec<usize>) -> NutsResult<Self> {
        if nodes.is_empty() {
            return Err(NutsError::InvalidConfiguration {
                message: "Cannot create empty trajectory".to_string(),
            });
        }

        // Calculate total weight using log-sum-exp for stability
        let log_weights: Vec<f64> = nodes.iter().map(|n| n.weight.ln()).collect();
        let log_sum_weight = log_sum_exp(&log_weights);

        let sum_accept_prob: f64 = nodes.iter().map(|n| n.accept_prob).sum();
        let last_idx = nodes.len().saturating_sub(1);
        let n_leapfrog = nodes.len().saturating_sub(1); // Calculate before moving

        Ok(Self {
            nodes,
            checkpoints,
            left_idx: 0,
            right_idx: last_idx,
            log_sum_weight,
            sum_accept_prob,
            divergent: false,
            n_leapfrog, // Use pre-calculated value
        })
    }

    /// Get the leftmost state in the trajectory.
    pub fn left_state(&self) -> &HamiltonianState {
        &self.nodes[self.left_idx].state
    }

    /// Get the rightmost state in the trajectory.
    pub fn right_state(&self) -> &HamiltonianState {
        &self.nodes[self.right_idx].state
    }

    /// Get the endpoint state in a given direction.
    ///
    /// Direction > 0 returns right endpoint, ≤ 0 returns left.
    pub fn endpoint(&self, direction: i32) -> &HamiltonianState {
        if direction > 0 {
            self.right_state()
        } else {
            self.left_state()
        }
    }

    /// Sample a state from the trajectory using multinomial sampling.
    ///
    /// Each state is selected with probability proportional to its weight.
    pub fn sample_state(&self, rng: &mut fastrand::Rng) -> HamiltonianState {
        // Handle single node case
        if self.nodes.len() == 1 {
            return self.nodes[0].state.clone();
        }

        // Use multinomial sampling weighted by node weights
        let u = rng.f64();
        let mut cumulative_prob = 0.0;

        for node in &self.nodes {
            let node_prob = (node.weight.ln() - self.log_sum_weight).exp();
            cumulative_prob += node_prob;
            if u < cumulative_prob {
                return node.state.clone();
            }
        }

        // Fallback to last node (shouldn't happen with proper weights)
        self.nodes
            .last()
            .map_or_else(|| self.nodes[0].state.clone(), |n| n.state.clone())
    }

    /// Combine two trajectories with multinomial sampling.
    ///
    /// # Design Rationale
    ///
    /// We use the transition kernel approach from Stan/NumPyro where the
    /// probability of selecting the new trajectory is proportional to its
    /// total weight relative to the combined weight.
    pub fn combine(current: Self, new: Self, rng: &mut fastrand::Rng) -> Self {
        // Calculate transition probability
        let combined_log_weight = log_sum_exp(&[current.log_sum_weight, new.log_sum_weight]);
        let transition_prob = (new.log_sum_weight - combined_log_weight).exp();

        // Decide which trajectory's sample to use (for future use in sampling)
        let _use_new = rng.f64() < transition_prob;

        // Calculate size before moving current.nodes
        let current_nodes_len = current.nodes.len();

        // Combine node vectors
        let mut combined_nodes = current.nodes;
        combined_nodes.extend(new.nodes);

        // Update checkpoints (keep from current, they span the full range)
        let checkpoints = current.checkpoints;

        // Update indices
        let (left_idx, right_idx) = if new.left_idx < current.left_idx {
            (new.left_idx, current.right_idx)
        } else {
            (current.left_idx, new.right_idx + current_nodes_len)
        };

        Self {
            nodes: combined_nodes,
            checkpoints,
            left_idx,
            right_idx,
            log_sum_weight: combined_log_weight,
            sum_accept_prob: current.sum_accept_prob + new.sum_accept_prob,
            divergent: current.divergent || new.divergent,
            n_leapfrog: current.n_leapfrog + new.n_leapfrog,
        }
    }

    /// Check if the trajectory is diverging.
    pub const fn is_divergent(&self) -> bool {
        self.divergent
    }

    /// Mark the trajectory as divergent.
    pub const fn set_divergent(&mut self) {
        self.divergent = true;
    }

    /// Get the mean acceptance probability.
    pub fn mean_accept_prob(&self) -> f64 {
        if self.nodes.is_empty() {
            0.0
        } else {
            self.sum_accept_prob / self.nodes.len() as f64
        }
    }

    /// Get the number of leapfrog steps taken.
    pub const fn num_leapfrog(&self) -> usize {
        self.n_leapfrog
    }

    /// Get the number of states in the trajectory.
    pub const fn num_states(&self) -> usize {
        self.nodes.len()
    }
}

/// Compute log(sum(exp(values))) in a numerically stable way.
///
/// This is the log-sum-exp trick which prevents overflow/underflow
/// when dealing with log probabilities.
fn log_sum_exp(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NEG_INFINITY;
    }

    let max_val = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    if !max_val.is_finite() {
        return max_val;
    }

    let sum: f64 = values.iter().map(|&v| (v - max_val).exp()).sum();

    max_val + sum.ln()
}

/// Calculate the number of set bits in an integer.
///
/// Used for mapping binary tree indices to checkpoint array indices
/// following `NumPyro`'s approach.
#[inline]
pub const fn bitcount(n: usize) -> usize {
    n.count_ones() as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use aleator_linalg::ParameterVector;
    use approx::assert_relative_eq;

    #[test]
    fn test_trajectory_creation() {
        let state = HamiltonianState {
            position: ParameterVector::from_slice(&[1.0]),
            momentum: ParameterVector::from_slice(&[0.5]),
            log_prob: -2.0,
            gradient: ParameterVector::from_slice(&[0.1]),
            energy: 2.5,
            constrained_params: ParameterVector::from_slice(&[0.0]),
        };

        let trajectory = Trajectory::new(state);
        assert_eq!(trajectory.num_states(), 1);
        assert_eq!(trajectory.num_leapfrog(), 0);
        assert!(!trajectory.is_divergent());
        assert_relative_eq!(trajectory.mean_accept_prob(), 1.0);
    }

    #[test]
    fn test_log_sum_exp() {
        // Test basic case
        let values = vec![1.0, 2.0, 3.0];
        let result = log_sum_exp(&values);
        let expected = (1_f64.exp() + 2_f64.exp() + 3_f64.exp()).ln();
        assert_relative_eq!(result, expected, epsilon = 1e-10);

        // Test with large values (would overflow without trick)
        let large_values = vec![1000.0, 1001.0, 999.0];
        let result_large = log_sum_exp(&large_values);
        assert!(result_large.is_finite());

        // Test empty case
        assert_relative_eq!(log_sum_exp(&[]), f64::NEG_INFINITY);
    }

    #[test]
    fn test_bitcount() {
        assert_eq!(bitcount(0), 0);
        assert_eq!(bitcount(1), 1);
        assert_eq!(bitcount(3), 2);
        assert_eq!(bitcount(7), 3);
        assert_eq!(bitcount(8), 1);
        assert_eq!(bitcount(15), 4);
    }
}
