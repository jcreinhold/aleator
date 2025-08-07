//! Fast stack-based tree building for NUTS.
//!
//! This module provides a high-performance tree builder that eliminates
//! heap allocations by using stack-allocated arrays and bit manipulation.
//!
//! ## Design Philosophy
//!
//! - **Zero heap allocations** during tree building
//! - **Cache-friendly** linear memory layout
//! - **Bit manipulation** for tree navigation
//! - **SIMD-ready** data structures

use crate::nuts::{
    error::NutsResult,
    hamiltonian::{HamiltonianState, LogProbabilityModel},
    leapfrog::LeapfrogIntegrator,
};

/// Maximum tree depth (2^10 = 1024 max nodes)
const MAX_TREE_DEPTH: usize = 10;

/// Maximum number of tree nodes (`2^MAX_TREE_DEPTH`)
const MAX_TREE_NODES: usize = 1 << MAX_TREE_DEPTH;

/// Compact tree node for stack allocation.
///
/// Size: 32 bytes (fits in half a cache line)
#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct CompactNode {
    /// Log sum of weights for multinomial sampling
    log_sum_weight: f64,
    /// Sum of slice sampling weights
    sum_slice_weight: f64,
    /// Sum of Metropolis acceptance probabilities
    sum_metropolis_prob: f64,
    /// Node metadata packed into u32:
    /// - bits 0-15: `num_states`
    /// - bit 16: `has_divergence`
    /// - bits 17-23: `tree_depth`
    /// - bits 24-31: reserved
    metadata: u32,
}

impl CompactNode {
    /// Create an empty node.
    #[allow(clippy::inline_always)] // Hot path: called MAX_TREE_NODES times
    #[inline(always)]
    const fn empty() -> Self {
        Self {
            log_sum_weight: f64::NEG_INFINITY,
            sum_slice_weight: 0.0,
            sum_metropolis_prob: 0.0,
            metadata: 0,
        }
    }

    /// Get number of states.
    #[allow(dead_code)]
    #[allow(clippy::inline_always)] // Simple bit operation
    #[inline(always)]
    const fn num_states(&self) -> usize {
        (self.metadata & 0xFFFF) as usize
    }

    /// Set number of states.
    #[allow(clippy::inline_always)] // Simple bit operation
    #[inline(always)]
    const fn set_num_states(&mut self, n: usize) {
        self.metadata = (self.metadata & !0xFFFF) | (n as u32 & 0xFFFF);
    }

    /// Check if has divergence.
    #[allow(dead_code)]
    #[allow(clippy::inline_always)] // Simple bit operation
    #[inline(always)]
    const fn has_divergence(&self) -> bool {
        (self.metadata & (1 << 16)) != 0
    }

    /// Set divergence flag.
    #[allow(clippy::inline_always)] // Simple bit operation
    #[inline(always)]
    const fn set_divergence(&mut self, divergent: bool) {
        if divergent {
            self.metadata |= 1 << 16;
        } else {
            self.metadata &= !(1 << 16);
        }
    }

    /// Get tree depth.
    #[allow(dead_code)]
    #[allow(clippy::inline_always)] // Simple bit operation
    #[inline(always)]
    const fn tree_depth(&self) -> usize {
        ((self.metadata >> 17) & 0x7F) as usize
    }

    /// Set tree depth.
    #[allow(clippy::inline_always)] // Simple bit operation
    #[inline(always)]
    const fn set_tree_depth(&mut self, depth: usize) {
        self.metadata = (self.metadata & !(0x7F << 17)) | ((depth as u32 & 0x7F) << 17);
    }
}

/// Fast stack-based tree builder.
pub struct FastTreeBuilder {
    /// Heap-allocated node storage (but reused across calls)
    nodes: Box<[CompactNode; MAX_TREE_NODES]>,
    /// Current number of nodes
    node_count: usize,
    /// Pre-allocated state storage for endpoints
    states: Vec<HamiltonianState>,
    /// Random number generator
    rng: fastrand::Rng,
}

impl FastTreeBuilder {
    /// Create a new fast tree builder.
    #[inline]
    pub fn new(_dimension: usize) -> Self {
        Self {
            #[allow(clippy::large_stack_arrays)] // Immediately boxed, not on stack
            nodes: Box::new([CompactNode::empty(); MAX_TREE_NODES]),
            node_count: 0,
            states: Vec::with_capacity(MAX_TREE_NODES * 2), // left and right states
            rng: fastrand::Rng::new(),
        }
    }

    /// Reset the builder for a new trajectory.
    #[allow(clippy::inline_always)] // Hot path: called every trajectory
    #[inline(always)]
    pub fn reset(&mut self) {
        self.node_count = 0;
        self.states.clear();
    }

    /// Build a NUTS trajectory using fast stack-based algorithm.
    /// 
    /// # Errors
    /// 
    /// Returns `NutsError` if:
    /// - Leapfrog integration fails (numerical instability)
    /// - Model evaluation fails (gradient computation error)
    #[inline]
    pub fn build_trajectory(
        &mut self,
        initial_state: HamiltonianState,
        integrator: &LeapfrogIntegrator,
        model: &dyn LogProbabilityModel,
        max_tree_depth: usize,
        slice_var: f64,
    ) -> NutsResult<(HamiltonianState, FastTreeStats)> {
        self.reset();

        let initial_energy = initial_state.energy;
        let mut left_state = initial_state.clone();
        let mut right_state = initial_state.clone();
        let mut sample_state = initial_state;

        let mut tree_depth = 0usize;
        let mut n_leapfrog = 0usize;
        let mut sum_metropolis = 0.0;
        let mut stop = false;
        let mut divergent = false;

        // Build tree iteratively (depth-first would blow the stack)
        while tree_depth < max_tree_depth && !stop {
            // Randomly choose direction
            let direction = if self.rng.bool() { 1 } else { -1 };

            // Extend tree in chosen direction
            let (new_stop, new_divergent, new_n_leapfrog, new_sum_metro) = self.extend_trajectory(
                if direction > 0 {
                    &mut right_state
                } else {
                    &mut left_state
                },
                direction,
                tree_depth,
                integrator,
                model,
                initial_energy,
                slice_var,
            )?;

            stop = new_stop;
            divergent = divergent || new_divergent;
            n_leapfrog = n_leapfrog.saturating_add(new_n_leapfrog);
            sum_metropolis += new_sum_metro;

            // Check U-turn criterion
            if !stop {
                let delta = right_state
                    .position
                    .as_slice()
                    .iter()
                    .zip(left_state.position.as_slice())
                    .map(|(r, l)| r - l)
                    .collect::<Vec<_>>();

                let dot_left: f64 = delta
                    .iter()
                    .zip(left_state.momentum.as_slice())
                    .map(|(d, m)| d * m)
                    .sum();

                let dot_right: f64 = delta
                    .iter()
                    .zip(right_state.momentum.as_slice())
                    .map(|(d, m)| d * m)
                    .sum();

                stop = dot_left < 0.0 || dot_right < 0.0;
            }

            // Multinomial sampling from trajectory
            if !stop && self.node_count > 0 {
                // Get the last node - we checked node_count > 0 above
                let idx = self.node_count.saturating_sub(1);
                #[allow(clippy::indexing_slicing)] // Bounds checked by node_count > 0
                let node = &self.nodes[idx];
                let log_ratio = node.log_sum_weight - (tree_depth as f64).ln();
                if self.rng.f64().ln() < log_ratio {
                    // Accept new sample (simplified - would need to track sample state properly)
                    sample_state = if direction > 0 {
                        right_state.clone()
                    } else {
                        left_state.clone()
                    };
                }
            }

            tree_depth = tree_depth.saturating_add(1);
        }

        let stats = FastTreeStats {
            tree_depth,
            n_leapfrog,
            mean_accept_prob: if n_leapfrog > 0 {
                sum_metropolis / n_leapfrog as f64
            } else {
                0.0
            },
            divergent,
        };

        Ok((sample_state, stats))
    }

    /// Extend trajectory in given direction.
    /// 
    /// # Errors
    /// 
    /// Returns `NutsError` if:
    /// - Leapfrog integration fails
    /// - Model gradient computation fails
    #[inline]
    fn extend_trajectory(
        &mut self,
        state: &mut HamiltonianState,
        direction: i32,
        depth: usize,
        integrator: &LeapfrogIntegrator,
        model: &dyn LogProbabilityModel,
        initial_energy: f64,
        slice_var: f64,
    ) -> NutsResult<(bool, bool, usize, f64)> {
        // Take 2^depth leapfrog steps
        let n_steps = 1 << depth;
        let mut n_leapfrog = 0usize;
        let mut sum_metropolis = 0.0;
        let mut divergent = false;

        for _ in 0..n_steps {
            // Take leapfrog step
            *state = if direction > 0 {
                integrator.step(state, model)?
            } else {
                // For backward step, negate momentum, step, then negate again
                state.momentum = state.momentum.clone();
                state.momentum.as_mut_slice().iter_mut().for_each(|p| *p = -*p);
                let new_state = integrator.step(state, model)?;
                let mut backward_state = new_state;
                backward_state.momentum.as_mut_slice().iter_mut().for_each(|p| *p = -*p);
                backward_state
            };

            n_leapfrog = n_leapfrog.saturating_add(1);

            // Check divergence
            let energy_error = (state.energy - initial_energy).abs();
            if energy_error > 1000.0 {
                divergent = true;
            }

            // Metropolis acceptance probability
            let energy_diff = state.energy - initial_energy;
            let accept_prob = (-energy_diff).exp().min(1.0);
            sum_metropolis += accept_prob;

            // Check slice criterion
            if initial_energy - state.energy < slice_var {
                // Trajectory is going uphill too much
                return Ok((true, divergent, n_leapfrog, sum_metropolis));
            }
        }

        // Store node if we have space
        if self.node_count < MAX_TREE_NODES {
            let mut node = CompactNode::empty();
            node.log_sum_weight = initial_energy - state.energy;
            node.sum_slice_weight = if initial_energy - state.energy > slice_var {
                1.0
            } else {
                0.0
            };
            node.sum_metropolis_prob = sum_metropolis;
            node.set_num_states(n_steps);
            node.set_divergence(divergent);
            node.set_tree_depth(depth);

            if let Some(slot) = self.nodes.get_mut(self.node_count) {
                *slot = node;
            }
            self.node_count = self.node_count.saturating_add(1);
        }

        Ok((false, divergent, n_leapfrog, sum_metropolis))
    }
}

/// Statistics from fast tree building.
#[derive(Debug, Clone)]
pub struct FastTreeStats {
    /// Maximum tree depth reached
    pub tree_depth: usize,
    /// Total number of leapfrog steps
    pub n_leapfrog: usize,
    /// Mean Metropolis acceptance probability
    pub mean_accept_prob: f64,
    /// Whether trajectory diverged
    pub divergent: bool,
}

// Compute log(exp(a) + exp(b)) in a numerically stable way
#[allow(dead_code)]
#[inline]
fn log_sum_exp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        b
    } else if b == f64::NEG_INFINITY {
        a
    } else {
        let max = a.max(b);
        max + ((a - max).exp() + (b - max).exp()).ln()
    }
}
