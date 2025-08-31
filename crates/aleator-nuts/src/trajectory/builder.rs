//! NumPyro-style iterative NUTS tree building.
//!
//! This module implements the iterative tree building algorithm from `NumPyro`,
//! replacing the previous recursive approach with a more efficient and debuggable
//! iterative design.
//!
//! ## Design Rationale
//!
//! We chose `NumPyro`'s iterative approach over recursive tree building because:
//! - **Performance**: O(1) stack usage prevents stack overflow for deep trees
//! - **Memory Efficiency**: Checkpoint-based U-turn detection uses O(log n) memory
//! - **Consistency**: Direct algorithmic comparison with `NumPyro`'s proven implementation
//! - **Debuggability**: Explicit state transitions make tree building traceable
//! - **Mathematical Correctness**: Follows the exact NUTS algorithm specification
//!
//! ## Key Components
//!
//! This module implements several deep modules following Aleator's design philosophy:
//! - **`TreeInfo`**: Immutable tree state containing all trajectory information
//! - **`BaseTreeBuilder`**: Single leapfrog step operations (simple interface)
//! - **`IterativeTreeBuilder`**: Main iterative algorithm (complex implementation hidden)
//! - **`UturnDetector`**: Momentum angle calculations for termination
//! - **`TreeCombiner`**: Transition kernel logic for tree combination

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]

use crate::dynamics::{HamiltonianState, LeapfrogIntegrator, LogProbabilityModel};
use crate::error::{NutsError, NutsResult};
use aleator_math::CovarianceMatrix;
use aleator_math::ParameterVector;
use fastrand::Rng;
use std::f64;
use tracing::{debug, instrument, trace};

/// Complete tree information following `NumPyro`'s `TreeInfo` structure.
///
/// This immutable structure contains all information about a NUTS trajectory tree,
/// enabling pure functional tree operations without hidden state.
///
/// ## Design Philosophy
///
/// Following "Simple Made Easy", this structure:
/// - Contains all tree state in one place (no hidden dependencies)
/// - Is immutable (eliminates state mutation bugs)
/// - Has clear field names that reveal intent
/// - Supports both small trees (depth 0-3) and large trees efficiently
#[derive(Clone, Debug)]
pub struct TreeInfo {
    /// Left endpoint of trajectory
    pub z_left: HamiltonianState,
    /// Right endpoint of trajectory
    pub z_right: HamiltonianState,
    /// Current proposal state (multinomially sampled)
    pub z_proposal: HamiltonianState,
    /// Current tree depth (0 = single state, 1 = 2 states, etc.)
    pub depth: usize,
    /// Log weight for multinomial sampling: sum of `log(acceptance_probs)`
    pub weight: f64,
    /// Running sum of momentum vectors for U-turn detection
    pub r_sum: ParameterVector,
    /// Whether U-turn criterion is satisfied
    pub turning: bool,
    /// Whether trajectory has diverged (energy too high)
    pub diverging: bool,
    /// Sum of acceptance probabilities for diagnostics
    pub sum_accept_probs: f64,
    /// Number of states proposed during tree building
    pub num_proposals: usize,
}

impl TreeInfo {
    /// Create initial tree from a single Hamiltonian state.
    ///
    /// This creates the base case for tree building: a tree of depth 0
    /// containing only the initial state.
    pub fn from_initial_state(state: HamiltonianState) -> Self {
        let r_sum = state.momentum.clone();

        Self {
            z_left: state.clone(),
            z_right: state.clone(),
            z_proposal: state,
            depth: 0,
            weight: 0.0, // log(1) = 0 for single state
            r_sum,
            turning: false,
            diverging: false,
            sum_accept_probs: 0.0,
            num_proposals: 1,
        }
    }

    /// Check if tree has terminated (U-turn or divergence).
    pub fn should_terminate(&self) -> bool {
        self.turning || self.diverging
    }

    /// Get mean acceptance probability for diagnostics.
    pub fn mean_accept_prob(&self) -> f64 {
        if self.num_proposals > 0 {
            self.sum_accept_probs / (self.num_proposals as f64)
        } else {
            0.0
        }
    }
}

/// Builder for single leapfrog steps (base trees).
///
/// This is a "deep module" that encapsulates the complexity of taking a single
/// leapfrog step and computing all derived quantities needed for NUTS.
pub struct BaseTreeBuilder;

impl BaseTreeBuilder {
    /// Build a base tree from a single leapfrog step.
    ///
    /// This takes one leapfrog step from the given state and computes:
    /// - New Hamiltonian state after integration
    /// - Acceptance probability (metropolis correction)
    /// - Divergence detection based on energy difference
    /// - Weight for multinomial sampling
    ///
    /// # Arguments
    /// * `state` - Starting Hamiltonian state
    /// * `integrator` - Leapfrog integrator
    /// * `model` - Log-probability model
    /// * `going_right` - Direction of integration (true = forward, false = backward)
    /// * `energy_current` - Current total energy for acceptance calculation
    /// * `max_delta_energy` - Threshold for divergence detection
    ///
    /// # Design Rationale
    /// This function encapsulates all the complexity of computing acceptance
    /// probabilities and energy differences, providing a clean interface
    /// for the iterative tree builder.
    ///
    /// # Errors
    /// Returns `NutsError` if the leapfrog integration fails or if numerical
    /// issues are encountered during energy computation.
    #[instrument(level = "trace", skip(state, integrator, model))]
    pub fn build_base_tree(
        state: &HamiltonianState,
        integrator: &LeapfrogIntegrator,
        model: &dyn LogProbabilityModel,
        going_right: bool,
        energy_current: f64,
        max_delta_energy: f64,
    ) -> NutsResult<TreeInfo> {
        trace!("Building base tree: going_right={going_right}, energy_current={energy_current}");

        // Take one leapfrog step in the specified direction
        let new_state = if going_right {
            integrator.step(state, model)?
        } else {
            // For backward steps, we need to negate momentum, step, then negate again
            let mut backward_state = state.clone();
            // Negate momentum for backward integration
            for i in 0..backward_state.momentum.dim() {
                if let Some(momentum_elem) = backward_state.momentum.as_mut_slice().get_mut(i) {
                    *momentum_elem = -*momentum_elem;
                }
            }

            let stepped_state = integrator.step(&backward_state, model)?;

            // Negate momentum back to correct direction
            let mut final_state = stepped_state;
            for i in 0..final_state.momentum.dim() {
                if let Some(momentum_elem) = final_state.momentum.as_mut_slice().get_mut(i) {
                    *momentum_elem = -*momentum_elem;
                }
            }
            final_state
        };

        let energy_new = new_state.energy;
        let delta_energy = energy_new - energy_current;

        // Handle numerical issues (NaN becomes infinite energy difference)
        let delta_energy = if delta_energy.is_nan() {
            f64::INFINITY
        } else {
            delta_energy
        };

        // Compute acceptance probability and weight
        let log_accept_prob = (-delta_energy).min(0.0);
        let accept_prob = log_accept_prob.exp().min(1.0);
        let weight = -delta_energy; // Log weight for multinomial sampling

        // Detect divergence
        let diverging = delta_energy > max_delta_energy;

        trace!("Base tree result: delta_energy={delta_energy}, accept_prob={accept_prob}, diverging={diverging}");

        Ok(TreeInfo {
            z_left: new_state.clone(),
            z_right: new_state.clone(),
            z_proposal: new_state.clone(),
            depth: 0,
            weight,
            r_sum: new_state.momentum,
            turning: false,
            diverging,
            sum_accept_probs: accept_prob,
            num_proposals: 1,
        })
    }
}

/// U-turn detection using momentum angles.
///
/// This implements `NumPyro`'s momentum angle approach for detecting when
/// the trajectory starts to turn back on itself.
pub struct UturnDetector;

impl UturnDetector {
    /// Compute momentum angles for U-turn detection.
    ///
    /// This implements the dynamic termination criterion from Hoffman & Gelman (2014).
    /// The algorithm computes the angle between momentum vectors and trajectory,
    /// detecting when the trajectory starts to double back.
    ///
    /// # Arguments
    /// * `inverse_mass_matrix` - Inverse mass matrix for velocity computation
    /// * `r_left` - Momentum at left endpoint
    /// * `r_right` - Momentum at right endpoint
    /// * `r_sum` - Running sum of momentum vectors
    ///
    /// # Returns
    /// Tuple of (`left_angle`, `right_angle`) where negative values indicate turning
    ///
    /// # Errors
    /// Returns `NutsError` if matrix operations fail or if the mass matrix
    /// is not positive definite.
    #[instrument(level = "trace", skip(inverse_mass_matrix, r_left, r_right, r_sum))]
    pub fn momentum_angles(
        inverse_mass_matrix: &CovarianceMatrix,
        r_left: &ParameterVector,
        r_right: &ParameterVector,
        r_sum: &ParameterVector,
    ) -> NutsResult<(f64, f64)> {
        // Compute velocities: v = M^(-1) * r
        let v_left = Self::compute_velocity(inverse_mass_matrix, r_left)?;
        let v_right = Self::compute_velocity(inverse_mass_matrix, r_right)?;

        // Adjust r_sum for endpoint average (NumPyro's approach)
        let mut r_sum_adjusted = r_sum.clone();
        for i in 0..r_sum_adjusted.dim() {
            if let (Some(sum_elem), Some(left_elem), Some(right_elem)) = (
                r_sum_adjusted.as_mut_slice().get_mut(i),
                r_left.as_slice().get(i),
                r_right.as_slice().get(i),
            ) {
                *sum_elem -= (left_elem + right_elem) / 2.0;
            }
        }

        // Compute dot products for angle detection
        let left_angle = Self::dot_product(&v_left, &r_sum_adjusted)?;
        let right_angle = Self::dot_product(&v_right, &r_sum_adjusted)?;

        trace!("Momentum angles: left={left_angle}, right={right_angle}");
        Ok((left_angle, right_angle))
    }

    /// Check if trajectory is turning using momentum angles.
    ///
    /// Returns true if either endpoint indicates turning (angle <= 0).
    ///
    /// # Errors
    /// Returns `NutsError` if momentum angle computation fails or if matrix
    /// operations encounter numerical issues.
    pub fn is_turning(
        inverse_mass_matrix: &CovarianceMatrix,
        r_left: &ParameterVector,
        r_right: &ParameterVector,
        r_sum: &ParameterVector,
    ) -> NutsResult<bool> {
        let (left_angle, right_angle) = Self::momentum_angles(inverse_mass_matrix, r_left, r_right, r_sum)?;

        let turning = left_angle <= 0.0 || right_angle <= 0.0;
        if turning {
            debug!("U-turn detected: left_angle={left_angle}, right_angle={right_angle}");
        }
        Ok(turning)
    }

    /// Compute velocity from momentum: v = M^(-1) * r
    ///
    /// This computes the velocity vector from momentum using the inverse mass matrix.
    /// For diagonal mass matrices, this is element-wise multiplication.
    /// For dense mass matrices, this is full matrix-vector multiplication.
    fn compute_velocity(
        inverse_mass_matrix: &CovarianceMatrix,
        momentum: &ParameterVector,
    ) -> NutsResult<ParameterVector> {
        // Use the matrix's multiply_vector method to compute M^(-1) * r
        let velocity_data = inverse_mass_matrix.multiply_vector(momentum.as_slice());
        Ok(ParameterVector::from_slice(&velocity_data))
    }

    /// Compute dot product of two parameter vectors.
    fn dot_product(a: &ParameterVector, b: &ParameterVector) -> NutsResult<f64> {
        if a.dim() != b.dim() {
            return Err(NutsError::InvalidConfiguration {
                message: format!("Vector dimension mismatch: {} vs {}", a.dim(), b.dim()),
            });
        }

        let mut result = 0.0;
        for i in 0..a.dim() {
            if let (Some(a_elem), Some(b_elem)) = (a.as_slice().get(i), b.as_slice().get(i)) {
                result += a_elem * b_elem;
            }
        }
        Ok(result)
    }
}

/// Tree combination logic with transition kernels.
///
/// This implements `NumPyro`'s approach to combining subtrees using either
/// uniform or biased transition kernels.
pub struct TreeCombiner {
    rng: Rng,
}

impl TreeCombiner {
    /// Create new tree combiner with a seeded RNG.
    pub fn new(rng: Rng) -> Self {
        Self { rng }
    }

    /// Combine two trees using the appropriate transition kernel.
    ///
    /// This implements `NumPyro`'s tree combination logic:
    /// - For subtrees: uniform transition kernel
    /// - For main trees: biased transition kernel with turning/divergence checks
    ///
    /// # Arguments
    /// * `current_tree` - Existing tree
    /// * `new_tree` - New subtree to combine
    /// * `inverse_mass_matrix` - Mass matrix for U-turn detection
    /// * `going_right` - Direction of tree extension
    /// * `biased_transition` - Whether to use biased (main tree) or uniform (subtree) kernel
    ///
    /// # Errors
    /// Returns `NutsError` if U-turn detection fails or if combining trees
    /// encounters numerical issues during state or momentum calculations.
    #[instrument(level = "trace", skip(self, current_tree, new_tree, inverse_mass_matrix))]
    pub fn combine_trees(
        &mut self,
        current_tree: &TreeInfo,
        new_tree: &TreeInfo,
        inverse_mass_matrix: &CovarianceMatrix,
        going_right: bool,
        biased_transition: bool,
    ) -> NutsResult<TreeInfo> {
        trace!("Combining trees: going_right={going_right}, biased={biased_transition}");

        // Determine combined tree endpoints based on direction
        let (z_left, z_right) = if going_right {
            (current_tree.z_left.clone(), new_tree.z_right.clone())
        } else {
            (new_tree.z_left.clone(), current_tree.z_right.clone())
        };

        // Combine momentum sums
        let r_sum = Self::add_momentum(&current_tree.r_sum, &new_tree.r_sum)?;

        // Compute transition probability and select proposal
        let (transition_prob, turning) = if biased_transition {
            let prob = Self::biased_transition_kernel(current_tree, new_tree);
            let turning = new_tree.turning
                || UturnDetector::is_turning(inverse_mass_matrix, &z_left.momentum, &z_right.momentum, &r_sum)?;
            (prob, turning)
        } else {
            let prob = Self::uniform_transition_kernel(current_tree, new_tree);
            (prob, current_tree.turning)
        };

        // Select proposal state based on transition probability
        let z_proposal = if self.rng.f64() < transition_prob {
            new_tree.z_proposal.clone()
        } else {
            current_tree.z_proposal.clone()
        };

        // Combine tree weights using log-sum-exp
        let combined_weight = Self::log_add_exp(current_tree.weight, new_tree.weight);

        Ok(TreeInfo {
            z_left,
            z_right,
            z_proposal,
            depth: current_tree.depth + 1,
            weight: combined_weight,
            r_sum,
            turning,
            diverging: new_tree.diverging,
            sum_accept_probs: current_tree.sum_accept_probs + new_tree.sum_accept_probs,
            num_proposals: current_tree.num_proposals + new_tree.num_proposals,
        })
    }

    /// Uniform transition kernel for subtree combination.
    ///
    /// Probability = `exp(new_weight)` / (`exp(new_weight)` + `exp(current_weight)`)
    fn uniform_transition_kernel(current_tree: &TreeInfo, new_tree: &TreeInfo) -> f64 {
        // Sigmoid function: 1 / (1 + exp(current - new))
        let log_odds = new_tree.weight - current_tree.weight;
        Self::sigmoid(log_odds)
    }

    /// Biased transition kernel for main tree combination.
    ///
    /// This implements the biased sampling from Hoffman & Gelman with
    /// turning and divergence checks.
    fn biased_transition_kernel(current_tree: &TreeInfo, new_tree: &TreeInfo) -> f64 {
        if new_tree.turning || new_tree.diverging {
            return 0.0; // Never transition to turning/diverging tree
        }

        (new_tree.weight - current_tree.weight).exp().min(1.0)
    }

    /// Add two momentum vectors element-wise.
    fn add_momentum(a: &ParameterVector, b: &ParameterVector) -> NutsResult<ParameterVector> {
        if a.dim() != b.dim() {
            return Err(NutsError::InvalidConfiguration {
                message: format!("Momentum dimension mismatch: {} vs {}", a.dim(), b.dim()),
            });
        }

        let mut result_data = Vec::with_capacity(a.dim());
        for i in 0..a.dim() {
            if let (Some(a_elem), Some(b_elem)) = (a.as_slice().get(i), b.as_slice().get(i)) {
                result_data.push(a_elem + b_elem);
            } else {
                return Err(NutsError::InvalidConfiguration {
                    message: format!("Failed to access momentum element {i}"),
                });
            }
        }

        Ok(ParameterVector::from_slice(&result_data))
    }

    /// Numerically stable log-sum-exp: log(exp(a) + exp(b))
    fn log_add_exp(a: f64, b: f64) -> f64 {
        let max_val = a.max(b);
        if max_val.is_infinite() {
            max_val
        } else {
            max_val + ((a - max_val).exp() + (b - max_val).exp()).ln()
        }
    }

    /// Numerically stable sigmoid function.
    fn sigmoid(x: f64) -> f64 {
        if x > 0.0 {
            let exp_neg_x = (-x).exp();
            1.0 / (1.0 + exp_neg_x)
        } else {
            let exp_x = x.exp();
            exp_x / (1.0 + exp_x)
        }
    }
}

impl Default for TreeCombiner {
    fn default() -> Self {
        Self::new(Rng::new())
    }
}

/// Main iterative tree builder implementing `NumPyro`'s algorithm.
///
/// This is the core "deep module" that implements the complete iterative
/// NUTS tree building algorithm, hiding all the complexity behind a simple interface.
///
/// ## Design Philosophy
///
/// Following "Simple Made Easy":
/// - **Simple interface**: Single `build_tree` function
/// - **Complex implementation**: Iterative algorithm with checkpoints hidden inside
/// - **Composable**: Uses `BaseTreeBuilder`, `UturnDetector`, and `TreeCombiner`
/// - **Performant**: O(log depth) memory usage via checkpoints
/// - **Correct**: Exactly follows `NumPyro`'s proven algorithm
pub struct IterativeTreeBuilder {
    combiner: TreeCombiner,
    max_tree_depth: usize,
    max_delta_energy: f64,
}

impl IterativeTreeBuilder {
    /// Create new iterative tree builder.
    ///
    /// # Arguments
    /// * `max_tree_depth` - Maximum tree depth (typically 10)
    /// * `max_delta_energy` - Energy threshold for divergence detection (typically 1000.0)
    /// * `rng` - Random number generator for tree combination
    pub fn new(max_tree_depth: usize, max_delta_energy: f64, rng: Rng) -> Self {
        Self {
            combiner: TreeCombiner::new(rng),
            max_tree_depth,
            max_delta_energy,
        }
    }

    /// Build NUTS tree using iterative algorithm.
    ///
    /// This implements `NumPyro`'s complete `build_tree` algorithm:
    /// 1. Start with initial state as depth-0 tree
    /// 2. Iteratively double tree by building subtrees
    /// 3. Randomly choose direction (forward/backward) for each doubling
    /// 4. Stop when U-turn detected, divergence occurs, or max depth reached
    /// 5. Use multinomial sampling for proposal selection
    ///
    /// # Arguments
    /// * `initial_state` - Starting Hamiltonian state
    /// * `integrator` - Leapfrog integrator with step size
    /// * `model` - Log-probability model
    /// * `inverse_mass_matrix` - Inverse mass matrix for dynamics
    ///
    /// # Returns
    /// Complete tree information with proposal state and diagnostics
    ///
    /// # Design Rationale
    /// This function encapsulates the entire tree building process in one interface,
    /// making it easy to use while hiding the iterative complexity inside.
    ///
    /// # Errors
    /// Returns `NutsError` if tree building fails due to numerical issues,
    /// divergences, or if the maximum tree depth is exceeded without finding
    /// a valid proposal.
    #[instrument(level = "debug", skip(self, initial_state, integrator, model, inverse_mass_matrix))]
    pub fn build_tree(
        &mut self,
        initial_state: &HamiltonianState,
        integrator: &LeapfrogIntegrator,
        model: &dyn LogProbabilityModel,
        inverse_mass_matrix: &CovarianceMatrix,
    ) -> NutsResult<TreeInfo> {
        let energy_current = initial_state.energy;

        debug!(
            "Starting iterative tree building: energy={energy_current}, max_depth={}",
            self.max_tree_depth
        );

        // Start with initial state as depth-0 tree
        let mut tree = TreeInfo::from_initial_state(initial_state.clone());

        // Create checkpoints for efficient U-turn detection
        let latent_size = initial_state.momentum.dim();
        let mut r_checkpoints = vec![ParameterVector::from_slice(&vec![0.0; latent_size]); self.max_tree_depth];
        let mut r_sum_checkpoints = vec![ParameterVector::from_slice(&vec![0.0; latent_size]); self.max_tree_depth];

        // Iteratively double the tree until termination
        while tree.depth < self.max_tree_depth && !tree.should_terminate() {
            let going_right = self.combiner.rng.bool(); // Random direction

            debug!("Tree depth {}: going_right={going_right}", tree.depth);

            // Build subtree of size 2^depth in the chosen direction
            let new_subtree = self.build_subtree(
                &tree,
                integrator,
                model,
                inverse_mass_matrix,
                going_right,
                energy_current,
                &mut r_checkpoints,
                &mut r_sum_checkpoints,
            )?;

            // Combine current tree with new subtree using biased transition
            tree = self.combiner.combine_trees(
                &tree,
                &new_subtree,
                inverse_mass_matrix,
                going_right,
                true, // biased transition for main tree
            )?;

            if tree.diverging {
                debug!("Tree building stopped due to divergence at depth {}", tree.depth);
                break;
            }

            if tree.turning {
                debug!("Tree building stopped due to U-turn at depth {}", tree.depth);
                break;
            }
        }

        debug!(
            "Tree building complete: final_depth={}, num_proposals={}, mean_accept_prob={:.3}",
            tree.depth,
            tree.num_proposals,
            tree.mean_accept_prob()
        );

        Ok(tree)
    }

    /// Build subtree of given size using iterative approach.
    ///
    /// This implements `NumPyro`'s iterative subtree building with checkpoints
    /// for efficient U-turn detection.
    #[instrument(
        level = "trace",
        skip(
            self,
            prototype_tree,
            integrator,
            model,
            inverse_mass_matrix,
            r_checkpoints,
            r_sum_checkpoints
        )
    )]
    fn build_subtree(
        &mut self,
        prototype_tree: &TreeInfo,
        integrator: &LeapfrogIntegrator,
        model: &dyn LogProbabilityModel,
        inverse_mass_matrix: &CovarianceMatrix,
        going_right: bool,
        energy_current: f64,
        r_checkpoints: &mut [ParameterVector],
        r_sum_checkpoints: &mut [ParameterVector],
    ) -> NutsResult<TreeInfo> {
        let max_num_proposals = 1 << prototype_tree.depth; // 2^depth

        trace!("Building subtree: max_proposals={max_num_proposals}, going_right={going_right}");

        // Start with empty tree (will be filled by first iteration)
        let mut current_tree = TreeInfo::from_initial_state(prototype_tree.z_left.clone());
        current_tree.num_proposals = 0; // Reset to build from scratch
        current_tree.sum_accept_probs = 0.0;
        current_tree.weight = f64::NEG_INFINITY; // Empty tree has zero weight

        let mut turning = false;
        let mut num_built = 0;

        // Iteratively build tree one proposal at a time
        while num_built < max_num_proposals && !turning && !current_tree.diverging {
            // Get starting state for next step
            let start_state = if going_right {
                &current_tree.z_right
            } else {
                &current_tree.z_left
            };

            // Build base tree (single leapfrog step)
            let new_leaf = BaseTreeBuilder::build_base_tree(
                start_state,
                integrator,
                model,
                going_right,
                energy_current,
                self.max_delta_energy,
            )?;

            // Store momentum for later use before potential move
            let new_leaf_momentum = new_leaf.z_right.momentum.clone();

            // Combine with current tree (first iteration starts with empty tree)
            current_tree = if num_built == 0 {
                new_leaf
            } else {
                self.combiner.combine_trees(
                    &current_tree,
                    &new_leaf,
                    inverse_mass_matrix,
                    going_right,
                    false, // uniform transition for subtree
                )?
            };

            // Update checkpoints for U-turn detection (following NumPyro's approach)
            if num_built % 2 == 0 && prototype_tree.depth > 0 {
                Self::update_checkpoints(
                    num_built,
                    &new_leaf_momentum,
                    &current_tree.r_sum,
                    r_checkpoints,
                    r_sum_checkpoints,
                )?;
            }

            // Check for turning using checkpoint-based approach
            if prototype_tree.depth > 0 {
                turning = Self::check_iterative_turning(
                    inverse_mass_matrix,
                    &new_leaf_momentum,
                    &current_tree.r_sum,
                    r_checkpoints,
                    r_sum_checkpoints,
                    num_built,
                )?;
            }

            num_built += 1;
        }

        // Set the correct depth and turning status
        current_tree.depth = prototype_tree.depth;
        current_tree.turning = turning;

        trace!("Subtree complete: built={num_built}/{max_num_proposals}, turning={turning}");

        Ok(current_tree)
    }

    /// Update checkpoints for efficient U-turn detection.
    ///
    /// This implements `NumPyro`'s checkpoint strategy for O(log n) memory
    /// U-turn detection.
    fn update_checkpoints(
        leaf_idx: usize,
        r_new: &ParameterVector,
        r_sum: &ParameterVector,
        r_checkpoints: &mut [ParameterVector],
        r_sum_checkpoints: &mut [ParameterVector],
    ) -> NutsResult<()> {
        let (_idx_min, idx_max) = Self::leaf_idx_to_checkpoint_indices(leaf_idx);

        if idx_max < r_checkpoints.len() && idx_max < r_sum_checkpoints.len() {
            r_checkpoints[idx_max] = r_new.clone();
            r_sum_checkpoints[idx_max] = r_sum.clone();
        }

        Ok(())
    }

    /// Check for U-turn using checkpoint-based approach.
    ///
    /// This implements `NumPyro`'s efficient turning detection that checks
    /// multiple subtree momentum angles.
    fn check_iterative_turning(
        inverse_mass_matrix: &CovarianceMatrix,
        r_right: &ParameterVector,
        r_sum: &ParameterVector,
        r_checkpoints: &[ParameterVector],
        r_sum_checkpoints: &[ParameterVector],
        leaf_idx: usize,
    ) -> NutsResult<bool> {
        let (idx_min, idx_max) = Self::leaf_idx_to_checkpoint_indices(leaf_idx);

        // Check turning condition for all relevant checkpoints
        for i in idx_min..=idx_max {
            if i < r_checkpoints.len() && i < r_sum_checkpoints.len() {
                // Compute subtree momentum sum
                let subtree_r_sum = TreeCombiner::add_momentum(
                    r_sum,
                    &TreeCombiner::add_momentum(&r_checkpoints[i], &r_sum_checkpoints[i])?,
                )?;

                // Check if this subtree is turning
                let turning =
                    UturnDetector::is_turning(inverse_mass_matrix, &r_checkpoints[i], r_right, &subtree_r_sum)?;

                if turning {
                    return Ok(true);
                }
            }
        }

        Ok(false)
    }

    /// Convert leaf index to checkpoint indices (`NumPyro`'s algorithm).
    ///
    /// This computes which checkpoints to examine for U-turn detection
    /// based on the current leaf index.
    fn leaf_idx_to_checkpoint_indices(n: usize) -> (usize, usize) {
        // This implements NumPyro's bit manipulation for checkpoint indices
        let idx_max = (n >> 1).count_ones() as usize; // Number of non-zero bits except last
        let num_subtrees = (!(n) & (n + 1)).saturating_sub(1).count_ones() as usize;
        let idx_min = idx_max.saturating_sub(num_subtrees).saturating_add(1);
        (idx_min, idx_max)
    }
}

impl Default for IterativeTreeBuilder {
    fn default() -> Self {
        Self::new(10, 1000.0, Rng::new()) // Standard NUTS parameters with unseeded RNG
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing, clippy::arithmetic_side_effects)]
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_tree_info_creation() {
        let position = ParameterVector::from_slice(&[1.0]);
        let momentum = ParameterVector::from_slice(&[0.5]);
        let state = HamiltonianState {
            position: position.clone(),
            momentum,
            log_prob: -0.5,
            gradient: ParameterVector::from_slice(&[1.0]),
            energy: 1.0,
            constrained_params: position,
        };

        let tree = TreeInfo::from_initial_state(state);

        assert_eq!(tree.depth, 0);
        assert_eq!(tree.num_proposals, 1);
        assert!(!tree.turning);
        assert!(!tree.diverging);
        assert_relative_eq!(tree.weight, 0.0);
        assert_relative_eq!(tree.sum_accept_probs, 0.0);
    }

    #[test]
    fn test_momentum_addition() {
        let a = ParameterVector::from_slice(&[1.0, 2.0]);
        let b = ParameterVector::from_slice(&[3.0, 4.0]);

        let result = TreeCombiner::add_momentum(&a, &b).unwrap();

        assert_relative_eq!(result.as_slice()[0], 4.0);
        assert_relative_eq!(result.as_slice()[1], 6.0);
    }

    #[test]
    fn test_log_add_exp() {
        assert_relative_eq!(TreeCombiner::log_add_exp(0.0, 0.0), (2.0_f64).ln());
        assert_relative_eq!(TreeCombiner::log_add_exp(1.0, 1.0), 1.0 + (2.0_f64).ln());

        // Test numerical stability with large values
        let large_val = 1000.0;
        let result = TreeCombiner::log_add_exp(large_val, large_val - 10.0);
        assert!(result.is_finite());
        assert!(result > large_val);
    }

    #[test]
    fn test_sigmoid_stability() {
        assert_relative_eq!(TreeCombiner::sigmoid(0.0), 0.5);
        assert_relative_eq!(TreeCombiner::sigmoid(1000.0), 1.0, epsilon = 1e-10);
        assert_relative_eq!(TreeCombiner::sigmoid(-1000.0), 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_dot_product() {
        let a = ParameterVector::from_slice(&[1.0, 2.0, 3.0]);
        let b = ParameterVector::from_slice(&[4.0, 5.0, 6.0]);

        let result = UturnDetector::dot_product(&a, &b).unwrap();
        assert_relative_eq!(result, 32.0); // 1*4 + 2*5 + 3*6 = 32
    }
}
