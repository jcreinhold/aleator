//! Smart initialization strategies for NUTS sampling.
//!
//! This module provides initialization strategies that find good starting
//! points and initial step sizes by running multiple short chains and
//! evaluating different initial positions.

use crate::metropolis_hastings::linalg::{CovarianceMatrix, ParameterVector};
use crate::nuts::{
    error::{NutsError, NutsResult},
    hamiltonian::{HamiltonianState, LogProbabilityModel},
    leapfrog::LeapfrogIntegrator,
};
use fastrand::Rng;
use tracing::{debug, trace};

/// Configuration for smart initialization.
#[derive(Clone, Debug)]
pub struct NutsInitializer {
    /// Number of chains to run for initialization
    pub num_init_chains: usize,
    /// Length of each initialization chain
    pub init_chain_length: usize,
    /// Number of iterations for step size search
    pub step_size_search_iterations: usize,
}

impl Default for NutsInitializer {
    fn default() -> Self {
        Self {
            num_init_chains: 4,
            init_chain_length: 50,
            step_size_search_iterations: 10,
        }
    }
}

impl NutsInitializer {
    /// Find the best initial state and step size from multiple candidates.
    ///
    /// # Arguments
    ///
    /// * `initial_positions` - Candidate starting positions
    /// * `model` - Log probability model
    /// * `mass_matrix` - Mass matrix for kinetic energy
    /// * `rng` - Random number generator
    ///
    /// # Returns
    ///
    /// Tuple of (best position, best step size)
    ///
    /// # Errors
    ///
    /// Returns error if no valid initial position is found
    pub fn find_initial_state(
        &self,
        initial_positions: Vec<ParameterVector>,
        model: &dyn LogProbabilityModel,
        mass_matrix: &CovarianceMatrix,
        rng: &mut Rng,
    ) -> NutsResult<(ParameterVector, f64)> {
        debug!(
            "Starting smart initialization with {} candidates",
            initial_positions.len()
        );

        // Step 1: Evaluate all initial positions
        let mut candidates = Vec::with_capacity(initial_positions.len());

        for position in initial_positions {
            match HamiltonianState::new(position.clone(), model, mass_matrix, rng) {
                Ok(state) => {
                    trace!("Initial position evaluated: log_prob = {}", state.log_prob);
                    candidates.push((position, state.log_prob));
                }
                Err(e) => {
                    debug!("Initial position failed evaluation: {}, skipping", e);
                }
            }
        }

        if candidates.is_empty() {
            return Err(NutsError::NoValidInitialPosition);
        }

        // Step 2: Sort by log probability and take top candidates
        candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let top_candidates: Vec<_> = candidates.into_iter().take(self.num_init_chains).collect();

        debug!("Selected {} top candidates for chain exploration", top_candidates.len());

        // Step 3: Run short chains from each candidate
        let mut best_position = top_candidates
            .first()
            .ok_or(NutsError::NoValidInitialPosition)?
            .0
            .clone();
        let mut best_log_prob = top_candidates.first().ok_or(NutsError::NoValidInitialPosition)?.1;
        let mut best_step_size = 0.1; // Default

        for (position, initial_log_prob) in top_candidates {
            debug!("Exploring from candidate with log_prob = {}", initial_log_prob);

            // Find reasonable step size for this position
            let step_size = self.find_reasonable_step_size(&position, model, mass_matrix, rng)?;

            debug!("Found step size {} for this position", step_size);

            // Run short chain
            match self.run_short_chain(position.clone(), step_size, model, mass_matrix, rng) {
                Ok((final_position, final_log_prob)) => {
                    debug!(
                        "Short chain completed: log_prob {} -> {}",
                        initial_log_prob, final_log_prob
                    );

                    if final_log_prob > best_log_prob {
                        best_position = final_position;
                        best_log_prob = final_log_prob;
                        best_step_size = step_size;
                    }
                }
                Err(e) => {
                    debug!("Short chain failed: {}", e);
                }
            }
        }

        debug!(
            "Initialization complete: best log_prob = {}, step_size = {}",
            best_log_prob, best_step_size
        );

        Ok((best_position, best_step_size))
    }

    /// Find a reasonable step size for a given position using binary search.
    fn find_reasonable_step_size(
        &self,
        position: &ParameterVector,
        model: &dyn LogProbabilityModel,
        mass_matrix: &CovarianceMatrix,
        rng: &mut Rng,
    ) -> NutsResult<f64> {
        // Binary search for step size that gives ~80% acceptance
        let mut step_size = 1.0;
        let target_accept = 0.8;
        let tolerance = 0.1;

        trace!("Starting step size search");

        for iteration in 0..self.step_size_search_iterations {
            let accept_prob = Self::estimate_acceptance_prob(position, step_size, model, mass_matrix, rng)?;

            trace!(
                "Iteration {}: step_size = {}, accept_prob = {}",
                iteration, step_size, accept_prob
            );

            // Check if we're close enough to target
            if (accept_prob - target_accept).abs() < tolerance {
                break;
            }

            // Adjust step size
            if accept_prob < target_accept {
                step_size *= 0.5;
            } else {
                step_size *= 1.5;
            }

            // Bounds to prevent extreme values
            step_size = step_size.clamp(1e-10, 10.0);
        }

        Ok(step_size)
    }

    /// Estimate acceptance probability for a given step size.
    fn estimate_acceptance_prob(
        position: &ParameterVector,
        step_size: f64,
        model: &dyn LogProbabilityModel,
        mass_matrix: &CovarianceMatrix,
        rng: &mut Rng,
    ) -> NutsResult<f64> {
        // Take a single leapfrog step and compute Metropolis acceptance
        let integrator = LeapfrogIntegrator::new(step_size, mass_matrix.clone())?;
        let initial_state = HamiltonianState::new(position.clone(), model, mass_matrix, rng)?;

        match integrator.step(&initial_state, model) {
            Ok(next_state) => {
                let energy_diff = next_state.energy - initial_state.energy;
                let accept_prob = (-energy_diff).exp().min(1.0);
                Ok(accept_prob)
            }
            Err(_) => {
                // If integration fails, treat as 0 acceptance
                Ok(0.0)
            }
        }
    }

    /// Run a short HMC chain to explore from an initial position.
    fn run_short_chain(
        &self,
        position: ParameterVector,
        step_size: f64,
        model: &dyn LogProbabilityModel,
        mass_matrix: &CovarianceMatrix,
        rng: &mut Rng,
    ) -> NutsResult<(ParameterVector, f64)> {
        let integrator = LeapfrogIntegrator::new(step_size, mass_matrix.clone())?;
        let mut current_state = HamiltonianState::new(position, model, mass_matrix, rng)?;

        let mut best_state = current_state.clone();
        let mut best_log_prob = current_state.log_prob;

        trace!("Running short chain of length {}", self.init_chain_length);

        // Run short chain with simple HMC (not full NUTS)
        for step in 0..self.init_chain_length {
            // Resample momentum
            current_state = HamiltonianState::new(current_state.position.clone(), model, mass_matrix, rng)?;

            // Take 5 leapfrog steps
            match integrator.integrate(&current_state, 5, model) {
                Ok(next_state) => {
                    // Metropolis accept/reject
                    let energy_diff = next_state.energy - current_state.energy;
                    let accept_prob = (-energy_diff).exp().min(1.0);

                    if rng.f64() < accept_prob {
                        current_state = next_state;
                        if current_state.log_prob > best_log_prob {
                            best_state = current_state.clone();
                            best_log_prob = current_state.log_prob;
                            trace!("Step {}: New best log_prob = {}", step, best_log_prob);
                        }
                    }
                }
                Err(e) => {
                    trace!("Step {} failed: {}", step, e);
                    // Continue with current state
                }
            }
        }

        Ok((best_state.position, best_log_prob))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing, clippy::arithmetic_side_effects)]
    use super::*;
    use crate::autodiff::Variable;
    use crate::nuts::hamiltonian::AutodiffModelAdapter;

    fn quadratic_model(vars: &[Variable]) -> crate::autodiff::AutodiffResult<Variable> {
        let x = vars[0].clone();
        let x_squared = x.square()?;
        Variable::constant(-0.5) * x_squared
    }

    #[test]
    fn test_initializer_creation() {
        let initializer = NutsInitializer::default();
        assert_eq!(initializer.num_init_chains, 4);
        assert_eq!(initializer.init_chain_length, 50);
        assert_eq!(initializer.step_size_search_iterations, 10);
    }

    #[test]
    fn test_find_initial_state() {
        let initializer = NutsInitializer::default();
        let adapter = AutodiffModelAdapter::new(quadratic_model, 1);
        let mass_matrix = CovarianceMatrix::identity(1);
        let mut rng = Rng::new();

        // Test with multiple initial positions
        let positions = vec![
            ParameterVector::from_slice(&[2.0]),
            ParameterVector::from_slice(&[-2.0]),
            ParameterVector::from_slice(&[0.5]),
            ParameterVector::from_slice(&[-0.5]),
        ];

        let result = initializer.find_initial_state(positions, &adapter, &mass_matrix, &mut rng);

        assert!(result.is_ok());
        let (best_pos, best_step_size) = result.unwrap();

        // For quadratic model centered at 0, positions closer to 0 should be preferred
        assert!(best_pos.as_slice()[0].abs() <= 0.5);
        assert!(best_step_size > 0.0);
        assert!(best_step_size < 10.0);
    }

    #[test]
    fn test_initialization_with_empty_positions() {
        let initializer = NutsInitializer::default();
        let adapter = AutodiffModelAdapter::new(quadratic_model, 1);
        let mass_matrix = CovarianceMatrix::identity(1);
        let mut rng = Rng::new();

        // Test with empty positions list
        let positions = vec![];
        let result = initializer.find_initial_state(positions, &adapter, &mass_matrix, &mut rng);

        assert!(matches!(result, Err(NutsError::NoValidInitialPosition)));
    }
}
