//! Debug NUTS implementation directly in Rust to identify the root cause.

#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]

use aleator::{
    linalg::{CovarianceMatrix, ParameterVector},
    nuts::{
        dual_averaging::DualAveraging,
        error::NutsResult,
        hamiltonian::{HamiltonianState, LogProbabilityModel},
        leapfrog::LeapfrogIntegrator,
        tree::TreeBuilder,
    },
};
use fastrand::Rng;
use std::f64;

/// Simple Gaussian model for testing: log p(x) = -0.5 * x^2
struct SimpleGaussianModel {
    target_mean: f64,
}

impl LogProbabilityModel for SimpleGaussianModel {
    fn log_prob_and_gradient(&self, position: &ParameterVector) -> NutsResult<(f64, ParameterVector)> {
        let x = position[0];
        let diff = x - self.target_mean;
        let log_prob = -0.5 * diff * diff;
        let gradient = ParameterVector::from_slice(&[-diff]);
        Ok((log_prob, gradient))
    }

    fn dimension(&self) -> usize {
        1
    }
}

#[test]
fn test_nuts_tree_builder_directly() {
    println!("DEBUGGING NUTS TREE BUILDER DIRECTLY");
    println!("====================================");

    let model = SimpleGaussianModel { target_mean: 1.0 };
    let mut rng = Rng::with_seed(42);

    // Test single tree building step
    let initial_position = ParameterVector::from_slice(&[0.0]);
    let mass_matrix = CovarianceMatrix::identity(1);
    let integrator = LeapfrogIntegrator::new(0.1, mass_matrix.clone()).unwrap();

    let initial_state = HamiltonianState::new(initial_position, &model, &mass_matrix, &mut rng).unwrap();

    println!("Initial state:");
    println!("  position: {:?}", initial_state.position.as_slice());
    println!("  energy: {:.6}", initial_state.energy);
    println!("  log_prob: {:.6}", initial_state.log_prob);
    println!("  gradient: {:?}", initial_state.gradient.as_slice());

    let mut tree_builder = TreeBuilder::new(1000.0);

    // Test with different tree depths
    for max_depth in [0, 1, 2, 3] {
        println!("\n--- Tree Depth {max_depth} ---");

        let result = tree_builder.build(initial_state.clone(), &integrator, &model, max_depth);

        match result {
            Ok(tree_result) => {
                println!("  Final position: {:?}", tree_result.state.position.as_slice());
                println!("  Final energy: {:.6}", tree_result.state.energy);
                println!("  Tree depth: {}", tree_result.diagnostics.tree_depth);
                println!("  N leapfrog: {}", tree_result.diagnostics.n_leapfrog);
                println!("  N states: {}", tree_result.diagnostics.n_states);
                println!("  Mean accept prob: {:.6}", tree_result.diagnostics.mean_accept_prob);
                println!("  Divergent: {}", tree_result.diagnostics.divergent);

                // Check if position changed
                let position_change = (tree_result.state.position[0] - initial_state.position[0]).abs();
                if position_change < 1e-10 {
                    println!("  ⚠️  CRITICAL: Position did not change!");
                } else {
                    println!("  ✓ Position changed by {position_change:.8}");
                }
            }
            Err(e) => {
                println!("  ERROR: {e:?}");
            }
        }
    }
}

#[test]
fn test_leapfrog_integrator_directly() {
    println!("\nDEBUGGING LEAPFROG INTEGRATOR");
    println!("============================");

    let model = SimpleGaussianModel { target_mean: 1.0 };
    let mut rng = Rng::with_seed(42);

    let initial_position = ParameterVector::from_slice(&[0.0]);
    let mass_matrix = CovarianceMatrix::identity(1);

    let initial_state = HamiltonianState::new(initial_position, &model, &mass_matrix, &mut rng).unwrap();

    println!("Initial state:");
    println!("  position: {:?}", initial_state.position.as_slice());
    println!("  momentum: {:?}", initial_state.momentum.as_slice());
    println!("  energy: {:.6}", initial_state.energy);

    // Test different step sizes
    for step_size in [0.001, 0.01, 0.1, 1.0] {
        println!("\n--- Step Size {step_size} ---");

        let integrator = LeapfrogIntegrator::new(step_size, mass_matrix.clone()).unwrap();

        let result = integrator.step(&initial_state, &model);

        match result {
            Ok(new_state) => {
                println!("  New position: {:?}", new_state.position.as_slice());
                println!("  New momentum: {:?}", new_state.momentum.as_slice());
                println!("  New energy: {:.6}", new_state.energy);
                println!("  Energy change: {:.6}", new_state.energy - initial_state.energy);

                let position_change = (new_state.position[0] - initial_state.position[0]).abs();
                if position_change < 1e-10 {
                    println!("  ⚠️  CRITICAL: Position did not change with step size {step_size}!");
                } else {
                    println!("  ✓ Position changed by {position_change:.8}");
                }
            }
            Err(e) => {
                println!("  ERROR: {e:?}");
            }
        }
    }
}

#[test]
fn test_dual_averaging_directly() {
    println!("\nDEBUGGING DUAL AVERAGING");
    println!("========================");

    let mut dual_avg = DualAveraging::new(0.1, 0.8, 0.05, 10.0, 0.75).unwrap();

    println!("Initial step size: {:.6}", dual_avg.final_step_size());

    // Simulate different acceptance rates
    for (iteration, accept_prob) in &[(1, 0.95), (2, 0.7), (3, 0.85), (4, 0.6), (5, 0.9)] {
        let (current_step, avg_step) = dual_avg.update(*accept_prob).unwrap();

        println!(
            "Iteration {iteration}: accept_prob={accept_prob:.2}, current_step={current_step:.6}, avg_step={avg_step:.6}"
        );

        if current_step < 1e-10 || avg_step < 1e-10 {
            println!("  ⚠️  CRITICAL: Step size became too small!");
        }
    }

    let final_step = dual_avg.final_step_size();
    println!("Final step size: {final_step:.6}");

    if final_step < 1e-10 {
        println!("⚠️  CRITICAL: Final step size is effectively zero!");
    } else if final_step > 1e6 {
        println!("⚠️  CRITICAL: Final step size is extremely large!");
    } else {
        println!("✓ Final step size is reasonable");
    }
}

#[test]
fn test_hamiltonian_state_creation() {
    println!("\nDEBUGGING HAMILTONIAN STATE CREATION");
    println!("===================================");

    let model = SimpleGaussianModel { target_mean: 1.0 };
    let mut rng = Rng::with_seed(42);

    let mass_matrix = CovarianceMatrix::identity(1);

    // Test different starting positions
    for start_pos in [-2.0, -1.0, 0.0, 1.0, 2.0] {
        println!("\n--- Starting Position {start_pos} ---");

        let initial_position = ParameterVector::from_slice(&[start_pos]);

        let state_result = HamiltonianState::new(initial_position, &model, &mass_matrix, &mut rng);

        match state_result {
            Ok(state) => {
                println!("  position: {:?}", state.position.as_slice());
                println!("  momentum: {:?}", state.momentum.as_slice());
                println!("  log_prob: {:.6}", state.log_prob);
                println!("  gradient: {:?}", state.gradient.as_slice());
                println!("  energy: {:.6}", state.energy);

                // Check for NaN or infinite values
                if !state.energy.is_finite() {
                    println!("  ⚠️  CRITICAL: Energy is not finite!");
                }
                if !state.log_prob.is_finite() {
                    println!("  ⚠️  CRITICAL: Log prob is not finite!");
                }
                if state.gradient.as_slice().iter().any(|&g| !g.is_finite()) {
                    println!("  ⚠️  CRITICAL: Gradient contains non-finite values!");
                }
            }
            Err(e) => {
                println!("  ERROR creating HamiltonianState: {e:?}");
            }
        }
    }
}
