//! Debug why tree depth is always 0 even with reasonable step sizes.

#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]

use aleator::{
    linalg::{CovarianceMatrix, ParameterVector},
    nuts::{
        error::NutsResult,
        hamiltonian::{HamiltonianState, LogProbabilityModel},
        leapfrog::LeapfrogIntegrator,
        tree::TreeBuilder,
    },
};
use fastrand::Rng;

/// Simple Gaussian model for testing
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
fn test_why_tree_depth_always_zero() {
    println!("DEBUGGING WHY TREE DEPTH IS ALWAYS ZERO");
    println!("=======================================");

    let model = SimpleGaussianModel { target_mean: 1.0 };
    let mut rng = Rng::with_seed(42);

    let initial_position = ParameterVector::from_slice(&[0.0]);
    let mass_matrix = CovarianceMatrix::identity(1);

    let initial_state = HamiltonianState::new(initial_position, &model, &mass_matrix, &mut rng).unwrap();

    println!(
        "Initial state: position={:?}, energy={:.6}",
        initial_state.position.as_slice(),
        initial_state.energy
    );

    // Test with different reasonable step sizes
    let step_sizes = [0.001, 0.01, 0.1, 0.5, 1.0];

    for step_size in step_sizes {
        println!("\n--- Testing step size {step_size} ---");

        let integrator = LeapfrogIntegrator::new(step_size, mass_matrix.clone()).unwrap();
        let mut tree_builder = TreeBuilder::new(1000.0); // Standard divergence threshold

        // Test different max tree depths to see what happens
        for max_depth in [1, 2, 3, 5] {
            match tree_builder.build(initial_state.clone(), &integrator, &model, max_depth) {
                Ok(result) => {
                    println!(
                        "  Max depth {}: actual depth={}, n_states={}, accept_prob={:.6}, divergent={}",
                        max_depth,
                        result.diagnostics.tree_depth,
                        result.diagnostics.n_states,
                        result.diagnostics.mean_accept_prob,
                        result.diagnostics.divergent
                    );

                    let position_change = (result.state.position[0] - initial_state.position[0]).abs();
                    if position_change < 1e-10 {
                        println!("    ⚠️  No position change");
                    } else {
                        println!("    ✓ Position changed by {position_change:.6}");
                    }

                    if result.diagnostics.tree_depth == 0 && max_depth > 0 {
                        println!("    ⚠️  ISSUE: Tree depth is 0 despite max_depth={max_depth}");
                    }
                }
                Err(e) => {
                    println!("  Max depth {max_depth}: ERROR {e:?}");
                }
            }
        }
    }

    // Special test: very large step size to see what happens
    println!("\n--- Testing large step size (like dual averaging produces) ---");
    let large_step_size = 10.0; // Much smaller than 10M but still large
    let integrator = LeapfrogIntegrator::new(large_step_size, mass_matrix.clone()).unwrap();
    let mut tree_builder = TreeBuilder::new(1000.0);

    match tree_builder.build(initial_state, &integrator, &model, 3) {
        Ok(result) => {
            println!(
                "Large step {}: depth={}, n_states={}, accept_prob={:.6}, divergent={}",
                large_step_size,
                result.diagnostics.tree_depth,
                result.diagnostics.n_states,
                result.diagnostics.mean_accept_prob,
                result.diagnostics.divergent
            );

            // Check if this causes immediate divergence
            if result.diagnostics.divergent {
                println!("  → Large step size causes immediate divergence, explaining depth=0");
            }
        }
        Err(e) => {
            println!("Large step size ERROR: {e:?}");
        }
    }
}
