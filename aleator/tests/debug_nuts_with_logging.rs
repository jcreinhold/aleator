//! Debug NUTS with proper tracing setup to see the logs.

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
use tracing_subscriber::EnvFilter;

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
fn test_nuts_with_full_logging() {
    // Set up tracing subscriber
    let subscriber = tracing_subscriber::FmtSubscriber::builder()
        .with_env_filter(EnvFilter::new("aleator::nuts::tree=debug"))
        .with_target(false)
        .with_thread_ids(false)
        .with_thread_names(false)
        .without_time()
        .finish();

    let _guard = tracing::subscriber::set_default(subscriber);

    println!("NUTS WITH FULL LOGGING");
    println!("======================");

    let model = SimpleGaussianModel { target_mean: 1.0 };
    let mut rng = Rng::with_seed(42);

    let initial_position = ParameterVector::from_slice(&[0.0]);
    let mass_matrix = CovarianceMatrix::identity(1);
    let integrator = LeapfrogIntegrator::new(0.1, mass_matrix.clone()).unwrap();

    let initial_state = HamiltonianState::new(initial_position, &model, &mass_matrix, &mut rng).unwrap();

    println!(
        "Initial state: position={:?}, energy={:.6}",
        initial_state.position.as_slice(),
        initial_state.energy
    );

    let mut tree_builder = TreeBuilder::new(1000.0);

    // Test depth 1 specifically since that's where the issue occurs
    println!("\n--- Building tree at depth 1 ---");

    let result = tree_builder.build(
        initial_state.clone(),
        &integrator,
        &model,
        1, // Depth 1 is where the problem occurs
    );

    match result {
        Ok(tree_result) => {
            println!("Final result:");
            println!("  position: {:?}", tree_result.state.position.as_slice());
            println!("  energy: {:.6}", tree_result.state.energy);
            println!("  tree_depth: {}", tree_result.diagnostics.tree_depth);
            println!("  n_states: {}", tree_result.diagnostics.n_states);
            println!("  mean_accept_prob: {:.6}", tree_result.diagnostics.mean_accept_prob);

            let position_change = (tree_result.state.position[0] - initial_state.position[0]).abs();
            if position_change < 1e-10 {
                println!("  ⚠️  ISSUE: Position did not change at depth 1!");
            } else {
                println!("  ✓ Position changed by {:.8}", position_change);
            }
        }
        Err(e) => {
            println!("ERROR: {:?}", e);
        }
    }
}
