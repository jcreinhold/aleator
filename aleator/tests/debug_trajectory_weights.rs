//! Debug trajectory weights to understand why sampling always returns initial state.

use aleator::{
    linalg::{CovarianceMatrix, ParameterVector},
    nuts::{
        error::NutsResult,
        hamiltonian::{HamiltonianState, LogProbabilityModel},
        leapfrog::LeapfrogIntegrator,
        trajectory::TrajectoryNode,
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
fn test_trajectory_weight_calculation() {
    // Set up tracing subscriber
    let subscriber = tracing_subscriber::FmtSubscriber::builder()
        .with_env_filter(EnvFilter::new("aleator::nuts::trajectory=debug"))
        .with_target(false)
        .without_time()
        .finish();

    let _guard = tracing::subscriber::set_default(subscriber);

    println!("DEBUGGING TRAJECTORY WEIGHTS");
    println!("============================");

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

    // Manually create a leapfrog step to see the weight calculation
    let new_state = integrator.step(&initial_state, &model).unwrap();
    let energy_error = new_state.energy - initial_state.energy;

    println!(
        "After leapfrog: position={:?}, energy={:.6}, energy_error={:.8}",
        new_state.position.as_slice(),
        new_state.energy,
        energy_error
    );

    // Calculate weight using the same logic as subtree building
    let weight = if energy_error > 1000.0 {
        // divergence threshold
        0.0
    } else {
        (0.0_f64).min(-energy_error).exp()
    };
    let accept_prob = (-energy_error).exp().min(1.0);

    println!("Weight calculation:");
    println!("  energy_error = {:.8}", energy_error);
    println!("  -energy_error = {:.8}", -energy_error);
    println!("  min(0.0, -energy_error) = {:.8}", (0.0_f64).min(-energy_error));
    println!("  weight = exp(min(0.0, -energy_error)) = {:.8}", weight);
    println!("  accept_prob = exp(-energy_error).min(1.0) = {:.8}", accept_prob);

    // Now create a trajectory manually to see what happens
    let initial_node = TrajectoryNode {
        state: initial_state.clone(),
        weight: 1.0,
        accept_prob: 1.0,
    };

    let new_node = TrajectoryNode {
        state: new_state.clone(),
        weight,
        accept_prob,
    };

    println!("\nNode comparison:");
    println!(
        "  Initial node: position={:?}, weight={:.8}, accept_prob={:.8}",
        initial_node.state.position.as_slice(),
        initial_node.weight,
        initial_node.accept_prob
    );
    println!(
        "  New node:     position={:?}, weight={:.8}, accept_prob={:.8}",
        new_node.state.position.as_slice(),
        new_node.weight,
        new_node.accept_prob
    );

    // Calculate sampling probabilities
    let log_weights = vec![initial_node.weight.ln(), new_node.weight.ln()];
    let max_log_weight = log_weights.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
    let sum_exp_weights: f64 = log_weights.iter().map(|&lw| (lw - max_log_weight).exp()).sum();
    let log_sum_weight = max_log_weight + sum_exp_weights.ln();

    let initial_prob = (initial_node.weight.ln() - log_sum_weight).exp();
    let new_prob = (new_node.weight.ln() - log_sum_weight).exp();

    println!("\nSampling probabilities:");
    println!("  log_sum_weight = {:.8}", log_sum_weight);
    println!(
        "  Initial node probability = {:.8} ({:.1}%)",
        initial_prob,
        initial_prob * 100.0
    );
    println!("  New node probability = {:.8} ({:.1}%)", new_prob, new_prob * 100.0);

    if initial_prob > new_prob {
        println!("  ⚠️  Initial state has higher probability - explains why it's always selected!");
    } else {
        println!("  ✓ New state has higher probability - sampling should work correctly");
    }

    // Test multiple random samples
    println!("\nTesting multiple random samples:");
    let mut initial_count = 0;
    let mut new_count = 0;

    for i in 0..100 {
        let u = rng.f64();
        let selected_initial = u < initial_prob;

        if selected_initial {
            initial_count += 1;
        } else {
            new_count += 1;
        }

        if i < 10 {
            println!(
                "  Sample {}: u={:.6}, selected={}",
                i + 1,
                u,
                if selected_initial { "initial" } else { "new" }
            );
        }
    }

    println!(
        "Results: initial={}, new={} (should roughly match probabilities)",
        initial_count, new_count
    );
}
