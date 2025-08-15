//! Final integration test for NUTS implementation with all fixes applied

use aleator::{
    linalg::ParameterVector,
    nuts::{
        error::NutsResult,
        hamiltonian::LogProbabilityModel,
        sampler::{NutsConfig, NutsSampler},
    },
};
use tracing_subscriber;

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
fn test_final_nuts_integration_all_fixes() {
    // Set up subscriber for this test
    let _guard = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .with_test_writer()
        .try_init();

    println!("FINAL NUTS INTEGRATION TEST - ALL FIXES APPLIED");
    println!("===============================================");

    let model = SimpleGaussianModel { target_mean: 1.0 };
    let initial_position = ParameterVector::from_slice(&[0.0]);

    println!("Initial position: {:?}", initial_position.as_slice());

    // Use smaller, more reasonable configuration for debugging
    let config = NutsConfig {
        initial_step_size: 0.1,  // Much smaller initial step size
        max_tree_depth: 10,      // Stan's default
        target_accept_prob: 0.8, // Stan's default
        use_dense_mass_matrix: false,
        energy_threshold: 1000.0,
        max_warmup_iterations: 10, // Very short for debugging
        diagonal_preconditioning_iters: 5,
        enable_divergence_recovery: true,
        initialization_strategy: aleator::nuts::sampler::InitializationStrategy::Simple,
    };

    println!(
        "Configuration: target_accept={}, max_tree_depth={}, initial_step_size={}",
        config.target_accept_prob, config.max_tree_depth, config.initial_step_size
    );

    let mut sampler = NutsSampler::new(1, config).unwrap(); // dimension = 1

    // Run NUTS sampling with very short test parameters
    let num_warmup = 10;
    let num_samples = 10;

    match sampler.run(initial_position.clone(), num_warmup, num_samples, &model) {
        Ok(results) => {
            let all_positions: Vec<f64> = results.samples.iter().map(|p| p[0]).collect();

            // Show summary info
            println!("SUCCESS: NUTS sampling completed!");
            println!("Final step size: {:.6}", results.final_step_size);

            // Show all acceptance probabilities to debug
            println!("All acceptance probabilities:");
            for (i, info) in results.sample_info.iter().enumerate() {
                println!(
                    "  {}: accept_prob={:.6}, step_size={:.6}, tree_depth={}, divergent={}",
                    i, info.accept_stat, info.step_size, info.tree_depth, info.divergent
                );
            }

            if let Some(info) = results.sample_info.last() {
                println!("Last sample accept prob: {:.4}", info.accept_stat);
                println!("Last tree depth: {}", info.tree_depth);
                println!("Last step size: {:.6}", info.step_size);
            }

            // Analyze results
            if !all_positions.is_empty() {
                let mean_pos = all_positions.iter().sum::<f64>() / all_positions.len() as f64;
                let min_pos = all_positions.iter().fold(f64::INFINITY, |a, &b| a.min(b));
                let max_pos = all_positions.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
                let range = max_pos - min_pos;

                // Count unique values (within reasonable precision)
                let mut rounded_positions: Vec<i32> =
                    all_positions.iter().map(|&x| (x * 1000.0).round() as i32).collect();
                rounded_positions.sort();
                rounded_positions.dedup();
                let unique_count = rounded_positions.len();

                println!("Results Analysis:");
                println!(
                    "  Mean position: {:.6} (target: 1.0, error: {:.6})",
                    mean_pos,
                    (mean_pos - 1.0).abs()
                );
                println!("  Range: [{:.6}, {:.6}] (width: {:.6})", min_pos, max_pos, range);
                println!("  Unique positions: {}/{}", unique_count, all_positions.len());

                // Check diagnostics
                println!("Diagnostics:");
                println!("  Mean acceptance: {:.3}", results.diagnostics.mean_accept_stat);
                println!("  Divergent transitions: {}", results.diagnostics.n_divergent);
                println!("  Mean tree depth: {:.1}", results.diagnostics.mean_tree_depth);

                // Verify results
                assert!(unique_count > 1, "Should have multiple unique samples (not stagnating)");
                assert!(range > 0.1, "Should have reasonable exploration range");
                assert!(
                    (mean_pos - 1.0).abs() < 0.5,
                    "Should converge reasonably close to target"
                );
                assert!(
                    results.diagnostics.n_divergent == 0,
                    "Should have no divergent transitions"
                );
                assert!(
                    results.diagnostics.mean_accept_stat > 0.5,
                    "Should have reasonable acceptance rate"
                );

                println!("✅ ALL CHECKS PASSED - NUTS implementation working correctly!");
            } else {
                panic!("No samples returned");
            }
        }
        Err(e) => {
            panic!("NUTS sampling failed: {:?}", e);
        }
    }
}
