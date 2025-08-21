//! Final integration test for NUTS implementation with all fixes applied

#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]

use aleator_linalg::ParameterVector;
use aleator_nuts::{
    NutsConfig, NutsResult,
    dynamics::LogProbabilityModel,
    trajectory::{InitializationStrategy, NutsSampler},
};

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
    println!("FINAL NUTS INTEGRATION TEST - ALL FIXES APPLIED");
    println!("===============================================");

    let model = SimpleGaussianModel { target_mean: 1.0 };
    let initial_position = ParameterVector::from_slice(&[0.0]);

    println!("Initial position: {:?}", initial_position.as_slice());

    // Use smaller, more reasonable configuration for debugging
    let config = NutsConfig {
        chains: 1,
        sequential: false,
        seed: Some(42),
        warmup: 1000, // Very short for debugging
        samples: 1000,
        initial_step_size: 0.1,           // Much smaller initial step size
        find_reasonable_step_size: false, // Use the configured step size directly
        max_tree_depth: 10,               // Stan's default
        target_accept_prob: 0.8,          // Stan's default
        use_dense_mass_matrix: false,
        diagonal_preconditioning_iters: 5,
        energy_threshold: 1000.0,
        enable_divergence_recovery: true,
        initialization_strategy: InitializationStrategy::Simple,
    };

    println!(
        "Configuration: target_accept={}, max_tree_depth={}, initial_step_size={}",
        config.target_accept_prob, config.max_tree_depth, config.initial_step_size
    );

    let mut sampler = NutsSampler::new(1, config).unwrap(); // dimension = 1

    // Run NUTS sampling
    let num_warmup = 1000;
    let num_samples = 1000;

    match sampler.run(initial_position, num_warmup, num_samples, &model) {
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
            if all_positions.is_empty() {
                panic!("No samples returned");
            } else {
                let mean_pos = all_positions.iter().sum::<f64>() / all_positions.len() as f64;
                let min_pos = all_positions.iter().fold(f64::INFINITY, |a, &b| a.min(b));
                let max_pos = all_positions.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
                let range = max_pos - min_pos;

                // Count unique values (within reasonable precision)
                let mut rounded_positions: Vec<i32> =
                    all_positions.iter().map(|&x| (x * 1000.0).round() as i32).collect();
                rounded_positions.sort_unstable();
                rounded_positions.dedup();
                let unique_count = rounded_positions.len();

                println!("Results Analysis:");
                println!(
                    "  Mean position: {:.6} (target: 1.0, error: {:.6})",
                    mean_pos,
                    (mean_pos - 1.0).abs()
                );
                println!("  Range: [{min_pos:.6}, {max_pos:.6}] (width: {range:.6})");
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
                    results.diagnostics.n_divergent < 20,
                    "Should have few divergent transitions"
                );
                assert!(
                    results.diagnostics.mean_accept_stat > 0.5,
                    "Should have reasonable acceptance rate"
                );

                println!("✅ ALL CHECKS PASSED - NUTS implementation working correctly!");
            }
        }
        Err(e) => {
            panic!("NUTS sampling failed: {e:?}");
        }
    }
}
