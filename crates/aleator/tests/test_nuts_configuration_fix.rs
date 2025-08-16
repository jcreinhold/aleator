//! Test if proper NUTS configuration resolves the stagnation issue.

#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]

use aleator::{
    linalg::ParameterVector,
    nuts::{
        error::NutsResult,
        hamiltonian::LogProbabilityModel,
        sampler::{NutsConfig, NutsSampler},
    },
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
fn test_nuts_configuration_fixes_stagnation() {
    println!("TESTING NUTS CONFIGURATION FIXES");
    println!("=================================");

    let model = SimpleGaussianModel { target_mean: 1.0 };
    let initial_position = ParameterVector::from_slice(&[0.0]);

    println!("Initial position: {:?}", initial_position.as_slice());

    // Test different configurations
    let configs = [
        (0.6, 6, "Lower target accept, deeper trees"),
        (0.7, 8, "Moderate target accept, deeper trees"),
        (0.5, 10, "Very low target accept, very deep trees"),
    ];

    for (target_accept, max_depth, description) in configs {
        println!("\n--- {description} ---");
        println!("  target_accept={target_accept}, max_tree_depth={max_depth}");

        let config = NutsConfig {
            initial_step_size: 0.1,
            max_tree_depth: max_depth,
            target_accept_prob: target_accept,
            use_dense_mass_matrix: false,
            energy_threshold: 1000.0,
            max_warmup_iterations: 200,
            diagonal_preconditioning_iters: 50,
            enable_divergence_recovery: true,
            initialization_strategy: aleator::nuts::sampler::InitializationStrategy::Simple,
        };

        let mut sampler = NutsSampler::new(1, config).unwrap(); // dimension = 1

        // Run NUTS sampling
        let num_warmup = 50;
        let num_samples = 20;

        match sampler.run(initial_position.clone(), num_warmup, num_samples, &model) {
            Ok(results) => {
                let all_positions: Vec<f64> = results.samples.iter().map(|p| p[0]).collect();

                // Show some sample info
                if let Some(info) = results.sample_info.last() {
                    println!("  Final step size: {:.6}", results.final_step_size);
                    println!("  Last sample accept prob: {:.4}", info.accept_stat);
                    println!("  Last tree depth: {}", info.tree_depth);
                }

                // Analyze results
                if all_positions.is_empty() {
                    println!("    ⚠️  NO SAMPLES: No samples returned");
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

                    println!("  Results:");
                    println!("    Mean position: {mean_pos:.6} (target: 1.0)");
                    println!("    Range: [{min_pos:.6}, {max_pos:.6}] (width: {range:.6})");
                    println!("    Unique positions: {}/{}", unique_count, all_positions.len());

                    if unique_count == 1 {
                        println!("    ⚠️  STAGNATION: All samples identical");
                    } else if range < 0.01 {
                        println!("    ⚠️  POOR MIXING: Very small range");
                    } else if unique_count > all_positions.len() / 2 {
                        println!("    ✓ GOOD MIXING: High diversity");
                    } else {
                        println!("    ~ MODERATE MIXING: Some repetition");
                    }
                }
            }
            Err(e) => {
                println!("  ⚠️  SAMPLING FAILED: {e:?}");
            }
        }
    }
}
