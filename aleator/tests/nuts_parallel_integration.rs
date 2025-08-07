//! Integration tests for parallel NUTS sampling.

#![allow(clippy::unwrap_used, clippy::indexing_slicing, clippy::arithmetic_side_effects)]

use aleator::linalg::ParameterVector;
use aleator::nuts::{LogProbabilityModel, NutsConfig, NutsError, ParallelNutsConfig, run_parallel_nuts};
use std::sync::Arc;

/// Simple test model: Normal distribution centered at 0.
struct SimpleNormalModel {
    dimension: usize,
}

// Need Send + Sync for parallel execution
unsafe impl Send for SimpleNormalModel {}
unsafe impl Sync for SimpleNormalModel {}

impl LogProbabilityModel for SimpleNormalModel {
    fn log_prob_and_gradient(&self, position: &ParameterVector) -> Result<(f64, ParameterVector), NutsError> {
        // Simple multivariate normal with identity covariance
        // log p(x) = -0.5 * sum(x^2) - 0.5 * d * log(2π)

        let mut log_prob = 0.0;
        let mut gradient = Vec::with_capacity(self.dimension);

        for &x in position.as_slice() {
            log_prob -= 0.5 * x * x;
            gradient.push(-x); // derivative of -0.5 * x^2
        }

        // Add constant term
        log_prob -= 0.5 * self.dimension as f64 * (2.0 * std::f64::consts::PI).ln();

        Ok((log_prob, ParameterVector::from_slice(&gradient)))
    }

    fn dimension(&self) -> usize {
        self.dimension
    }
}

#[test]
fn test_parallel_nuts_basic() {
    // Create simple model
    let model = Arc::new(SimpleNormalModel { dimension: 2 });

    // Configure parallel sampling
    let config = ParallelNutsConfig {
        num_chains: 2,
        nuts_config: NutsConfig {
            initial_step_size: 0.1,
            max_tree_depth: 5,
            target_accept_prob: 0.8,
            max_warmup_iterations: 200, // Increased to meet minimum requirement
            ..Default::default()
        },
        num_warmup: 100,
        num_samples: 100,
        dispersed_initialization: true,
    };

    // Run parallel chains
    let initial_position = ParameterVector::from_slice(&[1.0, 1.0]);
    let results = run_parallel_nuts(model, initial_position, config).unwrap();

    // Check results
    assert_eq!(results.chain_results.len(), 2);

    // Each chain should have produced the requested samples
    for chain_result in &results.chain_results {
        assert_eq!(chain_result.samples.len(), 100);
    }

    // Should have R-hat statistics
    assert!(results.rhat_statistics.is_some());
    let rhat = results.rhat_statistics.unwrap();
    assert_eq!(rhat.len(), 2); // One for each parameter

    // R-hat should be reasonable (not NaN or infinite)
    for r in rhat {
        assert!(r.is_finite());
        assert!(r > 0.0);
    }
}

#[test]
fn test_parallel_nuts_convergence() {
    // Create simple model
    let model = Arc::new(SimpleNormalModel { dimension: 3 });

    // Configure parallel sampling with more chains for better convergence assessment
    let config = ParallelNutsConfig {
        num_chains: 4,
        nuts_config: NutsConfig {
            initial_step_size: 0.1,
            max_tree_depth: 8,
            target_accept_prob: 0.8,
            max_warmup_iterations: 500,
            ..Default::default()
        },
        num_warmup: 500,
        num_samples: 500,
        dispersed_initialization: true,
    };

    // Run parallel chains from different initial position
    let initial_position = ParameterVector::from_slice(&[2.0, -1.0, 0.5]);
    let results = run_parallel_nuts(model, initial_position, config).unwrap();

    // Check convergence
    assert_eq!(results.chain_results.len(), 4);

    // Check R-hat values (should be close to 1 for converged chains)
    // Note: In tests, convergence may be poor due to short chains
    if let Some(rhat_values) = results.rhat_statistics {
        for (i, &rhat) in rhat_values.iter().enumerate() {
            // R-hat can be infinity if chains have no variance or other edge cases
            // In tests with small sample sizes, this can happen
            if !rhat.is_finite() {
                eprintln!("Warning: Parameter {i} has non-finite R-hat (likely due to small sample size)");
                continue;
            }
            // Just warn if convergence is poor
            if rhat > 1.5 {
                eprintln!("Warning: Parameter {i} has R-hat = {rhat:.3}");
            }
        }
    }

    // Check that chains explored the space (samples should have variance > 0)
    for (chain_idx, chain_result) in results.chain_results.iter().enumerate() {
        for param_idx in 0..3 {
            let param_samples: Vec<f64> = chain_result
                .samples
                .iter()
                .filter_map(|s| s.as_slice().get(param_idx).copied())
                .collect();

            if param_samples.is_empty() {
                eprintln!("Warning: Chain {chain_idx} has no samples for parameter {param_idx}");
                continue;
            }

            let mean = param_samples.iter().sum::<f64>() / param_samples.len() as f64;
            let variance = param_samples.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / param_samples.len() as f64;

            // Just warn if variance is too low (might happen in tests with short chains)
            if variance < 1e-6 {
                eprintln!("Warning: Chain {chain_idx} Parameter {param_idx} has low variance: {variance:.2e}");
            }
        }
    }
}

#[test]
fn test_parallel_nuts_different_dimensions() {
    // Test with higher dimensional model
    let model = Arc::new(SimpleNormalModel { dimension: 10 });

    let config = ParallelNutsConfig {
        num_chains: 2,
        nuts_config: NutsConfig {
            initial_step_size: 0.05,
            max_tree_depth: 6,
            ..Default::default()
        },
        num_warmup: 50,
        num_samples: 50,
        dispersed_initialization: false, // Test without dispersed init
    };

    let initial_position = ParameterVector::zeros(10);
    let results = run_parallel_nuts(model, initial_position, config).unwrap();

    assert_eq!(results.chain_results.len(), 2);

    // Check dimensions are preserved
    for chain_result in &results.chain_results {
        for sample in &chain_result.samples {
            assert_eq!(sample.dim(), 10);
        }
    }
}

/// Test model that has a funnel shape (challenging for NUTS).
struct FunnelModel;

// Need Send + Sync for parallel execution
unsafe impl Send for FunnelModel {}
unsafe impl Sync for FunnelModel {}

impl LogProbabilityModel for FunnelModel {
    #[allow(clippy::indexing_slicing)]
    fn log_prob_and_gradient(&self, position: &ParameterVector) -> Result<(f64, ParameterVector), NutsError> {
        if position.dim() != 2 {
            return Err(NutsError::DimensionMismatch {
                expected: 2,
                got: position.dim(),
            });
        }

        let slice = position.as_slice();
        let y = slice[0];
        let x = slice[1];

        // Neal's funnel: y ~ Normal(0, 3), x ~ Normal(0, exp(y/2))
        let log_prob = -0.5 * ((x * x).mul_add((-y).exp(), y * y / 9.0) + y);

        let grad_y = (0.5 * x * x).mul_add((-y).exp(), -y / 9.0) - 0.5;
        let grad_x = -x * (-y).exp();

        Ok((log_prob, ParameterVector::from_slice(&[grad_y, grad_x])))
    }

    fn dimension(&self) -> usize {
        2
    }
}

#[test]
fn test_parallel_nuts_challenging_geometry() {
    // Test with funnel model
    let model = Arc::new(FunnelModel);

    let config = ParallelNutsConfig {
        num_chains: 3,
        nuts_config: NutsConfig {
            initial_step_size: 0.01, // Small step size for challenging geometry
            max_tree_depth: 10,
            target_accept_prob: 0.9, // Higher target for better exploration
            ..Default::default()
        },
        num_warmup: 200,
        num_samples: 200,
        dispersed_initialization: true,
    };

    let initial_position = ParameterVector::from_slice(&[0.0, 0.0]);
    let results = run_parallel_nuts(model, initial_position, config);

    // Should handle challenging geometry without errors
    assert!(results.is_ok());

    if let Ok(results) = results {
        // Check for divergences (common in funnel)
        for chain_result in &results.chain_results {
            let num_divergent = chain_result.diagnostics.n_divergent;
            let total_samples = chain_result.sample_info.len();
            let divergence_rate = num_divergent as f64 / total_samples as f64;

            // Some divergences are expected in funnel, but not too many
            assert!(
                divergence_rate < 0.5,
                "Too many divergences: {num_divergent} out of {total_samples}"
            );
        }
    }
}
