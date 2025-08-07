//! Analyze the speedup from parallel NUTS chain execution.
//!
//! This program measures the actual speedup achieved by running multiple
//! NUTS chains in parallel compared to sequential execution.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use aleator::linalg::ParameterVector;
use aleator::nuts::{LogProbabilityModel, NutsConfig, NutsError, NutsSampler, ParallelNutsConfig, run_parallel_nuts};
use std::sync::Arc;
use std::time::Instant;

/// Simple multivariate normal model for testing.
struct TestModel {
    dimension: usize,
}

unsafe impl Send for TestModel {}
unsafe impl Sync for TestModel {}

impl LogProbabilityModel for TestModel {
    fn log_prob_and_gradient(&self, position: &ParameterVector) -> Result<(f64, ParameterVector), NutsError> {
        let mut log_prob = 0.0;
        let mut gradient = Vec::with_capacity(self.dimension);

        // Multivariate normal with identity covariance
        for &x in position.as_slice() {
            log_prob -= 0.5 * x * x;
            gradient.push(-x);
        }

        Ok((log_prob, ParameterVector::from_slice(&gradient)))
    }

    fn dimension(&self) -> usize {
        self.dimension
    }
}

fn main() {
    println!("=== NUTS Parallel Chain Speedup Analysis ===\n");

    // Test parameters
    const DIMENSION: usize = 10;
    const WARMUP: usize = 200; // Must be >= 150 for max_adaptation_iters
    const SAMPLES: usize = 200;

    let model: Arc<dyn LogProbabilityModel + Send + Sync> = Arc::new(TestModel { dimension: DIMENSION });

    // Test with different numbers of chains
    for num_chains in [1, 2, 4, 8] {
        println!("Testing with {num_chains} chain(s):");

        // Sequential execution
        let start_seq = Instant::now();
        let mut total_samples_seq = 0;

        for i in 0..num_chains {
            let mut sampler = NutsSampler::new(
                DIMENSION,
                NutsConfig {
                    initial_step_size: 0.1,
                    max_tree_depth: 5,
                    max_warmup_iterations: WARMUP,
                    ..Default::default()
                },
            )
            .unwrap();

            // Use slightly different initial positions
            let mut initial_position = ParameterVector::zeros(DIMENSION);
            if i > 0 {
                for j in 0..DIMENSION {
                    if let Some(elem) = initial_position.as_mut_slice().get_mut(j) {
                        *elem += (i as f64) * 0.01;
                    }
                }
            }

            let results = sampler.run(initial_position, WARMUP, SAMPLES, model.as_ref()).unwrap();

            total_samples_seq += results.samples.len();
        }

        let seq_time = start_seq.elapsed();

        // Parallel execution
        let start_par = Instant::now();

        let config = ParallelNutsConfig {
            num_chains,
            nuts_config: NutsConfig {
                initial_step_size: 0.1,
                max_tree_depth: 5,
                max_warmup_iterations: WARMUP,
                ..Default::default()
            },
            num_warmup: WARMUP,
            num_samples: SAMPLES,
            dispersed_initialization: true,
        };

        let initial_position = ParameterVector::zeros(DIMENSION);
        let results = run_parallel_nuts(Arc::clone(&model), initial_position, config).unwrap();

        let par_time = start_par.elapsed();

        let total_samples_par: usize = results.chain_results.iter().map(|r| r.samples.len()).sum();

        // Calculate speedup
        let speedup = seq_time.as_secs_f64() / par_time.as_secs_f64();
        let efficiency = speedup / num_chains as f64 * 100.0;

        println!(
            "  Sequential: {:.2}s for {} samples",
            seq_time.as_secs_f64(),
            total_samples_seq
        );
        println!(
            "  Parallel:   {:.2}s for {} samples",
            par_time.as_secs_f64(),
            total_samples_par
        );
        println!("  Speedup:    {speedup:.2}x");
        println!("  Efficiency: {efficiency:.1}%");

        // Check R-hat for convergence
        if let Some(rhat_values) = &results.rhat_statistics {
            let mean_rhat = rhat_values.iter().sum::<f64>() / rhat_values.len() as f64;
            println!("  Mean R-hat: {mean_rhat:.3}");
        }

        println!();
    }

    // Test scaling with dimension
    println!("\n=== Dimension Scaling Analysis ===\n");

    for dimension in [5, 10, 20, 50] {
        println!("Dimension {dimension}: ");

        let model: Arc<dyn LogProbabilityModel + Send + Sync> = Arc::new(TestModel { dimension });
        const NUM_CHAINS: usize = 4;

        // Sequential baseline
        let start_seq = Instant::now();
        for _ in 0..NUM_CHAINS {
            let mut sampler = NutsSampler::new(
                dimension,
                NutsConfig {
                    initial_step_size: 0.1,
                    max_tree_depth: 5,
                    max_warmup_iterations: 150,
                    ..Default::default()
                },
            )
            .unwrap();

            let initial_position = ParameterVector::zeros(dimension);
            let _results = sampler.run(initial_position, 150, 100, model.as_ref()).unwrap();
        }
        let seq_time = start_seq.elapsed();

        // Parallel version
        let start_par = Instant::now();
        let config = ParallelNutsConfig {
            num_chains: NUM_CHAINS,
            nuts_config: NutsConfig {
                initial_step_size: 0.1,
                max_tree_depth: 5,
                max_warmup_iterations: 150,
                ..Default::default()
            },
            num_warmup: 150,
            num_samples: 100,
            dispersed_initialization: true,
        };

        let initial_position = ParameterVector::zeros(dimension);
        let _results = run_parallel_nuts(model, initial_position, config).unwrap();
        let par_time = start_par.elapsed();

        let speedup = seq_time.as_secs_f64() / par_time.as_secs_f64();

        println!("  Sequential: {:.2}s", seq_time.as_secs_f64());
        println!("  Parallel:   {:.2}s", par_time.as_secs_f64());
        println!("  Speedup:    {speedup:.2}x");
        println!();
    }

    // Get system info
    println!("\n=== System Info ===");
    println!("CPU cores: {}", num_cpus::get());
    println!("Physical cores: {}", num_cpus::get_physical());
}
