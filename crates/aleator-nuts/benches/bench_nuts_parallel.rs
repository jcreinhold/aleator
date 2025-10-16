//! Benchmarks for parallel NUTS chain execution.
//!
//! This benchmark suite measures the performance improvements from running
//! multiple NUTS chains in parallel compared to sequential execution.
//!
//! # Design Rationale
//!
//! We benchmark parallel scaling to validate that the parallel NUTS implementation
//! provides meaningful speedups over sequential execution. The key design choices:
//!
//! - **Fair comparison**: Both sequential and parallel versions perform identical work
//! - **Realistic models**: Use simple multivariate normal to focus on NUTS overhead, not autodiff
//! - **Multiple dimensions**: Test scaling behavior as computation per sample increases
//! - **Fixed sample sizes**: Ensure consistent measurement conditions
//!
//! # Performance Expectations
//!
//! - 2-4x speedup for 4 parallel chains on systems with sufficient cores
//! - Better efficiency with higher dimensional models (more computation per sample)
//! - Diminishing returns beyond the number of available cores

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use aleator_linalg::ParameterVector;
use aleator_nuts::dynamics::ModelEvaluation;
use aleator_nuts::{LogProbabilityModel, NutsConfig, NutsError, NutsSampler, ParallelNutsConfig, run_parallel_nuts};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

/// Simple multivariate normal model for benchmarking NUTS performance.
///
/// This model provides a clean baseline without autodiff complexity,
/// allowing us to focus on NUTS sampling overhead.
struct MVNormalModel {
    dimension: usize,
}

impl LogProbabilityModel for MVNormalModel {
    fn evaluate(&self, position: &ParameterVector) -> Result<ModelEvaluation, NutsError> {
        let mut log_prob = 0.0;
        let mut gradient = Vec::with_capacity(self.dimension);

        // Standard multivariate normal: log p(x) = -0.5 * ||x||²
        for &x in position.as_slice() {
            log_prob -= 0.5 * x * x;
            gradient.push(-x);
        }

        Ok(ModelEvaluation {
            log_prob,
            gradient: ParameterVector::from_slice(&gradient),
            constrained_params: position.clone(), // No constraints in this model
        })
    }

    fn dimension(&self) -> usize {
        self.dimension
    }
}

/// Benchmark single vs parallel chain execution with fair comparison.
///
/// This benchmark ensures both sequential and parallel versions do the same
/// total amount of work (same total samples across all chains).
///
/// # Performance Expectations
///
/// Parallel execution should show 2-4x speedup for 4 chains on typical hardware.
/// The improvement comes from overlapping the expensive gradient computations
/// and tree building operations across chains.
fn bench_nuts_parallel_chains(c: &mut Criterion) {
    let mut group = c.benchmark_group("nuts_parallel_chains");
    group.sample_size(10); // Reduce sample size since NUTS is expensive

    // Fixed workload: 200 warmup + 400 samples per chain
    // These values provide sufficient burn-in while keeping benchmark time reasonable
    const WARMUP_PER_CHAIN: usize = 200;
    const SAMPLES_PER_CHAIN: usize = 400;

    // Test different numbers of chains to measure scaling
    for num_chains in [2, 4, 8] {
        let model: Arc<dyn LogProbabilityModel + Send + Sync> = Arc::new(MVNormalModel { dimension: 10 });

        // Sequential baseline: run chains one after another
        // This provides a fair comparison by doing identical total work
        group.bench_with_input(BenchmarkId::new("sequential", num_chains), &num_chains, |b, &n| {
            b.iter(|| {
                let start = Instant::now();
                let mut all_samples = Vec::new();

                for i in 0..n {
                    let config = NutsConfig::default()
                        .with_step_size(0.1)
                        .with_max_tree_depth(5)
                        .with_warmup(WARMUP_PER_CHAIN);
                    let mut sampler = NutsSampler::new(10, config).unwrap();

                    // Use slightly different initial positions like parallel version
                    let mut initial_position = ParameterVector::zeros(10);
                    if i > 0 {
                        // Perturb initial position for chains after the first
                        for j in 0..10 {
                            if let Some(elem) = initial_position.as_mut_slice().get_mut(j) {
                                *elem += (i as f64) * 0.01;
                            }
                        }
                    }

                    let results = sampler
                        .run(initial_position, WARMUP_PER_CHAIN, SAMPLES_PER_CHAIN, model.as_ref())
                        .unwrap();

                    all_samples.extend(results.samples);
                }

                let elapsed = start.elapsed();
                black_box((all_samples, elapsed))
            });
        });

        // Parallel version: run chains concurrently
        // Should show significant speedup due to parallelized gradient computation
        group.bench_with_input(BenchmarkId::new("parallel", num_chains), &num_chains, |b, &n| {
            b.iter(|| {
                let start = Instant::now();

                let config = ParallelNutsConfig {
                    num_chains: n,
                    nuts_config: NutsConfig::default()
                        .with_step_size(0.1)
                        .with_max_tree_depth(5)
                        .with_warmup(WARMUP_PER_CHAIN),
                    num_warmup: WARMUP_PER_CHAIN,
                    num_samples: SAMPLES_PER_CHAIN,
                    dispersed_initialization: true,
                };

                let initial_position = ParameterVector::zeros(10);
                let results = run_parallel_nuts(Arc::clone(&model), initial_position, config).unwrap();

                let elapsed = start.elapsed();
                black_box((results, elapsed))
            });
        });
    }

    group.finish();
}

/// Benchmark parallel scaling with different problem dimensions.
///
/// This tests how well the parallel implementation scales as the problem
/// size increases. Larger dimensions mean more computation per sample,
/// which should show better parallel efficiency.
///
/// # Design Rationale
///
/// Higher dimensional models have more expensive gradient computations,
/// providing more work to parallelize. We expect better parallel efficiency
/// (closer to linear speedup) as dimension increases.
fn bench_parallel_scaling_by_dimension(c: &mut Criterion) {
    let mut group = c.benchmark_group("parallel_scaling_dimension");
    group.sample_size(8); // Reduce sample size for longer benchmarks

    const NUM_CHAINS: usize = 4;
    const WARMUP: usize = 150;
    const SAMPLES: usize = 200;

    // Test dimensions from small (overhead-dominated) to large (compute-dominated)
    for dimension in [5, 10, 20, 50] {
        let model: Arc<dyn LogProbabilityModel + Send + Sync> = Arc::new(MVNormalModel { dimension });

        // Sequential baseline: 4 chains run one after another
        group.bench_with_input(
            BenchmarkId::new("sequential_4chains", dimension),
            &dimension,
            |b, &d| {
                b.iter(|| {
                    let mut all_samples = Vec::new();

                    for _ in 0..NUM_CHAINS {
                        let config = NutsConfig::default()
                            .with_step_size(0.1)
                            .with_max_tree_depth(5)
                            .with_warmup(WARMUP);
                        let mut sampler = NutsSampler::new(d, config).unwrap();

                        let initial_position = ParameterVector::zeros(d);
                        let results = sampler.run(initial_position, WARMUP, SAMPLES, model.as_ref()).unwrap();

                        all_samples.extend(results.samples);
                    }

                    black_box(all_samples)
                });
            },
        );

        // Parallel version with 4 chains
        // Should show better speedup for higher dimensions
        group.bench_with_input(BenchmarkId::new("parallel_4chains", dimension), &dimension, |b, &d| {
            b.iter(|| {
                let config = ParallelNutsConfig {
                    num_chains: NUM_CHAINS,
                    nuts_config: NutsConfig::default()
                        .with_step_size(0.1)
                        .with_max_tree_depth(5)
                        .with_warmup(WARMUP),
                    num_warmup: WARMUP,
                    num_samples: SAMPLES,
                    dispersed_initialization: true,
                };

                let initial_position = ParameterVector::zeros(d);
                let results = run_parallel_nuts(Arc::clone(&model), initial_position, config).unwrap();

                black_box(results)
            });
        });
    }

    group.finish();
}

/// Benchmark NUTS configuration overhead to validate optimal settings.
///
/// This measures how different NUTS configuration parameters affect performance,
/// helping users choose settings that balance accuracy with speed.
///
/// # Design Rationale
///
/// NUTS has several tuning parameters that significantly affect performance:
/// - `max_tree_depth`: Limits trajectory length, higher = more expensive
/// - `step_size`: Affects acceptance rate and computation per step
///
/// We benchmark these to provide guidance on reasonable defaults.
fn bench_nuts_configuration_performance(c: &mut Criterion) {
    let mut group = c.benchmark_group("nuts_configuration");
    group.sample_size(15);

    let model: Arc<dyn LogProbabilityModel + Send + Sync> = Arc::new(MVNormalModel { dimension: 10 });
    let initial_position = ParameterVector::zeros(10);

    // Test different maximum tree depths
    // Higher depths allow longer trajectories but cost more computation
    for max_depth in [3, 5, 8, 10] {
        group.bench_with_input(
            BenchmarkId::new("max_tree_depth", max_depth),
            &max_depth,
            |b, &depth| {
                b.iter(|| {
                    let config = NutsConfig::default()
                        .with_step_size(0.1)
                        .with_max_tree_depth(depth)
                        .with_warmup(100);

                    let mut sampler = NutsSampler::new(10, config).unwrap();
                    let results = sampler.run(initial_position.clone(), 100, 200, model.as_ref()).unwrap();

                    black_box(results)
                });
            },
        );
    }

    // Test different step sizes
    // Smaller steps = higher acceptance but more expensive per sample
    for step_size in [0.05, 0.1, 0.2, 0.5] {
        let step_size_millis = (step_size * 1000.0) as u32; // Convert for BenchmarkId
        group.bench_with_input(BenchmarkId::new("step_size", step_size_millis), &step_size, |b, &ss| {
            b.iter(|| {
                let config = NutsConfig::default()
                    .with_step_size(ss)
                    .with_max_tree_depth(6)
                    .with_warmup(100);

                let mut sampler = NutsSampler::new(10, config).unwrap();
                let results = sampler.run(initial_position.clone(), 100, 200, model.as_ref()).unwrap();

                black_box(results)
            });
        });
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_nuts_parallel_chains,
    bench_parallel_scaling_by_dimension,
    bench_nuts_configuration_performance
);
criterion_main!(benches);
