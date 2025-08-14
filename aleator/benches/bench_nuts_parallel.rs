//! Benchmarks for parallel NUTS chain execution.
//!
//! This benchmark suite measures the performance improvements from running
//! multiple NUTS chains in parallel compared to sequential execution.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use aleator::linalg::ParameterVector;
use aleator::nuts::{LogProbabilityModel, NutsConfig, NutsError, NutsSampler, ParallelNutsConfig, run_parallel_nuts};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

/// Simple multivariate normal model for benchmarking.
struct MVNormalModel {
    dimension: usize,
}

// Need Send + Sync for parallel execution
unsafe impl Send for MVNormalModel {}
unsafe impl Sync for MVNormalModel {}

impl LogProbabilityModel for MVNormalModel {
    fn log_prob_and_gradient(&self, position: &ParameterVector) -> Result<(f64, ParameterVector), NutsError> {
        let mut log_prob = 0.0;
        let mut gradient = Vec::with_capacity(self.dimension);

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

/// Benchmark single vs parallel chain execution with fair comparison.
///
/// This benchmark ensures both sequential and parallel versions do the same
/// total amount of work (same total samples across all chains).
fn bench_nuts_parallel_chains(c: &mut Criterion) {
    let mut group = c.benchmark_group("nuts_parallel_chains");
    group.sample_size(10); // Reduce sample size since NUTS is expensive

    // Fixed workload: 200 warmup + 400 samples per chain
    const WARMUP_PER_CHAIN: usize = 200;
    const SAMPLES_PER_CHAIN: usize = 400;

    // Test different numbers of chains
    for num_chains in [2, 4, 8] {
        let model: Arc<dyn LogProbabilityModel + Send + Sync> = Arc::new(MVNormalModel { dimension: 10 });

        // Sequential baseline: run chains one after another
        group.bench_with_input(BenchmarkId::new("sequential", num_chains), &num_chains, |b, &n| {
            b.iter(|| {
                let start = Instant::now();
                let mut all_samples = Vec::new();

                for i in 0..n {
                    let mut sampler = NutsSampler::new(
                        10,
                        NutsConfig {
                            initial_step_size: 0.1,
                            max_tree_depth: 5,
                            max_warmup_iterations: WARMUP_PER_CHAIN,
                            ..Default::default()
                        },
                    )
                    .unwrap();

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
        group.bench_with_input(BenchmarkId::new("parallel", num_chains), &num_chains, |b, &n| {
            b.iter(|| {
                let start = Instant::now();

                let config = ParallelNutsConfig {
                    num_chains: n,
                    nuts_config: NutsConfig {
                        initial_step_size: 0.1,
                        max_tree_depth: 5,
                        max_warmup_iterations: WARMUP_PER_CHAIN,
                        ..Default::default()
                    },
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
fn bench_parallel_scaling_by_dimension(c: &mut Criterion) {
    let mut group = c.benchmark_group("parallel_scaling_dimension");
    group.sample_size(10); // Reduce sample size for longer benchmarks

    const NUM_CHAINS: usize = 4;
    const WARMUP: usize = 150;
    const SAMPLES: usize = 200;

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
                        let mut sampler = NutsSampler::new(
                            d,
                            NutsConfig {
                                initial_step_size: 0.1,
                                max_tree_depth: 5,
                                max_warmup_iterations: WARMUP,
                                ..Default::default()
                            },
                        )
                        .unwrap();

                        let initial_position = ParameterVector::zeros(d);
                        let results = sampler.run(initial_position, WARMUP, SAMPLES, model.as_ref()).unwrap();

                        all_samples.extend(results.samples);
                    }

                    black_box(all_samples)
                });
            },
        );

        // Parallel version with 4 chains
        group.bench_with_input(BenchmarkId::new("parallel_4chains", dimension), &dimension, |b, &d| {
            b.iter(|| {
                let config = ParallelNutsConfig {
                    num_chains: NUM_CHAINS,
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

                let initial_position = ParameterVector::zeros(d);
                let results = run_parallel_nuts(Arc::clone(&model), initial_position, config).unwrap();

                black_box(results)
            });
        });
    }

    group.finish();
}

criterion_group!(benches, bench_nuts_parallel_chains, bench_parallel_scaling_by_dimension);
criterion_main!(benches);
