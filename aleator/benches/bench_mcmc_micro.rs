//! Stable micro-benchmarks for MCMC performance analysis.
//!
//! This benchmark suite focuses on isolating specific performance characteristics
//! of the MCMC implementation with stable, repeatable measurements:
//! 1. **Hot Path Isolation**: Measures individual operations without full MCMC overhead
//! 2. **Deterministic Workloads**: Fixed operations with predictable execution time
//! 3. **Statistical Rigor**: Large sample sizes for reliable measurements
//! 4. **Regression Testing**: Suitable for performance regression detection

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use aleator::metropolis_hastings::MCMCContext;
use aleator::metropolis_hastings::exact_conditional::CompactDistribution;
use aleator_core::distributions::{Distribution, bernoulli, beta, categorical, gamma, normal, uniform};
use aleator_core::sampling::new_rng_seeded;
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use std::time::Duration;

// ============================================================================
// Hot Path Micro-Benchmarks
// ============================================================================

/// Benchmark the `CompactDistribution::from_distribution` hot path in isolation.
///
/// This is the critical bottleneck we optimized, measuring just the conversion
/// overhead without any MCMC context.
fn bench_from_distribution_hot_path(c: &mut Criterion) {
    let mut group = c.benchmark_group("hot_path_from_distribution");
    group.measurement_time(Duration::from_secs(30));
    group.sample_size(100);

    // Pre-create all distributions to avoid allocation overhead in benchmark
    let distributions: Vec<(&str, Box<dyn Distribution>)> = vec![
        ("normal", Box::new(normal(0.0, 1.0))),
        ("beta", Box::new(beta(2.0, 3.0))),
        ("gamma", Box::new(gamma(2.0, 1.0))),
        ("uniform", Box::new(uniform(0.0, 1.0))),
        ("bernoulli", Box::new(bernoulli(0.5))),
        ("categorical", Box::new(categorical(&[0.2, 0.3, 0.5]))),
    ];

    // Benchmark each distribution type individually for detailed analysis
    for (name, dist) in &distributions {
        group.bench_function(*name, |b| {
            b.iter(|| {
                let compact = CompactDistribution::from_distribution(dist.as_ref());
                black_box(compact)
            });
        });
    }

    // Benchmark mixed workload (realistic scenario)
    group.bench_function("mixed_workload", |b| {
        let mut dist_idx = 0;
        b.iter(|| {
            let compact =
                CompactDistribution::from_distribution(distributions[dist_idx % distributions.len()].1.as_ref());
            dist_idx += 1;
            black_box(compact)
        });
    });

    group.finish();
}

/// Benchmark MCMC context operations with parameter scaling.
///
/// Tests how context performance scales with the number of parameters.
fn bench_context_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("context_scaling");
    group.measurement_time(Duration::from_secs(30));
    group.sample_size(50);

    // Test context scaling with different parameter counts
    for n_params in [1, 5, 16, 32, 64] {
        group.bench_with_input(BenchmarkId::new("sample_scaling", n_params), &n_params, |b, &n| {
            b.iter(|| {
                let mut ctx = MCMCContext::new();
                for i in 0..n {
                    let value = ctx.sample(("param", i), &normal(0.0, 1.0)).unwrap();
                    black_box(value);
                }
            });
        });
    }

    group.finish();
}

/// Benchmark MCMC proposal generation in isolation.
///
/// Measures just the mathematical proposal operations without trace overhead.
fn bench_proposal_generation(c: &mut Criterion) {
    let mut group = c.benchmark_group("proposal_generation");
    group.measurement_time(Duration::from_secs(30));
    group.sample_size(100);

    let mut rng = new_rng_seeded(42);

    // Test different distribution types
    let distributions = vec![
        ("normal", CompactDistribution::normal(0.0, 1.0)),
        ("beta", CompactDistribution::beta(2.0, 3.0)),
        ("gamma", CompactDistribution::gamma(2.0, 1.0)),
        ("uniform", CompactDistribution::uniform(0.0, 1.0)),
        ("bernoulli", CompactDistribution::bernoulli(0.5)),
        ("categorical", CompactDistribution::categorical(5)),
    ];

    for (name, compact_dist) in distributions {
        group.bench_function(name, |b| {
            b.iter(|| {
                let proposal = compact_dist.propose(0.5, 0.1, &mut rng);
                black_box(proposal)
            });
        });
    }

    group.finish();
}

/// Benchmark RNG overhead to establish baseline cost.
///
/// Measures the cost of random number generation to separate from algorithmic overhead.
fn bench_rng_overhead(c: &mut Criterion) {
    let mut group = c.benchmark_group("rng_baseline");
    group.measurement_time(Duration::from_secs(30));
    group.sample_size(100);

    let mut rng = new_rng_seeded(42);

    group.bench_function("f64", |b| {
        b.iter(|| {
            let value = rng.f64();
            black_box(value)
        });
    });

    group.bench_function("normal_sample", |b| {
        let dist = normal(0.0, 1.0);
        b.iter(|| {
            let value = dist.sample(&mut rng);
            black_box(value)
        });
    });

    group.finish();
}

// ============================================================================
// Throughput Benchmarks
// ============================================================================

/// Benchmark operations per second for throughput analysis.
///
/// These benchmarks measure how many operations can be performed in a fixed
/// time window, providing throughput metrics less sensitive to timing jitter.
fn bench_throughput_metrics(c: &mut Criterion) {
    let mut group = c.benchmark_group("throughput");
    group.measurement_time(Duration::from_secs(60)); // Longer for stability
    group.sample_size(50);

    // CompactDistribution creation throughput
    let normal_dist = normal(0.0, 1.0);
    group.throughput(criterion::Throughput::Elements(1));
    group.bench_function("from_distribution_ops_per_sec", |b| {
        b.iter(|| {
            let compact = CompactDistribution::from_distribution(&normal_dist);
            black_box(compact)
        });
    });

    // Proposal generation throughput
    let compact = CompactDistribution::normal(0.0, 1.0);
    let mut rng = new_rng_seeded(42);
    group.bench_function("proposal_ops_per_sec", |b| {
        b.iter(|| {
            let proposal = compact.propose(0.5, 0.1, &mut rng);
            black_box(proposal)
        });
    });

    group.finish();
}

// ============================================================================
// Regression Test Benchmarks
// ============================================================================

/// Minimal MCMC benchmark for regression testing.
///
/// This benchmark provides a stable baseline for detecting performance
/// regressions across different code versions. It uses a simple model
/// with deterministic characteristics.
fn bench_mcmc_regression_baseline(c: &mut Criterion) {
    let mut group = c.benchmark_group("regression_baseline");
    group.measurement_time(Duration::from_secs(45));
    group.sample_size(50);

    // Simple deterministic model for stable timing
    fn simple_model(ctx: &mut MCMCContext) -> Result<f64, aleator_core::ContextError> {
        // Single parameter, minimal observations
        let theta = ctx.sample("theta", &normal(0.0, 1.0))?;

        // Fixed number of observations for consistent workload
        for i in 0..5 {
            ctx.observe(("obs", i), &normal(theta, 0.5), 0.0)?;
        }

        Ok(theta)
    }

    use aleator::inference::MCMCConfig;
    use aleator::metropolis_hastings::{MCMCSampler, MetropolisHastings};

    let mcmc = MetropolisHastings::new(0.5).unwrap();
    // Fixed, small workload for consistent timing
    let config = MCMCConfig::new()
        .chains(1)
        .warmup(50) // Minimal warmup
        .samples(100) // Small sample count
        .seed(Some(42)); // Deterministic

    group.bench_function("simple_mcmc_baseline", |b| {
        b.iter(|| {
            let result = mcmc.sample(simple_model, config.clone()).unwrap();
            black_box(result.samples.len())
        });
    });

    group.finish();
}

// ============================================================================
// Benchmark Groups
// ============================================================================

criterion_group!(
    micro_benchmarks,
    bench_from_distribution_hot_path,
    bench_context_scaling,
    bench_proposal_generation,
    bench_rng_overhead,
    bench_throughput_metrics,
    bench_mcmc_regression_baseline
);

criterion_main!(micro_benchmarks);
