//! Unified MCMC benchmarks with configurable measurement duration.
//!
//! This benchmark suite combines quick validation and comprehensive micro-benchmarks:
//! 1. **Hot Path Isolation**: Measures individual operations without full MCMC overhead
//! 2. **Deterministic Workloads**: Fixed operations with predictable execution time
//! 3. **Statistical Rigor**: Configurable sample sizes for different use cases
//! 4. **Regression Testing**: Suitable for performance regression detection
//!
//! ## Running Benchmarks
//!
//! Quick validation (5 second measurements):
//! ```bash
//! cargo bench --bench bench_mcmc_unified -- quick
//! ```
//!
//! Comprehensive analysis (30-60 second measurements):
//! ```bash
//! cargo bench --bench bench_mcmc_unified -- micro
//! ```
//!
//! Specific benchmark:
//! ```bash
//! cargo bench --bench bench_mcmc_unified -- "from_distribution/normal"
//! ```

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use aleator::metropolis_hastings::exact_conditional::CompactDistribution;
use aleator::metropolis_hastings::{MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings};
use aleator_core::distributions::{Distribution, bernoulli, beta, categorical, gamma, normal, uniform};
use aleator_core::sampling::new_rng_seeded;
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use std::time::Duration;

// ============================================================================
// Benchmark Configuration
// ============================================================================

/// Configuration for quick benchmarks (development feedback)
struct QuickConfig;
impl QuickConfig {
    const MEASUREMENT_TIME: Duration = Duration::from_secs(5);
    const SAMPLE_SIZE: usize = 20;
}

/// Configuration for micro benchmarks (detailed analysis)
struct MicroConfig;
impl MicroConfig {
    const MEASUREMENT_TIME: Duration = Duration::from_secs(30);
    const SAMPLE_SIZE: usize = 100;
    const THROUGHPUT_TIME: Duration = Duration::from_secs(60);
    const SCALING_SAMPLE_SIZE: usize = 50;
}

// ============================================================================
// Hot Path Benchmarks
// ============================================================================

/// Benchmark the `CompactDistribution::from_distribution` hot path in isolation.
///
/// This is the critical bottleneck we optimized, measuring just the conversion
/// overhead without any MCMC context.
fn bench_from_distribution(c: &mut Criterion, quick: bool) {
    let group_name = if quick {
        "quick_from_distribution"
    } else {
        "micro_from_distribution"
    };
    let mut group = c.benchmark_group(group_name);

    if quick {
        group.measurement_time(QuickConfig::MEASUREMENT_TIME);
        group.sample_size(QuickConfig::SAMPLE_SIZE);
    } else {
        group.measurement_time(MicroConfig::MEASUREMENT_TIME);
        group.sample_size(MicroConfig::SAMPLE_SIZE);
    }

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

    // Benchmark mixed workload (realistic scenario) - only in micro mode
    if !quick {
        group.bench_function("mixed_workload", |b| {
            let mut dist_idx = 0;
            b.iter(|| {
                let compact =
                    CompactDistribution::from_distribution(distributions[dist_idx % distributions.len()].1.as_ref());
                dist_idx += 1;
                black_box(compact)
            });
        });
    }

    group.finish();
}

// ============================================================================
// Context Operations Benchmarks
// ============================================================================

/// Benchmark MCMC context operations with parameter scaling.
///
/// Tests how context performance scales with the number of parameters.
fn bench_context_scaling(c: &mut Criterion, quick: bool) {
    let group_name = if quick {
        "quick_context"
    } else {
        "micro_context_scaling"
    };
    let mut group = c.benchmark_group(group_name);

    if quick {
        group.measurement_time(QuickConfig::MEASUREMENT_TIME);
        group.sample_size(QuickConfig::SAMPLE_SIZE);
    } else {
        group.measurement_time(MicroConfig::MEASUREMENT_TIME);
        group.sample_size(MicroConfig::SCALING_SAMPLE_SIZE);
    }

    // Test different parameter counts - fewer in quick mode
    let param_counts = if quick { vec![1, 5, 16] } else { vec![1, 5, 16, 32, 64] };

    for n_params in param_counts {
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

// ============================================================================
// Proposal Generation Benchmarks
// ============================================================================

/// Benchmark MCMC proposal generation in isolation.
///
/// Measures just the mathematical proposal operations without trace overhead.
fn bench_proposal_generation(c: &mut Criterion, quick: bool) {
    let group_name = if quick {
        "quick_proposal"
    } else {
        "micro_proposal_generation"
    };
    let mut group = c.benchmark_group(group_name);

    if quick {
        group.measurement_time(QuickConfig::MEASUREMENT_TIME);
        group.sample_size(QuickConfig::SAMPLE_SIZE);
    } else {
        group.measurement_time(MicroConfig::MEASUREMENT_TIME);
        group.sample_size(MicroConfig::SAMPLE_SIZE);
    }

    let mut rng = new_rng_seeded(42);

    // Test different distribution types - subset for quick mode
    let distributions = if quick {
        vec![
            ("normal", CompactDistribution::normal(0.0, 1.0)),
            ("beta", CompactDistribution::beta(2.0, 3.0)),
            ("gamma", CompactDistribution::gamma(2.0, 1.0)),
        ]
    } else {
        vec![
            ("normal", CompactDistribution::normal(0.0, 1.0)),
            ("beta", CompactDistribution::beta(2.0, 3.0)),
            ("gamma", CompactDistribution::gamma(2.0, 1.0)),
            ("uniform", CompactDistribution::uniform(0.0, 1.0)),
            ("bernoulli", CompactDistribution::bernoulli(0.5)),
            ("categorical", CompactDistribution::categorical(5)),
        ]
    };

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

// ============================================================================
// RNG Baseline Benchmarks (Micro only)
// ============================================================================

/// Benchmark RNG overhead to establish baseline cost.
///
/// Measures the cost of random number generation to separate from algorithmic overhead.
fn bench_rng_overhead(c: &mut Criterion) {
    let mut group = c.benchmark_group("micro_rng_baseline");
    group.measurement_time(MicroConfig::MEASUREMENT_TIME);
    group.sample_size(MicroConfig::SAMPLE_SIZE);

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
// Throughput Benchmarks (Micro only)
// ============================================================================

/// Benchmark operations per second for throughput analysis.
///
/// These benchmarks measure how many operations can be performed in a fixed
/// time window, providing throughput metrics less sensitive to timing jitter.
fn bench_throughput_metrics(c: &mut Criterion) {
    let mut group = c.benchmark_group("micro_throughput");
    group.measurement_time(MicroConfig::THROUGHPUT_TIME);
    group.sample_size(MicroConfig::SCALING_SAMPLE_SIZE);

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
fn bench_regression_baseline(c: &mut Criterion, quick: bool) {
    let group_name = if quick {
        "quick_regression"
    } else {
        "micro_regression_baseline"
    };
    let mut group = c.benchmark_group(group_name);

    if quick {
        group.measurement_time(QuickConfig::MEASUREMENT_TIME);
        group.sample_size(QuickConfig::SAMPLE_SIZE);
    } else {
        group.measurement_time(Duration::from_secs(45));
        group.sample_size(MicroConfig::SCALING_SAMPLE_SIZE);
    }

    // Simple deterministic model for stable timing
    fn simple_model(ctx: &mut MCMCContext) -> Result<f64, aleator_core::ContextError> {
        let theta = ctx.sample("theta", &normal(0.0, 1.0))?;

        // Fixed number of observations for consistent workload
        for i in 0..5 {
            ctx.observe(("obs", i), &normal(theta, 0.5), 0.0)?;
        }

        Ok(theta)
    }

    let mcmc = MetropolisHastings::new(0.5).unwrap();

    // Different workload sizes for quick vs micro
    let config = if quick {
        MCMCConfig::new().chains(1).warmup(10).samples(20).seed(Some(42))
    } else {
        MCMCConfig::new().chains(1).warmup(50).samples(100).seed(Some(42))
    };

    let benchmark_name = if quick { "simple_mcmc" } else { "simple_mcmc_baseline" };
    group.bench_function(benchmark_name, |b| {
        b.iter(|| {
            let result = mcmc.sample(simple_model, config.clone()).unwrap();
            black_box(result.samples.len())
        });
    });

    group.finish();
}

// ============================================================================
// Quick Benchmark Groups
// ============================================================================

fn quick_benchmarks(c: &mut Criterion) {
    bench_from_distribution(c, true);
    bench_context_scaling(c, true);
    bench_proposal_generation(c, true);
    bench_regression_baseline(c, true);
}

// ============================================================================
// Micro Benchmark Groups
// ============================================================================

fn micro_benchmarks(c: &mut Criterion) {
    bench_from_distribution(c, false);
    bench_context_scaling(c, false);
    bench_proposal_generation(c, false);
    bench_rng_overhead(c);
    bench_throughput_metrics(c);
    bench_regression_baseline(c, false);
}

// ============================================================================
// Criterion Configuration
// ============================================================================

criterion_group!(quick, quick_benchmarks);
criterion_group!(micro, micro_benchmarks);
criterion_main!(quick, micro);
