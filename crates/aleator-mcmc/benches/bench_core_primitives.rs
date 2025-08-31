//! Core primitive benchmarks - fundamental library operations.
//!
//! This benchmark suite tests the performance of core library primitives
//! that underpin higher-level functionality:
//!
//! 1. **Address System**: Static vs indexed vs dynamic address creation
//! 2. **Distribution Sampling**: Raw sampling performance without MCMC overhead
//! 3. **Context Operations**: `MCMCContext` fundamental operations
//! 4. **Memory Allocation**: Allocation patterns and capacity utilization

#![allow(clippy::expect_used)]

use aleator_distributions::sampling::new_rng_seeded;
use aleator_distributions::{Distribution, bernoulli, beta, categorical, gamma, normal, uniform};
use aleator_mcmc::MCMCContext;
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use std::time::Duration;

// Note: Address system benchmarks have been moved to bench_addressing.rs
// for better organization and consolidation of address-related performance tests.

// ============================================================================
// Distribution Sampling Benchmarks
// ============================================================================

/// Benchmark raw distribution sampling performance.
///
/// These establish baseline costs for random number generation and
/// mathematical transformations, separate from MCMC infrastructure overhead.
fn bench_distribution_sampling(c: &mut Criterion) {
    let mut group = c.benchmark_group("distribution_sampling");
    group.measurement_time(Duration::from_secs(15));
    group.sample_size(50);

    let mut rng = new_rng_seeded(42);

    // Normal distribution (most common in probabilistic models)
    group.bench_function("normal", |b| {
        let dist = normal(0.0, 1.0);
        b.iter(|| {
            let sample = dist.sample(&mut rng);
            black_box(sample)
        });
    });

    // Beta distribution (probabilities, proportions)
    group.bench_function("beta", |b| {
        let dist = beta(2.0, 3.0);
        b.iter(|| {
            let sample = dist.sample(&mut rng);
            black_box(sample)
        });
    });

    // Gamma distribution (positive continuous values)
    group.bench_function("gamma", |b| {
        let dist = gamma(2.0, 1.0);
        b.iter(|| {
            let sample = dist.sample(&mut rng);
            black_box(sample)
        });
    });

    // Uniform distribution (bounded values)
    group.bench_function("uniform", |b| {
        let dist = uniform(0.0, 1.0);
        b.iter(|| {
            let sample = dist.sample(&mut rng);
            black_box(sample)
        });
    });

    // Bernoulli distribution (binary outcomes)
    group.bench_function("bernoulli", |b| {
        let dist = bernoulli(0.3);
        b.iter(|| {
            let sample = dist.sample(&mut rng);
            black_box(sample)
        });
    });

    // Categorical distribution (discrete choices)
    group.bench_function("categorical", |b| {
        let dist = categorical(&[0.2, 0.3, 0.25, 0.25]);
        b.iter(|| {
            let sample = dist.sample(&mut rng);
            black_box(sample)
        });
    });

    group.finish();
}

// Note: Trace operation benchmarks have been removed as ExecutionTrace is now
// an internal implementation detail following the deep modules architecture.
// Performance of trace operations is tested indirectly through MCMC benchmarks.

// ============================================================================
// Memory Allocation Benchmarks
// ============================================================================

/// Benchmark memory allocation patterns and capacity utilization.
///
/// These tests validate our arena-like allocation strategy and help
/// tune capacity hints for optimal performance.
fn bench_memory_allocation(c: &mut Criterion) {
    let mut group = c.benchmark_group("memory_allocation");
    group.measurement_time(Duration::from_secs(15));
    group.sample_size(50);

    // Test different capacity hints
    for capacity in [10, 32, 64, 100] {
        group.bench_with_input(
            BenchmarkId::new("with_capacity_hint", capacity),
            &capacity,
            |b, &cap| {
                b.iter(|| {
                    let mut ctx = MCMCContext::with_capacity_hint(cap);

                    // Fill to capacity
                    for i in 0..black_box(cap) {
                        let _sample = ctx.sample(("param", i), &normal(0.0, 1.0));
                    }

                    let stats = ctx.allocation_stats();
                    black_box(stats.sites_utilization)
                });
            },
        );
    }

    // Compare with and without capacity hint
    group.bench_function("no_capacity_hint", |b| {
        b.iter(|| {
            let mut ctx = MCMCContext::new();

            // Add many parameters (causes reallocation)
            for i in 0..black_box(50) {
                let _sample = ctx.sample(("param", i), &normal(0.0, 1.0));
            }

            let stats = ctx.allocation_stats();
            black_box(stats.wasted_sites_capacity)
        });
    });

    group.finish();
}

// ============================================================================
// Random Number Generation Benchmarks
// ============================================================================

/// Benchmark RNG overhead to establish baseline costs.
///
/// All probabilistic operations depend on random number generation,
/// so understanding RNG costs helps separate algorithmic from sampling overhead.
fn bench_rng_baseline(c: &mut Criterion) {
    let mut group = c.benchmark_group("rng_baseline");
    group.measurement_time(Duration::from_secs(10));
    group.sample_size(50);

    let mut rng = new_rng_seeded(42);

    // Raw f64 generation
    group.bench_function("raw_f64", |b| {
        b.iter(|| {
            let value = rng.f64();
            black_box(value)
        });
    });

    // Standard normal (using distribution)
    group.bench_function("standard_normal", |b| {
        let dist = normal(0.0, 1.0);
        b.iter(|| {
            let value = dist.sample(&mut rng);
            black_box(value)
        });
    });

    // Integer generation (for categorical distributions)
    group.bench_function("bounded_usize", |b| {
        b.iter(|| {
            let value = rng.usize(..10);
            black_box(value)
        });
    });

    group.finish();
}

criterion_group!(
    core_primitive_benches,
    bench_distribution_sampling,
    bench_memory_allocation,
    bench_rng_baseline
);

criterion_main!(core_primitive_benches);
