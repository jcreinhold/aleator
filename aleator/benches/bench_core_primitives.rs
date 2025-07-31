//! Core primitive benchmarks - fundamental library operations.
//!
//! This benchmark suite tests the performance of core library primitives
//! that underpin higher-level functionality:
//!
//! 1. **Address System**: Static vs indexed vs dynamic address creation
//! 2. **Distribution Sampling**: Raw sampling performance without MCMC overhead
//! 3. **Trace Operations**: `ExecutionTrace` fundamental operations
//! 4. **Memory Allocation**: Allocation patterns and capacity utilization

#![allow(clippy::expect_used)]

use aleator::IntoAddress;
use aleator::metropolis_hastings::{ExecutionTrace, MCMCContext};
use aleator_core::distributions::{Distribution, bernoulli, beta, categorical, gamma, normal, uniform};
use aleator_core::sampling::new_rng_seeded;
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use std::time::Duration;

// ============================================================================
// Address System Benchmarks
// ============================================================================

/// Benchmark address creation patterns used throughout MCMC.
///
/// Address creation is a hot path since every sample/observe call requires
/// an address. We optimize for static addresses (compile-time known names)
/// and indexed addresses (loop parameters).
fn bench_address_system(c: &mut Criterion) {
    let mut group = c.benchmark_group("address_system");
    group.measurement_time(Duration::from_secs(15));
    group.sample_size(50);

    // Static addresses (most common - parameter names known at compile time)
    group.bench_function("static_address", |b| {
        b.iter(|| {
            let addr = black_box("theta").into_address();
            black_box(addr)
        });
    });

    // Indexed addresses (vectorized parameters - e.g., loop variables)
    group.bench_function("indexed_address", |b| {
        b.iter(|| {
            let i = black_box(5);
            let addr = ("param", i).into_address();
            black_box(addr)
        });
    });

    // Dynamic addresses (runtime-computed names - less common but important)
    group.bench_function("dynamic_address", |b| {
        b.iter(|| {
            let name = black_box(format!("param_{}", 42));
            let addr = name.into_address();
            black_box(addr)
        });
    });

    // Nested addresses (hierarchical models)
    group.bench_function("nested_address", |b| {
        b.iter(|| {
            let group = black_box(3);
            let item = black_box(7);
            let addr = format!("group_{group}_item_{item}").into_address();
            black_box(addr)
        });
    });

    group.finish();
}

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

// ============================================================================
// Trace Operation Benchmarks
// ============================================================================

/// Benchmark `ExecutionTrace` fundamental operations.
///
/// The `ExecutionTrace` is the core data structure for MCMC, so its
/// performance characteristics directly impact sampling speed.
fn bench_trace_operations(c: &mut Criterion) {
    let mut group = c.benchmark_group("trace_operations");
    group.measurement_time(Duration::from_secs(15));
    group.sample_size(50);

    // Trace creation and parameter addition
    group.bench_function("trace_parameter_addition", |b| {
        b.iter(|| {
            let mut trace = ExecutionTrace::new();

            // Add parameters up to inline capacity
            for i in 0..black_box(20) {
                let mut ctx = MCMCContext::new();
                ctx.set_trace(trace);
                let _ = ctx.sample(("param", i), &normal(0.0, 1.0));
                trace = ctx.clone_trace();
            }

            black_box(trace.len())
        });
    });

    // Parameter lookup (hot path during MCMC)
    group.bench_function("trace_parameter_lookup", |b| {
        // Setup: create trace with parameters
        let mut setup_ctx = MCMCContext::new();
        for i in 0..30 {
            let _ = setup_ctx.sample(("param", i), &normal(0.0, 1.0));
        }
        let trace = setup_ctx.clone_trace();

        b.iter(|| {
            // Lookup parameters across the inline/indexed boundary
            for i in 0..black_box(30) {
                let addr = ("param", i).into_address();
                let site = trace.get(&addr);
                black_box(site);
            }
        });
    });

    // Parameter update (critical MCMC hot path)
    group.bench_function("trace_parameter_update", |b| {
        // Setup: create trace with parameters
        let mut setup_ctx = MCMCContext::new();
        for i in 0..20 {
            let _ = setup_ctx.sample(("param", i), &normal(0.0, 1.0));
        }

        b.iter(|| {
            let mut trace = setup_ctx.clone_trace();

            // Update parameters (simulating MCMC proposals)
            for i in 0..black_box(20) {
                let addr = ("param", i).into_address();
                trace
                    .update_value(&addr, f64::from(i), -0.5)
                    .expect("Update value should succeed in benchmark");
                black_box(&trace);
            }

            black_box(trace.total_log_prob())
        });
    });

    group.finish();
}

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
                        let _ = ctx.sample(("param", i), &normal(0.0, 1.0));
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
                let _ = ctx.sample(("param", i), &normal(0.0, 1.0));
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
    bench_address_system,
    bench_distribution_sampling,
    bench_trace_operations,
    bench_memory_allocation,
    bench_rng_baseline
);

criterion_main!(core_primitive_benches);
