//! Benchmark for discrete support optimization.
//!
//! This benchmark specifically measures the performance impact of our zero-allocation
//! `discrete_support()` optimization that replaces Vec allocations with static arrays.

#![allow(clippy::unwrap_used)]

use aleator::metropolis_hastings::exact_conditional::CompactDistribution;
use criterion::{Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use std::time::Duration;

/// Benchmark the `discrete_support()` method that we optimized.
///
/// This directly measures the allocation-free performance gain from using
/// static arrays instead of Vec allocation in the hot path.
fn bench_discrete_support_calls(c: &mut Criterion) {
    let mut group = c.benchmark_group("discrete_support_optimization");
    group.measurement_time(Duration::from_secs(1));
    group.sample_size(10);

    let bernoulli = CompactDistribution::bernoulli(0.5);
    let categorical_2 = CompactDistribution::categorical(2);
    let categorical_5 = CompactDistribution::categorical(5);
    let categorical_10 = CompactDistribution::categorical(10);

    // Test Bernoulli support (most common discrete case)
    group.bench_function("bernoulli_support", |b| {
        b.iter(|| {
            let support = bernoulli.discrete_support().unwrap();
            black_box(support)
        });
    });

    // Test Categorical support of various sizes
    group.bench_function("categorical_2_support", |b| {
        b.iter(|| {
            let support = categorical_2.discrete_support().unwrap();
            black_box(support)
        });
    });

    group.bench_function("categorical_5_support", |b| {
        b.iter(|| {
            let support = categorical_5.discrete_support().unwrap();
            black_box(support)
        });
    });

    group.bench_function("categorical_10_support", |b| {
        b.iter(|| {
            let support = categorical_10.discrete_support().unwrap();
            black_box(support)
        });
    });

    // Test realistic hot path: repeated calls in a loop (MCMC scenario)
    group.bench_function("hot_path_simulation", |b| {
        let distributions = [bernoulli, categorical_2, categorical_5, categorical_10];
        b.iter(|| {
            for dist in &distributions {
                let support = dist.discrete_support().unwrap();
                black_box(support);
            }
        });
    });

    group.finish();
}

/// Benchmark simulated exact discrete sampling that uses `discrete_support()`.
///
/// This demonstrates the real-world performance impact in MCMC contexts.
fn bench_simulated_exact_sampling(c: &mut Criterion) {
    let mut group = c.benchmark_group("exact_sampling_simulation");
    group.measurement_time(Duration::from_secs(1));
    group.sample_size(10);

    let bernoulli = CompactDistribution::bernoulli(0.5);
    let categorical = CompactDistribution::categorical(3);

    // Simulate the exact discrete sampling hot path
    group.bench_function("bernoulli_exact_sampling_simulation", |b| {
        b.iter(|| {
            // This simulates the hot path in sample_discrete_exact()
            for _iteration in 0..10 {
                let support = bernoulli.discrete_support().unwrap();

                // Simulate processing each support value (what exact sampling does)
                for &value in support {
                    black_box(value * 0.5); // Simulate some computation
                }
            }
        });
    });

    group.bench_function("categorical_exact_sampling_simulation", |b| {
        b.iter(|| {
            // This simulates the hot path in sample_discrete_exact()
            for _iteration in 0..10 {
                let support = categorical.discrete_support().unwrap();

                // Simulate processing each support value (what exact sampling does)
                for &value in support {
                    black_box(value * 0.3); // Simulate some computation
                }
            }
        });
    });

    group.finish();
}

criterion_group!(benches, bench_discrete_support_calls, bench_simulated_exact_sampling);
criterion_main!(benches);
