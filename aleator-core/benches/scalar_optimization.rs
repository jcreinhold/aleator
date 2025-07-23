//! Benchmark for scalar operations in the native backend.
//!
//! This benchmark measures the performance of scalar operations
//! commonly used in MCMC sampling with the optimized tensor implementation.

use aleator_core::backend::{ComputeBackend, TensorOps, native::NativeBackend};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;

/// Benchmark scalar addition operations
fn bench_scalar_addition(c: &mut Criterion) {
    let mut group = c.benchmark_group("scalar_addition");

    // NativeBackend with optimized SimpleTensor (zero allocation for scalars)
    group.bench_function("NativeBackend", |b| {
        let backend = NativeBackend::<f64>::new();
        b.iter(|| {
            let x = backend.scalar(black_box(2.0));
            let y = backend.scalar(black_box(3.0));
            let z = backend.add(&x, &y);
            black_box(z.as_scalar())
        });
    });

    group.finish();
}

/// Benchmark a typical MCMC operation: log probability calculation
fn bench_log_prob_calculation(c: &mut Criterion) {
    let mut group = c.benchmark_group("log_prob_calculation");

    // NativeBackend version with optimized scalars
    group.bench_function("NativeBackend", |b| {
        let backend = NativeBackend::<f64>::new();
        b.iter(|| {
            let x = backend.scalar(black_box(1.5));
            let mean = backend.scalar(black_box(0.0));
            let std = backend.scalar(black_box(1.0));

            // Compute (x - mean)^2 / (2 * std^2) with zero heap allocation
            let diff = backend.sub(&x, &mean);
            let std_sq = backend.mul(&std, &std);
            let two = backend.scalar(2.0);
            let two_std_sq = backend.mul(&two, &std_sq);
            let diff_sq = backend.mul(&diff, &diff);
            let result = backend.div(&diff_sq, &two_std_sq);

            black_box(result.as_scalar())
        });
    });

    group.finish();
}

/// Benchmark sequential operations (simulating MCMC iterations)
fn bench_mcmc_iteration(c: &mut Criterion) {
    let mut group = c.benchmark_group("mcmc_iteration");

    for size in &[10, 100, 1000] {
        // NativeBackend with optimized implementation
        group.bench_with_input(BenchmarkId::new("NativeBackend", size), size, |b, &size| {
            let backend = NativeBackend::<f64>::new();
            b.iter(|| {
                let mut sum = backend.scalar(0.0);
                for i in 0..size {
                    let value = backend.scalar(f64::from(i));
                    sum = backend.add(&sum, &value);
                }
                black_box(sum.as_scalar())
            });
        });
    }

    group.finish();
}

/// Benchmark memory allocation patterns
fn bench_allocation_stress(c: &mut Criterion) {
    let mut group = c.benchmark_group("allocation_stress");

    // Create many temporary scalars (common in probabilistic programming)
    // With optimized implementation, scalars don't allocate
    group.bench_function("NativeBackend", |b| {
        let backend = NativeBackend::<f64>::new();
        b.iter(|| {
            let mut results = Vec::with_capacity(1000);
            for i in 0..1000 {
                let x = backend.scalar(f64::from(i));
                let y = backend.scalar(f64::from(i + 1));
                let z = backend.add(&x, &y);
                results.push(z.as_scalar());
            }
            black_box(results)
        });
    });

    group.finish();
}

/// Benchmark mixed scalar and tensor operations
fn bench_mixed_operations(c: &mut Criterion) {
    let mut group = c.benchmark_group("mixed_operations");

    group.bench_function("scalar_tensor_multiply", |b| {
        let backend = NativeBackend::<f64>::new();
        let tensor = backend.from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);

        b.iter(|| {
            let scalar = backend.scalar(black_box(2.5));
            let result = backend.mul(&scalar, &tensor);
            black_box(result.to_vec())
        });
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_scalar_addition,
    bench_log_prob_calculation,
    bench_mcmc_iteration,
    bench_allocation_stress,
    bench_mixed_operations
);
criterion_main!(benches);
