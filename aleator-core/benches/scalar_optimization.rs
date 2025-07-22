//! Benchmark comparing `SimpleTensor` vs `OptimizedTensor` for scalar operations.
//!
//! This benchmark measures the real-world performance impact of the scalar
//! optimization, focusing on operations commonly used in MCMC sampling.

use aleator_core::backend::{
    ComputeBackend, TensorOps,
    native::{NativeBackend, OptimizedNativeBackend},
};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;

/// Benchmark scalar addition operations
fn bench_scalar_addition(c: &mut Criterion) {
    let mut group = c.benchmark_group("scalar_addition");

    // NativeBackend with SimpleTensor (baseline - always allocates)
    group.bench_function("NativeBackend", |b| {
        let backend = NativeBackend::<f64>::new();
        b.iter(|| {
            let x = backend.scalar(black_box(2.0));
            let y = backend.scalar(black_box(3.0));
            let z = backend.add(&x, &y);
            black_box(z.as_scalar())
        });
    });

    // OptimizedNativeBackend (zero allocation for scalars)
    group.bench_function("OptimizedNativeBackend", |b| {
        let backend = OptimizedNativeBackend::<f64>::new();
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

    // NativeBackend version
    group.bench_function("NativeBackend", |b| {
        let backend = NativeBackend::<f64>::new();
        b.iter(|| {
            let x = backend.scalar(black_box(1.5));
            let mean = backend.scalar(black_box(0.0));
            let std = backend.scalar(black_box(1.0));

            // Compute (x - mean)^2 / (2 * std^2)
            let diff = backend.sub(&x, &mean);
            let std_sq = backend.mul(&std, &std);
            let two = backend.scalar(2.0);
            let two_std_sq = backend.mul(&two, &std_sq);
            let diff_sq = backend.mul(&diff, &diff);
            let result = backend.div(&diff_sq, &two_std_sq);

            black_box(result.as_scalar())
        });
    });

    // OptimizedNativeBackend version
    group.bench_function("OptimizedNativeBackend", |b| {
        let backend = OptimizedNativeBackend::<f64>::new();
        b.iter(|| {
            let x = backend.scalar(black_box(1.5));
            let mean = backend.scalar(black_box(0.0));
            let std = backend.scalar(black_box(1.0));

            // Same operations but with zero heap allocation for scalars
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
        // NativeBackend version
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

        // OptimizedNativeBackend version
        group.bench_with_input(BenchmarkId::new("OptimizedNativeBackend", size), size, |b, &size| {
            let backend = OptimizedNativeBackend::<f64>::new();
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

    group.bench_function("OptimizedNativeBackend", |b| {
        let backend = OptimizedNativeBackend::<f64>::new();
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

/// Benchmark mixed scalar-tensor operations
fn bench_broadcasting(c: &mut Criterion) {
    let mut group = c.benchmark_group("broadcasting");

    let vector_data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let shape = vec![5];

    // Adding scalar to vector
    group.bench_function("NativeBackend", |b| {
        let backend = NativeBackend::<f64>::new();
        let vector = backend.from_slice(&vector_data, &shape);
        let scalar = backend.scalar(10.0);

        b.iter(|| {
            let result = backend.add(&vector, &scalar);
            black_box(result.to_vec())
        });
    });

    group.bench_function("OptimizedNativeBackend", |b| {
        let backend = OptimizedNativeBackend::<f64>::new();
        let vector = backend.create_from_slice(&vector_data, &shape);
        let scalar = backend.scalar(10.0);

        b.iter(|| {
            let result = backend.add(&vector, &scalar);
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
    bench_broadcasting
);
criterion_main!(benches);
