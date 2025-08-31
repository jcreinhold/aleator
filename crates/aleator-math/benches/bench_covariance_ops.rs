//! Benchmarks for covariance matrix operations.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use aleator_math::{CovarianceMatrix, ParameterVector};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;

/// Benchmark covariance matrix operations.
fn bench_covariance_ops(c: &mut Criterion) {
    let mut group = c.benchmark_group("covariance");

    for dim in [8, 16, 32] {
        // Sample from multivariate normal
        group.bench_with_input(BenchmarkId::new("sample_mvn", dim), &dim, |b, &dim| {
            let mut cov = CovarianceMatrix::identity(dim);
            let z = vec![0.5; dim]; // Standard normal samples
            let mut result = vec![0.0; dim];

            b.iter(|| {
                cov.sample_mvn(&z, &mut result);
                black_box(&result);
            });
        });

        // Mahalanobis distance
        group.bench_with_input(BenchmarkId::new("mahalanobis", dim), &dim, |b, &dim| {
            let mut cov = CovarianceMatrix::identity(dim);
            // Make it more interesting
            let v = vec![0.1; dim];
            cov.update(&v, 0.5);

            let x = vec![1.0; dim];

            b.iter(|| {
                let dist = cov.mahalanobis_distance(&x).unwrap();
                black_box(dist)
            });
        });

        // Cholesky update (rank-1)
        group.bench_with_input(BenchmarkId::new("update", dim), &dim, |b, &dim| {
            let mut cov = CovarianceMatrix::identity(dim);
            let v = vec![0.1; dim];

            b.iter(|| {
                cov.update(&v, 1.0);
                black_box(&cov);
            });
        });
    }

    group.finish();
}

/// Benchmark memory operations (allocation, copying).
fn bench_memory_ops(c: &mut Criterion) {
    let mut group = c.benchmark_group("memory");

    for dim in [8, 16, 32, 64] {
        // Vector allocation
        group.bench_with_input(BenchmarkId::new("alloc_vector", dim), &dim, |b, &dim| {
            b.iter(|| {
                let v = ParameterVector::zeros(dim);
                black_box(v);
            });
        });

        // Matrix allocation
        group.bench_with_input(BenchmarkId::new("alloc_matrix", dim), &dim, |b, &dim| {
            b.iter(|| {
                let m = CovarianceMatrix::identity(dim);
                black_box(m);
            });
        });

        // Vector copy
        group.bench_with_input(BenchmarkId::new("copy_vector", dim), &dim, |b, &dim| {
            let src = ParameterVector::zeros(dim);
            b.iter(|| {
                let dst = src.clone();
                black_box(dst);
            });
        });
    }

    group.finish();
}

criterion_group!(benches, bench_covariance_ops, bench_memory_ops);
criterion_main!(benches);
