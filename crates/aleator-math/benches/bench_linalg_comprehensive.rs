//! Comprehensive benchmarks for linear algebra operations.
//!
//! This benchmark suite profiles all critical operations in aleator-linalg
//! to identify optimization opportunities for SIMD acceleration.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use aleator_math::linalg::matrix::CovarianceMatrix;
use aleator_math::linalg::ops;
use aleator_math::linalg::vector::ParameterVector;
use criterion::{BatchSize, BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;

/// Benchmark pure vector operations (axpy, dot, scale).
fn bench_vector_ops(c: &mut Criterion) {
    let mut group = c.benchmark_group("vector_ops");

    for dim in [4, 8, 16, 32, 64, 128] {
        // AXPY: y = a*x + b*y
        group.bench_with_input(BenchmarkId::new("axpy", dim), &dim, |b, &dim| {
            let x = vec![1.5; dim];
            let mut y = vec![2.0; dim];
            b.iter(|| {
                ops::axpy(0.5, &x, 0.5, &mut y);
                black_box(&y);
            });
        });

        // Dot product
        group.bench_with_input(BenchmarkId::new("dot", dim), &dim, |b, &dim| {
            let x = vec![1.5; dim];
            let y = vec![2.0; dim];
            b.iter(|| {
                let result = ops::dot(&x, &y);
                black_box(result)
            });
        });

        // Scale
        group.bench_with_input(BenchmarkId::new("scale", dim), &dim, |b, &dim| {
            let mut x = vec![1.5; dim];
            b.iter(|| {
                ops::scale(0.5, &mut x);
                black_box(&x);
            });
        });
    }

    group.finish();
}

/// Benchmark matrix-vector operations (GEMV).
fn bench_matrix_vector_ops(c: &mut Criterion) {
    let mut group = c.benchmark_group("matrix_vector");

    for dim in [4, 8, 16, 32, 64] {
        // GEMV: y = alpha * A * x + beta * y
        group.bench_with_input(BenchmarkId::new("gemv", dim), &dim, |b, &dim| {
            let mut matrix = vec![0.0; dim * dim];
            // Initialize as identity + small perturbation
            for i in 0..dim {
                matrix[i * dim + i] = 1.0;
                if i > 0 {
                    matrix[i * dim + i - 1] = 0.1;
                }
            }
            let x = vec![1.0; dim];
            let mut y = vec![0.0; dim];

            b.iter(|| {
                ops::gemv(1.0, &matrix, &x, 0.0, &mut y, dim);
                black_box(&y);
            });
        });

        // Triangular solve (forward substitution)
        group.bench_with_input(BenchmarkId::new("triangular_solve", dim), &dim, |b, &dim| {
            let mut matrix = vec![0.0; dim * dim];
            // Lower triangular matrix
            for i in 0..dim {
                for j in 0..=i {
                    matrix[i * dim + j] = if i == j { 1.0 } else { 0.1 };
                }
            }
            let rhs = vec![1.0; dim];
            let mut solution = vec![0.0; dim];

            b.iter(|| {
                ops::solve_triangular(&matrix, &rhs, &mut solution, dim, true);
                black_box(&solution);
            });
        });
    }

    group.finish();
}

/// Benchmark Cholesky decomposition.
fn bench_cholesky(c: &mut Criterion) {
    let mut group = c.benchmark_group("cholesky");

    for dim in [4, 8, 16, 32, 64] {
        // Standard Cholesky decomposition
        group.bench_with_input(BenchmarkId::new("decompose", dim), &dim, |b, &dim| {
            // Create positive definite matrix
            let mut matrix = vec![0.0; dim * dim];
            for i in 0..dim {
                for j in 0..dim {
                    matrix[i * dim + j] = if i == j { 2.0 } else { 0.1 };
                }
            }

            b.iter_batched(
                || matrix.clone(),
                |mut m| {
                    let success = aleator_math::linalg::cholesky::cholesky_decompose_inplace(&mut m, dim);
                    black_box(success)
                },
                BatchSize::SmallInput,
            );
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

/// Benchmark operations critical for NUTS/HMC.
fn bench_nuts_critical_path(c: &mut Criterion) {
    let mut group = c.benchmark_group("nuts_critical");

    for dim in [8, 16, 32] {
        // Leapfrog step simulation (momentum update + position update)
        group.bench_with_input(BenchmarkId::new("leapfrog", dim), &dim, |b, &dim| {
            let mut position = ParameterVector::zeros(dim);
            let mut momentum = ParameterVector::zeros(dim);
            let gradient = vec![0.1; dim];
            let step_size = 0.01;

            b.iter(|| {
                // Half momentum update
                ops::axpy(-0.5 * step_size, &gradient, 1.0, momentum.as_mut_slice());
                // Position update
                ops::axpy(step_size, momentum.as_slice(), 1.0, position.as_mut_slice());
                // Half momentum update
                ops::axpy(-0.5 * step_size, &gradient, 1.0, momentum.as_mut_slice());
                black_box((&position, &momentum));
            });
        });

        // Kinetic energy computation
        group.bench_with_input(BenchmarkId::new("kinetic_energy", dim), &dim, |b, &dim| {
            let momentum = vec![1.5; dim];

            b.iter_batched(
                || CovarianceMatrix::identity(dim),
                |mut cov| {
                    // K = 0.5 * p^T * M^{-1} * p
                    let result = cov.solve(&momentum).unwrap();
                    let energy = 0.5 * ops::dot(&momentum, &result);
                    black_box(energy)
                },
                BatchSize::SmallInput,
            );
        });
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_vector_ops,
    bench_matrix_vector_ops,
    bench_cholesky,
    bench_covariance_ops,
    bench_memory_ops,
    bench_nuts_critical_path
);
criterion_main!(benches);
