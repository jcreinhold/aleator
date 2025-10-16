//! Benchmarks for matrix solve operations with and without workspace pooling.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use aleator_math::linalg::{matrix::CovarianceMatrix, workspace::Workspace};
use criterion::{BatchSize, BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;

/// Benchmark matrix solve without workspace pooling (allocating each time).
fn bench_matrix_solve_allocating(c: &mut Criterion) {
    let mut group = c.benchmark_group("matrix_solve_allocating");

    for dim in [2, 4, 8, 16, 32, 64] {
        group.bench_with_input(BenchmarkId::new("solve", dim), &dim, |b, &dim| {
            // Create a positive definite matrix
            // Start with identity and add some structure via outer product updates
            let mut matrix = CovarianceMatrix::identity(dim);

            // Make it more interesting than identity using outer product updates
            let v_update = vec![0.1; dim];
            matrix.update(&v_update, 1.0);

            let v = vec![1.0; dim];

            b.iter_batched(
                || matrix.clone(),
                |mut m| {
                    let result = m.solve(&v).unwrap();
                    black_box(result)
                },
                BatchSize::SmallInput,
            );
        });
    }

    group.finish();
}

/// Benchmark matrix solve with workspace pooling (reusing memory).
fn bench_matrix_solve_with_workspace(c: &mut Criterion) {
    let mut group = c.benchmark_group("matrix_solve_workspace");

    for dim in [2, 4, 8, 16, 32, 64] {
        group.bench_with_input(BenchmarkId::new("solve", dim), &dim, |b, &dim| {
            // Create a positive definite matrix
            // Start with identity and add some structure via outer product updates
            let mut matrix = CovarianceMatrix::identity(dim);

            // Make it more interesting than identity using outer product updates
            let v_update = vec![0.1; dim];
            matrix.update(&v_update, 1.0);

            let v = vec![1.0; dim];

            b.iter_batched(
                || (matrix.clone(), Workspace::acquire(dim)),
                |(mut m, mut workspace)| {
                    let result = m.solve_with_workspace(&v, &mut workspace).unwrap();
                    black_box(result)
                },
                BatchSize::SmallInput,
            );
        });
    }

    group.finish();
}

/// Benchmark workspace acquisition overhead.
fn bench_workspace_acquisition(c: &mut Criterion) {
    let mut group = c.benchmark_group("workspace_acquisition");

    for dim in [2, 4, 8, 16, 32, 64, 128] {
        group.bench_with_input(BenchmarkId::new("acquire", dim), &dim, |b, &dim| {
            b.iter(|| {
                let workspace = Workspace::acquire(dim);
                black_box(workspace);
            });
        });
    }

    group.finish();
}

/// Benchmark repeated solve operations (simulating NUTS leapfrog).
fn bench_repeated_solves(c: &mut Criterion) {
    let mut group = c.benchmark_group("repeated_solves");

    for dim in [8, 16, 32] {
        // Without workspace pooling
        group.bench_with_input(BenchmarkId::new("no_pooling", dim), &dim, |b, &dim| {
            let mut matrix = CovarianceMatrix::identity(dim);
            // Add some structure
            let v_update = vec![0.1; dim];
            matrix.update(&v_update, 1.0);
            let v = vec![1.0; dim];

            b.iter(|| {
                let mut total = 0.0;
                // Simulate 10 leapfrog steps
                for _ in 0..10 {
                    let mut m = matrix.clone();
                    let result = m.solve(&v).unwrap();
                    total += result[0];
                }
                black_box(total)
            });
        });

        // With workspace pooling
        group.bench_with_input(BenchmarkId::new("with_pooling", dim), &dim, |b, &dim| {
            let mut matrix = CovarianceMatrix::identity(dim);
            // Add some structure
            let v_update = vec![0.1; dim];
            matrix.update(&v_update, 1.0);
            let v = vec![1.0; dim];

            b.iter(|| {
                let mut total = 0.0;
                let mut workspace = Workspace::acquire(dim);
                // Simulate 10 leapfrog steps
                for _ in 0..10 {
                    let mut m = matrix.clone();
                    let result = m.solve_with_workspace(&v, &mut workspace).unwrap();
                    total += result[0];
                }
                black_box(total)
            });
        });
    }

    group.finish();
}

/// Benchmark allocation overhead comparison.
fn bench_allocation_overhead(c: &mut Criterion) {
    let mut group = c.benchmark_group("allocation_overhead");

    for dim in [8, 16, 32, 64] {
        // Direct allocation
        group.bench_with_input(BenchmarkId::new("vec_alloc", dim), &dim, |b, &dim| {
            b.iter(|| {
                let v1 = vec![0.0; dim];
                let v2 = vec![0.0; dim];
                black_box((v1, v2))
            });
        });

        // Workspace pool
        group.bench_with_input(BenchmarkId::new("workspace_pool", dim), &dim, |b, &dim| {
            b.iter(|| {
                let workspace = Workspace::acquire(dim);
                black_box(workspace)
            });
        });
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_matrix_solve_allocating,
    bench_matrix_solve_with_workspace,
    bench_workspace_acquisition,
    bench_repeated_solves,
    bench_allocation_overhead
);
criterion_main!(benches);
