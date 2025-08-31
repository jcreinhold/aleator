//! Benchmark for Large variant (>32 dimensions) solve performance.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::needless_range_loop)]
#![allow(clippy::unwrap_used)]

use aleator_math::{CovarianceMatrix, perf::Workspace};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;

fn bench_large_variant_solve(c: &mut Criterion) {
    let mut group = c.benchmark_group("large_variant_solve");

    // Test dimensions that use Large variant (>32)
    for dim in [40, 50, 75, 100, 150] {
        group.bench_with_input(BenchmarkId::new("solve", dim), &dim, |b, &d| {
            let mut matrix = CovarianceMatrix::identity(d);
            let v = vec![1.0; d];
            let mut workspace = Workspace::acquire(d);

            b.iter(|| black_box(matrix.solve_with_workspace(&v, &mut workspace).unwrap()));
        });
    }

    group.finish();
}

fn bench_large_variant_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("large_variant_scaling");

    // Test how performance scales with very large dimensions
    for dim in [200, 300, 400, 500] {
        group.bench_with_input(BenchmarkId::new("solve_scaling", dim), &dim, |b, &d| {
            let mut matrix = CovarianceMatrix::identity(d);
            let v = vec![1.0; d];
            let mut workspace = Workspace::acquire(d);

            b.iter(|| black_box(matrix.solve_with_workspace(&v, &mut workspace).unwrap()));
        });
    }

    group.finish();
}

criterion_group!(benches, bench_large_variant_solve, bench_large_variant_scaling);
criterion_main!(benches);
