//! Benchmark comparing SIMD vs non-SIMD Large variant solve.
//!
//! This creates a version that mimics the old non-SIMD implementation
//! for Large variant to establish a baseline for comparison.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::needless_range_loop)]
#![allow(clippy::unwrap_used)]

use aleator_math::linalg::{matrix::CovarianceMatrix, workspace::Workspace};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;

/// Manual implementation of the old Large variant solve without SIMD
/// This represents what we had before the SIMD optimization
fn solve_large_no_simd(cholesky_l: &[f64], v: &[f64], y: &mut [f64], x: &mut [f64], dim: usize) {
    // Forward substitution: L * y = v
    for i in 0..dim {
        let mut sum = v[i];
        for j in 0..i {
            let idx = i * dim + j;
            sum -= cholesky_l[idx] * y[j];
        }
        let idx_ii = i * dim + i;
        y[i] = sum / cholesky_l[idx_ii];
    }

    // Backward substitution: L^T * x = y
    for i in (0..dim).rev() {
        let mut sum = y[i];
        for j in (i + 1)..dim {
            let idx = j * dim + i; // L^T[i,j] = L[j,i]
            sum -= cholesky_l[idx] * x[j];
        }
        let idx_ii = i * dim + i;
        x[i] = sum / cholesky_l[idx_ii];
    }
}

fn bench_large_variant_comparison(c: &mut Criterion) {
    let mut group = c.benchmark_group("large_variant_comparison");

    // Test dimensions that use Large variant (>32)
    for dim in [40, 50, 75, 100, 150] {
        // Benchmark current SIMD implementation
        group.bench_with_input(BenchmarkId::new("with_simd", dim), &dim, |b, &d| {
            let mut matrix = CovarianceMatrix::identity(d);
            let v = vec![1.0; d];
            let mut workspace = Workspace::acquire(d);

            b.iter(|| black_box(matrix.solve_with_workspace(&v, &mut workspace).unwrap()));
        });

        // Benchmark old non-SIMD approach (simulated)
        group.bench_with_input(BenchmarkId::new("without_simd", dim), &dim, |b, &d| {
            // Create identity matrix in full format
            let mut cholesky_l = vec![0.0; d * d];
            for i in 0..d {
                cholesky_l[i * d + i] = 1.0;
            }

            let v = vec![1.0; d];
            let mut y = vec![0.0; d];
            let mut x = vec![0.0; d];

            b.iter(|| {
                solve_large_no_simd(&cholesky_l, &v, &mut y, &mut x, d);
                black_box(&x);
            });
        });
    }

    group.finish();
}

fn bench_large_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("large_variant_scaling");

    // Test how SIMD scales with very large dimensions
    for dim in [200, 300, 400, 500] {
        group.bench_with_input(BenchmarkId::new("simd_scaling", dim), &dim, |b, &d| {
            let mut matrix = CovarianceMatrix::identity(d);
            let v = vec![1.0; d];
            let mut workspace = Workspace::acquire(d);

            b.iter(|| black_box(matrix.solve_with_workspace(&v, &mut workspace).unwrap()));
        });
    }

    group.finish();
}

criterion_group!(benches, bench_large_variant_comparison, bench_large_scaling);
criterion_main!(benches);
