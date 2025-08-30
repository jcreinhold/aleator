//! Benchmarks comparing SIMD vs scalar implementations.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;

// Import both scalar and SIMD versions for comparison
#[path = "../src/linalg/ops.rs"]
mod ops_scalar;

#[cfg(feature = "simd")]
#[path = "../src/linalg/simd/mod.rs"]
mod ops_simd_impl;

/// Benchmark dot product: scalar vs SIMD.
fn bench_dot_product(c: &mut Criterion) {
    let mut group = c.benchmark_group("dot_product_comparison");

    for dim in [8, 16, 32, 64, 128, 256, 512, 1024] {
        let x = vec![1.5; dim];
        let y = vec![2.0; dim];

        // Scalar version
        group.bench_with_input(BenchmarkId::new("scalar", dim), &dim, |b, _| {
            b.iter(|| {
                let result = ops_scalar::dot(&x, &y);
                black_box(result)
            });
        });

        // SIMD version (if available)
        #[cfg(feature = "simd")]
        group.bench_with_input(BenchmarkId::new("simd", dim), &dim, |b, _| {
            b.iter(|| {
                let result = ops_simd_impl::dot_product_simd(&x, &y);
                black_box(result)
            });
        });
    }

    group.finish();
}

/// Benchmark AXPY: scalar vs SIMD.
fn bench_axpy(c: &mut Criterion) {
    let mut group = c.benchmark_group("axpy_comparison");

    for dim in [8, 16, 32, 64, 128, 256, 512, 1024] {
        let x = vec![1.5; dim];

        // Scalar version
        group.bench_with_input(BenchmarkId::new("scalar", dim), &dim, |b, _| {
            let mut y = vec![2.0; dim];
            b.iter(|| {
                ops_scalar::axpy(0.5, &x, 0.5, &mut y);
                black_box(&y);
            });
        });

        // SIMD version (if available)
        #[cfg(feature = "simd")]
        group.bench_with_input(BenchmarkId::new("simd", dim), &dim, |b, _| {
            let mut y = vec![2.0; dim];
            b.iter(|| {
                ops_simd_impl::axpy_simd(0.5, &x, 0.5, &mut y);
                black_box(&y);
            });
        });
    }

    group.finish();
}

/// Benchmark scale operation: scalar vs SIMD.
fn bench_scale(c: &mut Criterion) {
    let mut group = c.benchmark_group("scale_comparison");

    for dim in [8, 16, 32, 64, 128, 256, 512, 1024] {
        // Scalar version
        group.bench_with_input(BenchmarkId::new("scalar", dim), &dim, |b, _| {
            let mut x = vec![1.5; dim];
            b.iter(|| {
                ops_scalar::scale(0.5, &mut x);
                black_box(&x);
            });
        });

        // SIMD version (if available)
        #[cfg(feature = "simd")]
        group.bench_with_input(BenchmarkId::new("simd", dim), &dim, |b, _| {
            let mut x = vec![1.5; dim];
            b.iter(|| {
                ops_simd_impl::scale_simd(0.5, &mut x);
                black_box(&x);
            });
        });
    }

    group.finish();
}

/// Benchmark Cholesky decomposition: standard vs blocked.
fn bench_cholesky(c: &mut Criterion) {
    use aleator_math::linalg::cholesky::blocked::cholesky_decompose_blocked;
    use aleator_math::linalg::cholesky::cholesky_decompose_inplace;

    let mut group = c.benchmark_group("cholesky_comparison");

    for dim in [16, 32, 64, 128, 256] {
        // Create positive definite matrix
        let mut matrix = vec![0.0; dim * dim];
        for i in 0..dim {
            for j in 0..=i {
                let val = if i == j {
                    dim as f64 + 1.0
                } else {
                    0.1 * (i.min(j) as f64 + 1.0)
                };
                matrix[i * dim + j] = val;
                if i != j {
                    matrix[j * dim + i] = val;
                }
            }
        }

        // Standard algorithm
        group.bench_with_input(BenchmarkId::new("standard", dim), &dim, |b, &dim| {
            b.iter_batched(
                || matrix.clone(),
                |mut m| {
                    let success = cholesky_decompose_inplace(&mut m, dim);
                    black_box(success)
                },
                criterion::BatchSize::SmallInput,
            );
        });

        // Blocked algorithm
        group.bench_with_input(BenchmarkId::new("blocked", dim), &dim, |b, &dim| {
            b.iter_batched(
                || matrix.clone(),
                |mut m| {
                    let success = cholesky_decompose_blocked(&mut m, dim);
                    black_box(success)
                },
                criterion::BatchSize::SmallInput,
            );
        });
    }

    group.finish();
}

/// Benchmark GEMV: scalar vs SIMD-optimized.
fn bench_gemv(c: &mut Criterion) {
    let mut group = c.benchmark_group("gemv_comparison");

    for dim in [8, 16, 32, 64, 128] {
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

        // Scalar version
        group.bench_with_input(BenchmarkId::new("scalar", dim), &dim, |b, &dim| {
            b.iter(|| {
                ops_scalar::gemv(1.0, &matrix, &x, 0.0, &mut y, dim);
                black_box(&y);
            });
        });

        // SIMD-optimized version (if available)
        #[cfg(feature = "simd")]
        group.bench_with_input(BenchmarkId::new("simd", dim), &dim, |b, &dim| {
            b.iter(|| {
                ops_simd_impl::gemv(1.0, &matrix, &x, 0.0, &mut y, dim);
                black_box(&y);
            });
        });
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_dot_product,
    bench_axpy,
    bench_scale,
    bench_cholesky,
    bench_gemv
);
criterion_main!(benches);
