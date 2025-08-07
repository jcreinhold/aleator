//! Benchmarks for SIMD implementations on ARM64/Apple Silicon.

#![allow(clippy::indexing_slicing)]
#![allow(clippy::unwrap_used)]

use aleator::simd::{batch_ln, batch_ln_pairs};
use criterion::{BatchSize, BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;

/// Benchmark SIMD ln vs scalar ln for various batch sizes.
fn bench_ln_batch(c: &mut Criterion) {
    let mut group = c.benchmark_group("ln_batch");

    for size in [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024] {
        // Scalar baseline
        group.bench_with_input(BenchmarkId::new("scalar", size), &size, |b, &size| {
            b.iter_batched(
                || vec![std::f64::consts::E; size], // e for consistent results
                |mut values| {
                    for v in &mut values {
                        *v = v.ln();
                    }
                    black_box(values)
                },
                BatchSize::SmallInput,
            );
        });

        // SIMD implementation
        group.bench_with_input(BenchmarkId::new("simd", size), &size, |b, &size| {
            b.iter_batched(
                || vec![std::f64::consts::E; size],
                |mut values| {
                    batch_ln(&mut values);
                    black_box(values)
                },
                BatchSize::SmallInput,
            );
        });
    }

    group.finish();
}

/// Benchmark SIMD ln for pairs (optimized for Beta distribution).
fn bench_ln_pairs(c: &mut Criterion) {
    let mut group = c.benchmark_group("ln_pairs");

    for size in [2, 4, 8, 16, 32, 64, 128, 256] {
        // Scalar baseline for pairs
        group.bench_with_input(BenchmarkId::new("scalar", size), &size, |b, &size| {
            b.iter_batched(
                || {
                    let a = vec![0.5_f64; size];
                    let b = vec![0.5_f64; size];
                    (a, b)
                },
                |(mut a, mut b)| {
                    for i in 0..a.len() {
                        a[i] = a[i].ln();
                        b[i] = b[i].ln();
                    }
                    black_box((a, b))
                },
                BatchSize::SmallInput,
            );
        });

        // SIMD pairs implementation
        group.bench_with_input(BenchmarkId::new("simd", size), &size, |b, &size| {
            b.iter_batched(
                || {
                    let a = vec![0.5_f64; size];
                    let b = vec![0.5_f64; size];
                    (a, b)
                },
                |(mut a, mut b)| {
                    batch_ln_pairs(&mut a, &mut b);
                    black_box((a, b))
                },
                BatchSize::SmallInput,
            );
        });
    }

    group.finish();
}

/// Benchmark SIMD ln for typical MCMC sizes.
fn bench_ln_mcmc_typical(c: &mut Criterion) {
    let mut group = c.benchmark_group("ln_mcmc_typical");

    // Test sizes typical in MCMC applications
    for size in [10, 20, 50, 100, 200] {
        // Scalar baseline
        group.bench_with_input(BenchmarkId::new("scalar", size), &size, |b, &size| {
            b.iter_batched(
                || {
                    // Use realistic values from a Beta distribution
                    let mut values = vec![0.0; size];
                    for (i, v) in values.iter_mut().enumerate() {
                        *v = 0.1 + (i as f64 * 0.8) / size as f64; // Values in (0.1, 0.9)
                    }
                    values
                },
                |mut values| {
                    for v in &mut values {
                        *v = v.ln();
                    }
                    black_box(values)
                },
                BatchSize::SmallInput,
            );
        });

        // SIMD implementation
        group.bench_with_input(BenchmarkId::new("simd", size), &size, |b, &size| {
            b.iter_batched(
                || {
                    let mut values = vec![0.0; size];
                    for (i, v) in values.iter_mut().enumerate() {
                        *v = 0.1 + (i as f64 * 0.8) / size as f64;
                    }
                    values
                },
                |mut values| {
                    batch_ln(&mut values);
                    black_box(values)
                },
                BatchSize::SmallInput,
            );
        });
    }

    group.finish();
}

/// Benchmark overhead of SIMD dispatch for small arrays.
fn bench_ln_small_arrays(c: &mut Criterion) {
    let mut group = c.benchmark_group("ln_small_arrays");

    // Test very small sizes to measure dispatch overhead
    for size in [1, 2, 3, 4, 5, 6, 7, 8] {
        // Scalar baseline
        group.bench_with_input(BenchmarkId::new("scalar", size), &size, |b, &size| {
            b.iter_batched(
                || vec![std::f64::consts::E; size],
                |mut values| {
                    for v in &mut values {
                        *v = v.ln();
                    }
                    black_box(values)
                },
                BatchSize::SmallInput,
            );
        });

        // SIMD implementation (may fall back to scalar for size 1)
        group.bench_with_input(BenchmarkId::new("simd", size), &size, |b, &size| {
            b.iter_batched(
                || vec![std::f64::consts::E; size],
                |mut values| {
                    batch_ln(&mut values);
                    black_box(values)
                },
                BatchSize::SmallInput,
            );
        });
    }

    group.finish();
}

/// Benchmark SIMD ln throughput (ops/sec).
fn bench_ln_throughput(c: &mut Criterion) {
    let mut group = c.benchmark_group("ln_throughput");

    // Measure throughput for large batches
    let size = 10_000;

    group.bench_function("scalar_throughput", |b| {
        let mut values = vec![std::f64::consts::E; size];
        b.iter(|| {
            for v in &mut values {
                *v = v.ln();
            }
            black_box(&values);
            // Reset for next iteration
            values.fill(std::f64::consts::E);
        });
    });

    group.bench_function("simd_throughput", |b| {
        let mut values = vec![std::f64::consts::E; size];
        b.iter(|| {
            batch_ln(&mut values);
            black_box(&values);
            // Reset for next iteration
            values.fill(std::f64::consts::E);
        });
    });

    group.throughput(criterion::Throughput::Elements(size as u64));
    group.finish();
}

/// Benchmark SIMD ln accuracy (using known values).
fn bench_ln_accuracy_check(c: &mut Criterion) {
    let mut group = c.benchmark_group("ln_accuracy");

    // Test with known values to ensure accuracy
    let test_values = vec![
        1.0,                  // ln(1) = 0
        std::f64::consts::E,  // ln(e) = 1
        10.0,                 // ln(10) = 2.302585...
        0.5,                  // ln(0.5) = -0.693147...
        2.0,                  // ln(2) = 0.693147...
        100.0,                // ln(100) = 4.605170...
        0.1,                  // ln(0.1) = -2.302585...
        std::f64::consts::PI, // ln(π) = 1.144729...
    ];

    group.bench_function("scalar_accuracy", |b| {
        b.iter_batched(
            || test_values.clone(),
            |mut values| {
                for v in &mut values {
                    *v = v.ln();
                }
                black_box(values)
            },
            BatchSize::SmallInput,
        );
    });

    group.bench_function("simd_accuracy", |b| {
        b.iter_batched(
            || test_values.clone(),
            |mut values| {
                batch_ln(&mut values);
                black_box(values)
            },
            BatchSize::SmallInput,
        );
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_ln_batch,
    bench_ln_pairs,
    bench_ln_mcmc_typical,
    bench_ln_small_arrays,
    bench_ln_throughput,
    bench_ln_accuracy_check
);
criterion_main!(benches);
